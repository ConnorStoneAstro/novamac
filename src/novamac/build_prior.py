# construct the prior model
import types

import astrophot as ap
import jax.numpy as jnp
import numpy as np

from .ddsum import as_pair, dd_add, dd_scale, dd_sum
from .grf_prior import GRFEnergy
from .host_prior import Prior, VESDE, load_prior
from .host_prior._net import NCSNppEncoderEnergy, NCSNppEnergy, energy_map


def training_floor(prior):
    """
    (floor, pedestal, sky) in nJy per prior pixel: the typical per-stamp sky
    floor the prior's training images were softened with (floor_sigma times
    the pooled sky noise, which is softening / softening_sigma; the midpoint
    of the per-stamp range for a checkpoint that drew one), the pedestal the
    floor bends over to (transform.floor_pedestal; the floor itself when the
    config has no such key or a null one: checkpoints from before the two
    were separated and from after the pedestal was removed again) and where
    zero flux lands, soften(0, floor, pedestal), i.e. exp(the net's input
    offset). A prior trained without a floor gives (0, 0, s log 2). The
    initial scene goes through this map so its sky sits where the prior's
    training skies did. (prior.pedestal is not this: the loader sets it to 0
    when the map bends over to the floor, because Prior.to_x applies no floor.)
    """
    tr = dict(prior.config.get("transform", {}))
    s = float(prior.transform.softening)
    if "floor_sigma" in tr:
        k = float(tr["floor_sigma"] or 0.0)
    else:
        k = 0.5 * (float(tr.get("floor_sigma_lo") or 0.0) + float(tr.get("floor_sigma_hi") or 0.0))
    ss = float(tr.get("softening_sigma") or 0.0)
    floor = k * s / ss if (k > 0 and ss > 0) else 0.0
    given = tr.get("floor_pedestal")
    pedestal = (floor if given is None else float(given)) if floor > 0 else 0.0
    sky = float(prior.transform.soften(np.zeros(()), floor, pedestal))
    return floor, pedestal, sky


def host_log_prob_pair(prior, x, sigma, pixel_offset=0.0):
    """
    The host prior's log density of one scene x (the prior's own coordinate)
    at noise level sigma as a double-float pair (ddsum): the same per-pixel
    terms as prior.log_prob(x, sigma, pixel_offset), the typical per-pixel
    level `pixel_offset` taken off each before the sum, added with TwoSums
    instead of a plain float32 sum. The networks' energy maps are read
    directly (an encoder prior has one per resolution, each cell standing for
    the area of the scene pixels it covers), as are the Gaussian field's
    Fourier modes; any other model falls back on its plain total.
    """
    model = prior.model
    batched, _ = prior._as_batch(x)
    if batched.shape[0] != 1:
        raise ValueError(f"one scene at a time, got a batch of {batched.shape[0]}")
    x1, sigma = batched[0], jnp.asarray(sigma, batched.dtype)
    if isinstance(model, NCSNppEncoderEnergy):
        size = x1.shape[-1]
        parts = []
        for emap, offset in zip(model.energy_maps(x1, sigma), model.offsets):
            area = (size / emap.shape[-1]) ** 2  # a power of four, so the scaling is exact
            parts.append(dd_scale(dd_sum(-(emap - offset(sigma) - pixel_offset)), area))
        return dd_add(*parts)
    if isinstance(model, NCSNppEnergy):
        return dd_sum(-(energy_map(model.net(x1, sigma), sigma, model.net.config.energy_form, model.data_std) - pixel_offset))
    if isinstance(model, GRFEnergy):
        return dd_sum(-(model.mode_energy(x1, sigma) - pixel_offset))
    return as_pair(prior.log_prob(x1, sigma, pixel_offset))


def build_prior(
    model: ap.Model,
    host_prior_loc,
    wcs_prior_width: float = 0.3,
    ps_position_prior_width: float = 0.5,
    psf_n_prior_width: float = 0.2,
    psf_fwhm_prior_width: float = 0.02,
    psf_e_prior_width: float = 0.01,
    psf_basis_prior_width=None,
    scene_scale_prior_width: float = 3.0,
    sky_prior_width=None,
    prior_scene_factor: float = 1.0,
    prior_t_min: float = 0.0,
):
    """
    Taking a model generated with `build_likelihood_model` this will construct a
    prior function and add it to the model. This will return an unnormalized log
    prior density.

    Args:
      - model: The full constructed AstroPhot model
      - host_prior_loc: The host prior: a path to the checkpoint directory (str) or a loaded host_prior.Prior
      - prior_scene_factor: the host prior is evaluated at log(I) + log(prior_scene_factor),
        i.e. it is shown a scene this many times brighter than the one the likelihood
        renders (an experiment: brighter training objects come with flatter, simpler
        surroundings). 1 means the prior sees the scene as it is (float)
      - prior_t_min: the diffusion time the host prior is shown is t_a = prior_t_min +
        (1 - prior_t_min) * t, i.e. the sampler uses the prior as if it had been trained
        with sigma_min = sigma(prior_t_min): model.meta.prior_sde is that schedule, and
        everything that reads a sigma from t (log_prior, the sampler's broadening, mass,
        offset table) reads it from there. 0 means the prior's own schedule (float)
      - wcs_prior_width: The width of the Gaussian prior on the WCS parameters
        in tangent plane coordinates, in arcseconds (float)
      - ps_position_prior_width: The width of the Gaussian prior on the PS positions
        in tangent plane coordinates, in arcseconds (float)
      The point source fluxes have a prior that is flat in the flux on flux > 0. The sampler
      moves in ln(flux), where that prior is exp(ln flux) (the Jacobian), so its log is
      + ln(flux): no width and no centre. A prior flat in ln(flux) would be 1 / flux in the
      flux, which piles the posterior of a faint epoch up at zero.
      - psf_n_prior_width, psf_fwhm_prior_width, psf_e_prior_width: The widths of the Gaussian
        priors on the PSF of each image, centred on the values given: the Moffat index n, the
        natural log of the FWHM (so a relative width) and each ellipticity component e1, e2
        (psf.moffat_to_shape; these are the coordinates the PSF is sampled in)
      - psf_basis_prior_width: For a model with the basis PSF, in place of the three above: the width
        of the Gaussian prior on each basis coefficient of each image, centred on the values given
        (the projection of the supplied PSF), one value or one per mode (K,). Required with the basis PSF.
      - sky_prior_width: The width of the Gaussian prior on each image's sky level, centred
        on its initial value (the pipeline's estimate), in the sky's units (flux per arcsec^2):
        one value or one per image (N,). None for no prior (the sky is then constrained by
        the data alone, and its common level only through the host prior on the scene).
      - scene_scale_prior_width: The width (natural log) of the Gaussian prior on log of the
        scene scale factor, centred on its initial value; broad (3 = a factor of 20 at one
        sigma) so it acts as a soft log-uniform prior. None for no prior (improper flat in log).
    """
    # Collect prior configuration
    P = model.meta.shapes["P"]
    crtan0 = jnp.array(model.meta.crtan0)
    ps_center0 = jnp.array(model.meta.ps_center0)
    psf_kind = model.meta.psf_kind
    if psf_kind == "basis":
        psf_coef0 = jnp.array(model.meta.psf_coef0)  # (N, K)
        if psf_basis_prior_width is None:
            raise ValueError("the basis PSF needs psf_basis_prior_width: the prior width of its coefficients, one value or one per mode")
        psf_basis_prior_width = np.broadcast_to(np.asarray(psf_basis_prior_width, dtype=float), np.shape(model.meta.psf_coef0)[1:]).copy()
        if not (np.all(np.isfinite(psf_basis_prior_width)) and np.all(psf_basis_prior_width > 0)):
            raise ValueError("psf_basis_prior_width must be positive")
        psf_basis_precision = jnp.array(1.0 / psf_basis_prior_width**2)
    else:
        psf_n0 = jnp.array(model.meta.psf_n0)
        psf_fwhm0 = jnp.array(model.meta.psf_fwhm0)
        psf_e10 = jnp.array(model.meta.psf_e10)
        psf_e20 = jnp.array(model.meta.psf_e20)
    sky0 = jnp.array(model.meta.sky_I0)
    if sky_prior_width is not None:
        sky_prior_width = np.broadcast_to(np.asarray(sky_prior_width, dtype=float), np.shape(model.meta.sky_I0)).copy()
        if not np.all(sky_prior_width > 0):
            raise ValueError("sky_prior_width must be positive")
        sky_precision = jnp.array(1.0 / sky_prior_width**2)
    not_template = jnp.array(~model.meta.is_template)
    host_prior = host_prior_loc if isinstance(host_prior_loc, Prior) else load_prior(host_prior_loc)
    # Keep the prior object and the widths reachable from the model, e.g. for
    # a sampler that needs the sigma(t) schedule or wants to seed a mass
    # matrix from the prior widths.
    model.meta.host_prior = host_prior
    if not 0.0 <= float(prior_t_min) < 1.0:
        raise ValueError(f"prior_t_min must be in [0, 1), got {prior_t_min}")
    sde = host_prior.sde
    model.meta.prior_t_min = float(prior_t_min)
    model.meta.prior_sde = VESDE(float(sde.sigma(float(prior_t_min))), float(sde.sigma_max), float(sde.data_mean))
    prior_sde = model.meta.prior_sde
    model.meta.prior_scene_factor = float(prior_scene_factor)
    log_prior_scene_factor = float(jnp.log(prior_scene_factor))
    model.meta.prior_widths = {
        "wcs": wcs_prior_width,
        "ps_position": ps_position_prior_width,
        "psf_n": psf_n_prior_width,
        "psf_fwhm": psf_fwhm_prior_width,
        "psf_e": psf_e_prior_width,
        "psf_basis": psf_basis_prior_width,
        "scene_scale": scene_scale_prior_width,
        "sky": sky_prior_width,
    }
    log_scene_scale0 = float(jnp.log(model.meta.scene_scale0))

    def _nuisance_log_prior(self):
        """Every prior term except the host prior on the scene pixels (all
        Gaussian, no network); see log_prior_nuisance."""
        lp = 0.0

        # Prior on image positions (crtan, for image alignment)
        lp = lp - 0.5 * ap.backend.sum(
            ((self.models.sky_batch_model.target.crtan - crtan0) / wcs_prior_width) ** 2
        )

        for p in range(P):
            # Prior on point source positions
            lp = lp - 0.5 * ap.backend.sum(
                (
                    (self.models[f"ps_batch_model_{p}"].model.center.value - ps_center0[p])
                    / ps_position_prior_width
                )
                ** 2
            )

            # Prior on point source fluxes: flat in the flux on flux > 0, which
            # in the sampled coordinate ln(flux) is + ln(flux). Template images
            # carry no point source (flux = allflux * 0), so take the log of
            # `allflux` (always > 0) and mask with not_template. Using `flux`
            # here would give log(0) * 0 = nan for every template image.
            log_allflux = jnp.log(self.models[f"ps_batch_model_{p}"].model.flux.allflux.value)
            lp = lp + ap.backend.sum(log_allflux * not_template)

        # PSF prior (the PSF params are per image, shape (N,) or (N, K), so sum over images)
        psf = self.models.pixelated_batch_model.model.psf
        if psf_kind == "basis":
            lp = lp - 0.5 * ap.backend.sum(psf_basis_precision * (psf.weights.coef.value - psf_coef0) ** 2)
        else:
            lp = lp - 0.5 * ap.backend.sum((psf.n.value - psf_n0) ** 2) / psf_n_prior_width**2
            lp = lp - 0.5 * ap.backend.sum(jnp.log(psf.Rd.fwhm.value / psf_fwhm0) ** 2) / psf_fwhm_prior_width**2
            lp = lp - 0.5 * ap.backend.sum((psf.q.e1.value - psf_e10) ** 2 + (psf.q.e2.value - psf_e20) ** 2) / psf_e_prior_width**2

        # Prior on the sky levels (per image)
        if sky_prior_width is not None:
            lp = lp - 0.5 * ap.backend.sum(sky_precision * (self.models.sky_batch_model.model.I0.value - sky0) ** 2)

        # Soft log-uniform prior on the scene scale factor
        if scene_scale_prior_width is not None:
            log_scale = jnp.log(self.models.pixelated_batch_model.model.scale.value)
            lp = lp - 0.5 * ((log_scale - log_scene_scale0) / scene_scale_prior_width) ** 2

        return lp

    @ap.param.forward
    def log_prior_nuisance(self):
        """
        The prior on everything except the scene pixels: image alignment,
        point source positions and log fluxes, PSF shape, sky, scene scale. All
        Gaussian and independent of t, and cheap (no network), so a sampler
        can update these blocks with the scene held fixed without evaluating
        the host prior.
        """
        return _nuisance_log_prior(self)

    @ap.param.forward
    def log_prior(self, t=0.0, pair=False):
        """
        Unnormalized log prior. `t` in [0, 1] is the diffusion time of the
        host-galaxy prior: the pixel prior is evaluated at noise level
        sigma(t) of the sampler's VE schedule (model.meta.prior_sde), so t=1
        is the broadest (nearly Gaussian) prior and t=0 the sharpest one the
        sampler uses: the one the model was trained on, or sigma(prior_t_min)
        of the model's own schedule when prior_t_min > 0. The Gaussian
        priors on the other parameters do not depend on t.

        If `self.meta.prior_energy_offset` is set to a function of sigma, its
        value is subtracted from every scene pixel's energy before the sum
        (host_prior.log_prob's `pixel_offset`): a sampler sets it to the
        typical per-pixel energy at each sigma so the float32 total stays
        small enough to resolve Metropolis differences. A function of sigma
        alone leaves every ratio at fixed t unchanged.

        The sum over the scene pixels is a double-float one (ddsum): with
        `pair` the result is the pair (hi, lo), for the Metropolis tests of
        the sampler; otherwise hi, the float32 nearest to the sum.
        """
        lp = _nuisance_log_prior(self)
        # Prior on pixel fluxes (in the prior's own units: the scene scale absorbs the rest)
        # the prior sees the scene prior_scene_factor times brighter than the likelihood does
        log_pix = self.models.pixelated_batch_model.model.I.logI.value + log_prior_scene_factor  # the stored log scene, no log(exp())
        sigma = prior_sde.sigma(t)  # the sampler's schedule (sigma_min raised by prior_t_min)
        offset_fn = getattr(self.meta, "prior_energy_offset", None)
        pixel_offset = offset_fn(sigma) if offset_fn is not None else 0.0
        total = dd_add(host_log_prob_pair(host_prior, log_pix, sigma, pixel_offset), as_pair(jnp.asarray(lp, log_pix.dtype)))
        return total if pair else total[0]

    model.log_prior_nuisance = types.MethodType(log_prior_nuisance, model)
    model.log_prior = types.MethodType(log_prior, model)

    return model
