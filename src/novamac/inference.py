"""
The Novamac class: one transient scene (one band), its data, the model
built from it, the sampler that draws from the posterior, and the
diagnostics and plots that read the sampler's products.

    nm = Novamac(data=..., variance=..., mask=..., is_template=..., crpix=..., crtan=...,
                 crval=..., CD=..., psf_n=..., psf_Rd=..., psf_q=..., psf_PA=...,
                 zeropoint=27.5, ps_center=[[x, y]], sky=..., sky_err=...,
                 prior="path/to/prior/final", out_dir="fits/01234567", name="01234567_g")
    nm.sample()
    nm.plot_all()

Everything the inference needs is given at construction; the data-specific
preparation (cutting cutouts, reading WCS and PSF calibrations, units) stays
outside the package. Optional inputs are estimated from the data when not
given: the initial scene (a drizzled stack of the template visits, see
init_scene.py), the per-image sky (border median) and the initial
point-source fluxes (difference photometry against that stack). Every
sampler setting is a class attribute with a documented default; pass any of
them as keywords to override per instance, or set them on the class to
change the default for every instance.

The run (see tether.py for the method)
--------------------------------------
  tether   every chain starts at the initial scene and goes down a ladder of
           noise levels rho, each at its own pace (pace.py): at a level it
           runs tether cycles until its log likelihood has stopped rising,
           then its prior-side scene z is taken to the next level by the
           prior's reverse diffusion. A level lasts at most its entry of
           tether_cycles.
  hold     hold_steps of plain HMC on the posterior, L(x) times the prior at
           its smallest noise level, started from z taken to that level. The
           step sizes adapt for hold_adapt_chunks chunks, then every kernel
           is fixed and the saved states are the posterior draws.

Throughout, the scene and the non-scene parameters (sky levels, point source
fluxes, alignment, PSF, source position) move in separate HMC transitions
with their own step sizes, and once per chunk the sky levels and fluxes are
redrawn from their exact conditional (hmc.make_linear_gibbs_fn). The mass
matrices are diagonal Gauss-Newton estimates (sampler.setup_inverse_mass,
jacobian.SceneJacobian), set when a chain arrives at a level and at the
hold start; nothing about them is learned from the chain. The step size is
adapted per chain every chunk_steps and is the one thing to watch: a
collapsing step size means some direction is badly preconditioned or the
target is misbehaving.

Products: see products.py. The plots and diagnostics work off those files,
so a run can be sampled in one job and plotted in another by constructing
the same Novamac again.
"""

import dataclasses
import json
import traceback
from functools import partial

import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np

from . import _backend
from ._backend import DTYPE
from .build_likelihood import build_likelihood
from .build_prior import build_prior, training_floor
from .hmc import (
    SCORE_FIELDS,
    adapt_step_size,
    block_indices,
    make_hold_runner,
    make_linear_gibbs_fn,
    make_log_parts,
    make_nuisance_log_lik,
    make_nuisance_log_prior,
    make_scene_log_lik,
    make_score_fn,
    make_sigma_fn,
    make_target,
    sampler_sde,
    settled_step_size,
)
from .grf_prior import grf_prior
from .host_prior import LogFluxTransform, Prior, load_prior
from .init_scene import (
    aperture_fluxes,
    border_sky,
    cd_arcsec,
    data_pixel_scale,
    difference_fluxes,
    prepare_initial_scene,
)
from .jacobian import SceneJacobian
from .pace import LevelPacer, _robust_sigma
from .products import RunFiles, likelihood_flux_moments
from .psf import basis_psf_images, fit_moffat_psfs, load_psf_basis, project_psf
from .sampler import (
    calibrate_prior_offset,
    calibrate_tweedie_variance,
    flat_data_weight,
    linear_coordinates,
    parameter_blocks,
    save_chain_states,
    setup_inverse_mass,
    start_time,
    write_trace,
)
from .tether import (
    TETHER_TRACE,
    make_lower_fn,
    make_tether_runner,
    tether_levels,
    tether_scene_inverse_mass,
    tether_tie_width,
)
from .utils import Timer, enable_console_logging, fit_noise_model, log, save_json

NATIVE_PRIOR_PIXEL_ARCSEC = 0.2  # the pixel of a host prior whose config does not give one (the Rubin pixel)


class Novamac:
    """Transient scene inference for one band. See the module docstring."""

    # Sampler settings (class-level defaults; any of them can be passed as a
    # keyword to the constructor)
    #####################################################################
    seed = 42
    # Chains run in parallel on one device and are independent. 16 is enough to
    # tell a chain that has settled in a worse place from the population (the
    # self-pacing and the end-of-run check both compare a chain with the others).
    num_chains = 16
    num_integration_steps = 8  # leapfrog steps of a scene transition (the tether's joint move, the hold's scene move)
    nuisance_integration_steps = 8  # leapfrog steps of a non-scene transition

    # The ladder: tether_levels values of rho (the prior's noise level, in ln I)
    # spaced geometrically from tether_rho_start down to tether_rho_end (None:
    # the prior's smallest noise level). The top has to be far above the
    # prior's data scale, where the prior is smooth and every chain can reach
    # any kind of scene; the bottom is where the tie is tight enough for the
    # hold to take over, and need not be the prior's smallest level (the hold
    # starts from z taken the rest of the way by the reverse diffusion).
    tether_rho_start = 50.0
    tether_rho_end = 0.14745
    tether_levels = 8
    # The most cycles a chain may spend at each level: one number, or one per
    # level (multiples of chunk_steps). The chains leave a level when their log
    # likelihood has stopped rising, usually long before this; the last level,
    # where the scene's detail is fitted, gets twice the room.
    tether_cycles = (512, 512, 512, 512, 512, 512, 512, 1024)
    tether_lower_steps = 32  # Heun steps of the prior's reverse diffusion that take z from one level to the next
    # Self-pacing (pace.LevelPacer). A block is one chunk of cycles.
    # tether_pace_blocks: the window in which a chain's log likelihood must
    # have stopped rising (its two halves are compared). tether_pace_sigma: a
    # settled chain further than this many robust standard deviations below the
    # other chains at its level is marked when it goes down, and a chain that
    # far below the others over the draws is marked at the end of the run
    # (trace "pace_let_through", "chain_clipped"). Nothing is done to a marked
    # chain: its states are in the products for whoever reads them to judge.
    tether_pace_blocks = 4
    tether_pace_sigma = 6.0
    # The tie's mean shift (tether.py) needs the true per-pixel variance of a
    # clean scene given a noisy one: measured at setup on this many samples of
    # the prior at this many noise levels (sampler.calibrate_tweedie_variance).
    tether_shift_samples = 16
    tether_shift_sigmas = 12
    tether_rewarm_chunks = 8  # chunks of fast step size adaptation at the start of the run and of the hold

    # The hold: plain HMC on the posterior. The step sizes keep adapting for
    # hold_adapt_chunks chunks and are then frozen, and the states saved from
    # then on (trace "draws_from_step") are the posterior draws: an adaptation
    # that depends on the state would break the fixed-kernel stationarity the
    # draws rely on. The default leaves hold_steps / 2 steps of draws.
    hold_steps = 768
    hold_adapt_chunks = 16
    # The step size the draws use is, per chain, the median of the step sizes
    # that reached the target acceptance over the last hold_settle_chunks
    # chunks of the adaptation (hmc.settled_step_size), not the value the
    # adaptation holds when it stops: the adaptation alternates between a step
    # that works and one step_up larger that does not, so the last value is
    # often past the chain's stability edge, and a chain fixed there accepts
    # nothing for the rest of the run.
    hold_settle_chunks = 8
    hold_initial_step_size = 0.1  # the hold's scene step size before its adaptation (a different kernel from the tether's)
    # The non-scene step size is cut by this factor once when the hold starts,
    # where the target changes (plain likelihood, every block released),
    # instead of waiting for the adaptation to walk it down ...
    hold_step_factor = 0.8
    # ... and by this factor for a chain that reaches the level at which a
    # block is released: the new coordinates are stiffer than the ones the step
    # size was adapted on. The adaptation then runs at its fast rates for
    # rewarm_chunks chunks.
    release_step_factor = 0.9
    rewarm_chunks = 4
    chunk_steps = 32  # the jitted unit of work: step size adaptation period, linear refresh period, one block of the pacing
    save_every = 64  # model state written to disk every save_every steps (a multiple of chunk_steps)

    # The hold's inverse mass on a scene pixel is its Gauss-Newton variance,
    # 1 / (likelihood curvature + 1 / sigma_min^2), plus this fraction of
    # sigma_min^2: a floor, so that a pixel the data pin down hard still moves
    # on the scale of the prior's smallest noise level.
    mass_sigma_fraction = 0.5

    # Parameter blocks (sampler.BLOCK_NAMES). A block is frozen at its initial
    # values while a chain's level is above the diffusion time in release_t (1:
    # free from the start). The PSF is released last, once the scene is nearly
    # clean (noise level about 0.25 in ln I): 0.17 is the last level of the
    # default ladder on a prior with sigma in [0.05, 470]. On a prior with a
    # different noise range, set it to the diffusion time of the level wanted.
    release_t = {
        "scene_scale": 1,
        "sky": 1,
        "alignment": 1,  # per-image crtan
        "ps_flux": 1,
        "ps_center": 1,
        "psf": 0.17,
    }
    # The scene scale is the unit conversion between the prior's scene and the
    # data (scene_scale0). Free, it would let one coordinate absorb a global
    # brightness offset between the data and the prior's expectation; it is
    # degenerate with the scene's level, so it stays at the unit conversion.
    freeze_scene_scale = True
    # Blocks (by name) never released whatever release_t says: they stay at
    # their initial values, e.g. ("psf",) to keep the PSF handed to the constructor.
    frozen_blocks = ()
    # Once per chunk the sky levels and point source fluxes are redrawn from
    # their exact conditional given everything else (hmc.make_linear_gibbs_fn):
    # the model is linear in them, so with a fixed variance plane this is a
    # weighted least-squares solve per image; with the variance from the model
    # that solve is the proposal of a Metropolis-Hastings move per image.
    # Only released coordinates take part. The conditional's mean
    # and covariance (the likelihood's alone, before the prior and the
    # positivity of the flux) are stored per chunk: they are the
    # likelihood-only fluxes of products.likelihood_flux_moments.
    linear_gibbs = True
    # Where the likelihood takes the variance of a data pixel from. "model":
    # the noise model floor + gain x max(model image, 0) per image
    # (build_likelihood). A pipeline variance plane is built from the pixel
    # values, so it is correlated with each pixel's own noise, and a fit that
    # uses it as fixed weights is biased faint; the model's variance is not.
    # floor (read noise and dark current, data units^2) and gain (data units
    # per electron) are the inputs noise_floor and noise_gain, or are fitted
    # per image as a straight line of the variance plane against the data
    # (utils.fit_noise_model). The data should then hold the sky, with `sky`
    # the pipeline's sky estimate and `sky_err` its uncertainty: the sky model
    # carries the sky and its variance. For sky-subtracted data the fitted
    # floor absorbs the sky's variance instead. "plane": the given weight /
    # variance plane as fixed weights. Either way the plane marks the bad
    # pixels and serves the setup (initial values, masses).
    variance_model = "model"
    # jax matmul / convolution precision for float32 ("highest", "high" or
    # "default"; see _backend). Applied at the start of sample() (it changes
    # what jax compiles).
    matmul_precision = "highest"
    # The host prior's per-pixel energy level is subtracted inside its sum
    # (model.meta.prior_energy_offset, a function of sigma; see build_prior):
    # the raw total is ~1e7 at small sigma, where float32 resolves only ~1, and
    # a Metropolis test needs ~0.01. The level is calibrated once at setup on
    # this object's initial scene noised to prior_offset_sigmas values of sigma
    # and interpolated in log sigma. The logged log prior then reads as
    # "distance from a typical noised scene at this sigma".
    prior_energy_offset = True
    prior_offset_sigmas = 64

    # Step size adaptation, per chain and per chunk: multiplied by step_down
    # below target_acceptance - acceptance_tol, by step_up above
    # target_acceptance + acceptance_tol; the *_warmup rates apply for the
    # first chunks of the run and of the hold and after a block release, where
    # the step size has far to go.
    initial_step_size = 0.1
    target_acceptance = 0.6
    acceptance_tol = 0.05
    step_down, step_up = 0.5, 1.4
    step_down_warmup, step_up_warmup = 0.1, 1.8
    stuck_acceptance = 0.1  # a chain whose acceptance over a chunk is below this is named in the log

    # |ln I| beyond this overflows exp() in float32 (the limit is ~88). The
    # scene is kept in this box by reflection (hmc.fold_into_box); a run never
    # comes near it unless something has gone wrong.
    max_abs_log_scene = 80.0
    # Reflecting walls on each point source's position, this far (arcsec, each
    # axis) from the input position; None for no walls. The input position is
    # good to a few data pixels at worst, and without the walls a position can
    # run away while the likelihood is soft (the upper levels) and never
    # return. The walls are reflections in the leapfrog, not a clipped
    # coordinate: beyond a clip the density is flat while its gradient is not,
    # and a chain that gets there loses its acceptance.
    ps_position_range = 0.6

    # Initial scene (init_scene.py). Pixels below init_threshold_sigma x the
    # stack's own noise (measured on it, scaled per pixel by the coverage) are
    # blended toward zero flux, which the prior's transform puts on its sky
    # pedestal; None disables. init_sky_border: per-image residual sky
    # subtracted before stacking (and the default initial sky): median of this
    # many border pixels (0: none). The stack uses the templates if there are
    # at least init_min_templates, otherwise every image. init_subsample:
    # subpixels per scene pixel into which each data pixel is cut.
    init_threshold_sigma = 3.0
    # init_fill_sigma: the scene pixels no image covers (the PSF margin, and
    # the corners the rotated visits miss) are filled by a smooth extension
    # of the covered pixels (init_scene.fill_uncovered, Gaussian relaxation
    # with this sigma in scene pixels) instead of starting on the pedestal,
    # so a source cut by the edge of the data tails off rather than ending in
    # a cliff; 0 leaves them on the pedestal.
    init_fill_sigma = 4.0
    init_sky_border = 5
    init_min_templates = 4
    init_subsample = 5
    # Initial point-source fluxes when none are given. init_flux_method
    # "difference": like a difference-imaging pipeline, the raw template stack
    # is resampled into each epoch, epoch and template are PSF-matched to a
    # Gaussian init_psf_match x the broadest epoch's, and a point source plus
    # a flat background is fitted to the difference within init_fit_fwhm x
    # the matched FWHM (init_scene.difference_fluxes); non-positive transient
    # epochs take the value interpolated in mjd from the positive ones.
    # "model": aperture photometry (init_aperture_fwhm x the Moffat FWHM) of
    # the data minus the raw stack rendered through the forward model (the
    # stack is PSF-blurred already, so the host is blurred twice).
    init_flux_method = "difference"
    init_psf_match = 1.1
    init_fit_fwhm = 1.0
    init_aperture_fwhm = 1.5

    # Prior configuration (build_prior). prior_scene_factor: the host prior is
    # shown the scene this many times brighter than the likelihood renders it
    # (ln I + ln(factor) goes to the prior); 1 switches it off.
    prior_scene_factor = 1.0
    # prior_t_min: the diffusion time the host prior is shown is
    # t_a = prior_t_min + (1 - prior_t_min) * t, i.e. the prior is used as if
    # trained with sigma_min = sigma(prior_t_min) (build_prior sets
    # model.meta.prior_sde, and the sampler's sigma(t), ladder, masses and
    # offset table all follow that schedule): for a prior that is not well
    # trained at its own smallest noise level. 0 = the prior's own schedule.
    prior_t_min = 0.0
    # The Gaussian prior widths of the non-scene parameters.
    prior_widths = {
        "wcs": 0.02,  # arcsec; None = one data pixel
        "ps_position": 0.2,  # arcsec; a data pixel: the input position is at least that good
        # the PSF is sampled as (n, FWHM, e1, e2) per image (psf.moffat_to_shape)
        "psf_n": 0.2,
        "psf_fwhm": 0.02,  # relative
        "psf_e": 0.01,  # each ellipticity component, e = (1 - q) / (1 + q)
        # the basis PSF (the input psf_basis) is sampled as its coefficients per image: the width of each
        # coefficient about the projection of the supplied PSF image, one value or one per mode (K,). No
        # default: it is how far the supplied PSF models are from the true PSF, in the basis at hand.
        "psf_basis": None,
        "scene_scale": 2.0,  # natural log; None for an improper flat prior
    }

    def __init__(
        self,
        data,
        *,
        is_template,
        crpix,
        crtan,
        crval,
        CD,
        zeropoint,
        ps_center,
        prior=None,
        psf_n=None,
        psf_Rd=None,
        psf_q=None,
        psf_PA=None,
        psf_images=None,
        psf_basis=None,
        weight=None,
        variance=None,
        mask=None,
        psf_shape=None,
        psf_upsample=1,
        ps_upsample=None,
        ps_flux=None,
        sky=None,
        sky_err=None,
        noise_floor=None,
        noise_gain=None,
        init_image=None,
        prior_pixel_scale=None,
        scene_pixel_scale=None,
        band="",
        out_dir=".",
        name="novamac",
        target_names=None,
        mjd=None,
        reference_flux=None,
        verbose=True,
        **settings,
    ):
        """
        Shapes: N images of H x W pixels, P point sources.

        Data (required):
          data (N, H, W)            cutouts, one per epoch, in the data's flux units
          weight or variance (N, H, W)  inverse variance / variance per pixel (one of them)
          mask (N, H, W)            True for pixels to ignore (default: none)
          is_template (N,)          True for epochs without the transient
          crpix (N, 2), crtan (N, 2), crval (2,), CD (N, 2, 2)
                                    WCS per image: reference pixel (col, row), its
                                    tangent-plane position (arcsec), the tangent
                                    point (world coords) and the pixel matrix
                                    (arcsec or degrees per pixel)
          psf_n, psf_Rd, psf_q, psf_PA (N,)  Moffat PSF per image (Rd in data pixels, PA in rad), or
          psf_images (N, h, w)      PSF images instead, fitted with the Moffat model (novamac.psf)
          psf_basis                 with psf_images: the basis PSF in place of the Moffat (novamac.psf).
                                    A dict {"mean": (n, n), "modes": (K, n, n)} or the path of an npz
                                    file with those arrays (psf.load_psf_basis; slice the modes or use
                                    its n_modes for the leading ones). psf_images are then effective
                                    PSFs at the data's pixel scale (the pipeline's PSF model at the
                                    transient, centred on the middle pixel), whatever psf_upsample;
                                    each is projected onto the basis, and the coefficients are
                                    sampled under a Gaussian prior centred on that projection with
                                    the widths prior_widths["psf_basis"] (required)
          psf_shape, psf_upsample   footprint of the rendered PSF in data pixels (default: the PSF
                                    images' size, else 15 x 15; the basis images' size with
                                    psf_basis) and the oversampling of the PSF (images and model
                                    alike; of the render alone, and odd, with psf_basis)
          ps_upsample               oversampling of the PSF image the point source is placed with
                                    (default: psf_upsample). Placing it interpolates the image, which
                                    biases the flux low by 0.1 to 0.6% at 3x and 0.01 to 0.02% at 15x
                                    (build_likelihood)
          zeropoint                 AB zero point of the data: 1 data unit = 10^((8.90 - zp) / 2.5) Jy
          ps_center (P, 2)          initial tangent-plane position of the point source(s), arcsec
          prior                     host prior checkpoint directory, or a loaded host_prior.Prior. None: the
                                    fallback, a Gaussian random field (grf_prior.py) on 128 x 128 scene
                                    pixels of scene_pixel_scale (default: half the data's pixel)

        Optional initial values (estimated from the data when None):
          ps_flux (P, N)            initial point-source flux per image (aperture photometry)
          sky (N,)                  initial residual sky per image, flux per arcsec^2 (border median)
          sky_err (N,) or float     1 sigma uncertainty of `sky`, same units: the sky is then sampled
                                    under a Gaussian prior centred on `sky`, which defaults to 0 here
                                    (sky-subtracted data) instead of the border median. None: no
                                    prior on the sky
          noise_floor, noise_gain (N,) or float  the noise model of variance_model="model": variance =
                                    floor + gain x max(model, 0) per pixel, floor in data units^2 (read
                                    noise and dark current), gain in data units per electron. None:
                                    fitted from the variance plane against the data (see the
                                    variance_model setting; best with data that hold the sky)
          init_image (Hs, Ws)       initial scene on the scene grid, data units per arcsec^2
                                    (drizzled stack of the templates)

        Geometry: the scene grid is the prior's training grid (the prior is
        size-locked), at scene_pixel_scale (default: the prior's pixel,
        prior_pixel_scale x the prior's pooling factor; prior_pixel_scale
        defaults to the prior config's pixel scale or 0.2 arcsec). The scene is
        centred on ps_center[0].

        Products and plots go to out_dir with the prefix `name`. target_names,
        mjd and reference_flux (e.g. a catalogue light curve, (N,)) are used
        for labels and plots only. verbose logs progress to stdout. Any other
        keyword must be a sampler setting (see the class attributes).
        """
        if verbose:
            enable_console_logging()
        unknown = set(settings) - set(self.setting_names())
        if unknown:
            raise TypeError(f"unknown settings {sorted(unknown)}; see Novamac.setting_names()")
        for k in ("release_t", "prior_widths"):  # never share a mutable default
            setattr(self, k, dict(getattr(self, k)))
        for k, v in settings.items():
            setattr(
                self, k, dict(getattr(self, k), **v) if isinstance(getattr(self, k), dict) else v
            )

        # Data
        self.data = np.asarray(data, dtype=float)
        if self.data.ndim != 3:
            raise ValueError(f"data must be (N, H, W), got {self.data.shape}")
        if (weight is None) == (variance is None):
            raise ValueError("give exactly one of weight and variance")
        if weight is None:
            variance = np.asarray(variance, dtype=float)
            weight = np.where(
                np.isfinite(variance) & (variance > 0),
                1.0 / np.where(variance > 0, variance, 1.0),
                0.0,
            )
        self.weight = np.asarray(weight, dtype=float)
        self.mask = (
            np.zeros(self.data.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        )
        self.is_template = np.asarray(is_template, dtype=bool)
        self.crpix = np.asarray(crpix, dtype=float)
        self.crtan = np.asarray(crtan, dtype=float)
        self.crval = np.asarray(crval, dtype=float)
        self.CD = np.asarray(CD, dtype=float)
        self.psf_upsample = int(psf_upsample)
        self.ps_upsample = None if ps_upsample is None else int(ps_upsample)
        given = [a is not None for a in (psf_n, psf_Rd, psf_q, psf_PA)]
        self.psf_basis, self.psf_coef = None, None
        if psf_basis is not None:
            # The basis PSF: the supplied images projected onto the basis give the coefficients the PSF starts
            # from and its prior is centred on. The Moffat fitted to each projected image serves the setup alone
            # (initial fluxes, the scene's masses); the likelihood renders the basis PSF.
            if psf_images is None or any(given):
                raise ValueError("psf_basis takes psf_images (the supplied PSF of each epoch at the data's pixel scale), not Moffat parameters")
            if len(psf_images) != self.data.shape[0]:
                raise ValueError("psf_images must have one image per epoch")
            if self.psf_upsample % 2 != 1 or (self.ps_upsample or 1) % 2 != 1:
                raise ValueError("psf_upsample and ps_upsample must be odd with psf_basis")
            if self.prior_widths.get("psf_basis") is None:
                raise ValueError('psf_basis needs prior_widths["psf_basis"]: the prior width of the coefficients, one value or one per mode')
            self.psf_basis = load_psf_basis(psf_basis)
            if psf_shape is not None and tuple(int(s) for s in psf_shape) != self.psf_basis["mean"].shape:
                raise ValueError(f"psf_shape {tuple(psf_shape)} is not the basis images' {self.psf_basis['mean'].shape}")
            psf_shape = self.psf_basis["mean"].shape
            self.psf_coef = project_psf(psf_images, self.psf_basis)
            fitted = fit_moffat_psfs(basis_psf_images(self.psf_basis, self.psf_coef))
            psf_n, psf_Rd, psf_q, psf_PA = (fitted[k] for k in ("psf_n", "psf_Rd", "psf_q", "psf_PA"))
        elif psf_images is not None:
            if any(given):
                raise ValueError(
                    "give either psf_images or the Moffat parameters psf_n, psf_Rd, psf_q, psf_PA, not both"
                )
            psf_images = [np.asarray(im, dtype=float) for im in psf_images]
            if len(psf_images) != self.data.shape[0]:
                raise ValueError("psf_images must have one image per epoch")
            fitted = fit_moffat_psfs(psf_images, upsample=self.psf_upsample)
            psf_n, psf_Rd, psf_q, psf_PA = (
                fitted[k] for k in ("psf_n", "psf_Rd", "psf_q", "psf_PA")
            )
            if psf_shape is None:
                h, w = psf_images[0].shape
                psf_shape = (h // self.psf_upsample, w // self.psf_upsample)
        elif not all(given):
            raise ValueError(
                "give the Moffat PSF parameters psf_n, psf_Rd, psf_q, psf_PA (all four) or psf_images"
            )
        self.psf_n, self.psf_Rd, self.psf_q, self.psf_PA = (
            np.asarray(a, dtype=float) for a in (psf_n, psf_Rd, psf_q, psf_PA)
        )
        self.psf_shape = (15, 15) if psf_shape is None else tuple(int(s) for s in psf_shape)
        self.zeropoint = float(zeropoint)
        self.ps_center = np.asarray(ps_center, dtype=float)
        if self.ps_center.shape == (2,):
            self.ps_center = self.ps_center[None, :]
        self.ps_flux = None if ps_flux is None else np.asarray(ps_flux, dtype=float)
        self.sky = None if sky is None else np.asarray(sky, dtype=float)
        self.sky_err = None if sky_err is None else np.broadcast_to(np.asarray(sky_err, dtype=float), (self.n_images,)).copy()
        self.noise_floor = None if noise_floor is None else np.broadcast_to(np.asarray(noise_floor, dtype=float), (self.n_images,)).copy()
        self.noise_gain = None if noise_gain is None else np.broadcast_to(np.asarray(noise_gain, dtype=float), (self.n_images,)).copy()
        self.init_image = None if init_image is None else np.asarray(init_image, dtype=float)
        self.band = str(band)
        self.name = str(name)
        self.files = RunFiles(out_dir, self.name)
        self.mjd = None if mjd is None else np.asarray(mjd, dtype=float)
        self.reference_flux = (
            None if reference_flux is None else np.asarray(reference_flux, dtype=float)
        )
        N = self.n_images
        self.target_names = (
            list(target_names)
            if target_names is not None
            else [f"target_t{int(t)}_{i}" for i, t in enumerate(self.is_template)]
        )
        for nm_, shape in (("weight", self.data.shape), ("mask", self.data.shape), ("is_template", (N,)), ("crpix", (N, 2)),
                           ("crtan", (N, 2)), ("crval", (2,)), ("CD", (N, 2, 2)), ("psf_n", (N,)), ("psf_Rd", (N,)),
                           ("psf_q", (N,)), ("psf_PA", (N,))):  # fmt: skip
            if getattr(self, nm_).shape != shape:
                raise ValueError(f"{nm_} must have shape {shape}, got {getattr(self, nm_).shape}")
        if self.ps_flux is not None and self.ps_flux.shape != (self.n_sources, N):
            raise ValueError(
                f"ps_flux must have shape {(self.n_sources, N)}, got {self.ps_flux.shape}"
            )
        if len(self.target_names) != N:
            raise ValueError("target_names must have one entry per image")
        unmasked = ~self.mask
        if not np.all(np.isfinite(self.data[unmasked])):
            raise ValueError("non-finite data in unmasked pixels")
        if not np.all(np.isfinite(self.weight[unmasked])) or np.any(self.weight[unmasked] < 0):
            raise ValueError("non-finite or negative weight in unmasked pixels")

        # Prior and units
        self.data_pixel_scale = data_pixel_scale(self.CD)
        if prior is None:  # the fallback (grf_prior.py)
            prior = grf_prior(pixel_scale=self.data_pixel_scale / 2 if scene_pixel_scale is None else scene_pixel_scale)
        self.prior = prior if isinstance(prior, Prior) else load_prior(prior)
        cfg = self.prior.config
        if prior_pixel_scale is None:
            prior_pixel_scale = cfg.get(
                "pixel_scale", cfg.get("patch", {}).get("pixel_scale", NATIVE_PRIOR_PIXEL_ARCSEC)
            )
        self.prior_pixel_scale = float(prior_pixel_scale)  # arcsec per native training pixel
        self.scene_pixel_scale = float(
            self.prior_pixel_scale * self.prior.pool_factor
            if scene_pixel_scale is None
            else scene_pixel_scale
        )
        self.scene_shape = (int(self.prior.size), int(self.prior.size))
        # The model renders scale * I with I in the prior's units (nJy per native
        # prior pixel; average pooling keeps the units) and scale * I in data
        # units per arcsec^2, so the scale is a fixed unit conversion,
        #     scale = (1 / prior pixel area) * (data units per nJy).
        self.njy_per_count = 10 ** ((8.90 - self.zeropoint) / 2.5) * 1e9
        self.scene_scale0 = 1.0 / (self.prior_pixel_scale**2 * self.njy_per_count)
        if self.prior.transform is None:
            # A prior without flux units (grf_prior). The initial scene still goes through the flux transform
            # (init_scene.py); its softening is the sky noise of a stack of the templates (of all images when
            # the stack uses them all), as a surface brightness in the scene's units.
            n_templates = int(np.sum(self.is_template))
            n_stack = n_templates if n_templates >= int(self.init_min_templates) else N
            good = unmasked & (self.weight > 0)
            noise = np.sqrt(np.median(1.0 / self.weight[good]) / n_stack) / self.data_pixel_scale**2  # data units per arcsec^2
            softening = float(noise / self.scene_scale0)
            self.prior = dataclasses.replace(self.prior, transform=LogFluxTransform(softening=softening),
                                             config={**cfg, "transform": {"softening": softening}})  # fmt: skip
        if self.init_image is not None and self.init_image.shape != self.scene_shape:
            raise ValueError(
                f"init_image must be on the scene grid {self.scene_shape} (the prior's), got {self.init_image.shape}"
            )

        self.likelihood_args = None  # built by prepare()
        self.init_info = None
        self.model = None  # built by build_model()
        self.trace = None  # the last sample() call's trace

    # Settings
    #####################################################################
    @classmethod
    def setting_names(cls):
        """Names of every sampler setting (the class attributes)."""
        return sorted(
            k for k, v in vars(Novamac).items()
            if not k.startswith("_") and not callable(v) and not isinstance(v, (property, classmethod, staticmethod))
        )  # fmt: skip

    def settings(self):
        """The settings in force for this instance."""
        return {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in ((k, getattr(self, k)) for k in self.setting_names())
        }

    @property
    def n_images(self):
        return self.data.shape[0]

    @property
    def n_sources(self):
        return self.ps_center.shape[0]

    # Preparation
    #####################################################################
    def prepare(self):
        """Initial sky, initial scene and the likelihood arguments (the
        initial fluxes are estimated in build_model, since they need the
        rendered scene). Idempotent."""
        if self.likelihood_args is not None:
            return self
        self._border = (
            border_sky(self.data, self.mask, self.init_sky_border) if self.init_sky_border else None
        )
        # the model's sky is a surface brightness (flux per arcsec^2); the
        # stack subtracts it per data pixel (self._sky_px), so the initial scene
        # carries whatever diffuse light the sky does not. The border median is
        # only the default sky when none is given.
        area = np.abs(np.linalg.det(cd_arcsec(self.CD)))
        if self.sky is None:  # with a prior (sky_err) its centre is the pipeline's sky, 0 when none is given
            self.sky = np.zeros(self.n_images) if self._border is None or self.sky_err is not None else self._border / area
        self._sky_px = self.sky * area
        scene, info = self._initial_scene(self.crtan)
        self.init_info = info
        self._prepare_noise_model()
        self.likelihood_args = {
            "data": self.data, "var": None, "weight": self.weight, "mask": self.mask, "band": self.band,
            "is_template": self.is_template, "crpix": self.crpix, "crtan": self.crtan, "crval": self.crval, "CD": self.CD,
            "psf_n": self.psf_n, "psf_Rd": self.psf_Rd, "psf_q": self.psf_q, "psf_PA": self.psf_PA,
            "psf_upsample": self.psf_upsample, "Hp": self.psf_shape[0], "Wp": self.psf_shape[1],
            "ps_center0": self.ps_center, "ps_flux0": None if self.ps_flux is None else np.clip(np.abs(self.ps_flux), 1e-30, None),
            "sky_I0": self.sky, "pix_scale": self.scene_pixel_scale, "pix_init": scene, "scene_scale0": self.scene_scale0,
            "zp": self.zeropoint, "target_names": self.target_names, "ps_upsample": self.ps_upsample,
            "noise_floor": self.noise_floor, "noise_gain": self.noise_gain, "psf_basis": self.psf_basis, "psf_coef": self.psf_coef,
        }  # fmt: skip
        return self

    def _prepare_noise_model(self):
        """variance_model "model": the noise floor and gain per image, fitted
        from the variance plane against the data where they were not given
        (utils.fit_noise_model), checked and logged. "plane": none."""
        if self.variance_model not in ("plane", "model"):
            raise ValueError(f"variance_model must be 'plane' or 'model', got {self.variance_model!r}")
        if self.variance_model == "plane":
            if self.noise_floor is not None or self.noise_gain is not None:
                raise ValueError("noise_floor / noise_gain are for variance_model='model'")
            return
        if (self.noise_floor is None) != (self.noise_gain is None):
            raise ValueError("give both noise_floor and noise_gain, or neither (they are then fitted from the variance plane)")
        usable = (self.weight > 0) & ~self.mask
        level = np.array([np.median(self.data[n][usable[n]]) for n in range(self.n_images)])  # the sky level of the data, per pixel
        plane = np.array([np.median(1.0 / self.weight[n][usable[n]]) for n in range(self.n_images)])
        if self.noise_floor is None:
            variance = 1.0 / np.where(self.weight > 0, self.weight, np.nan)
            self.noise_floor, self.noise_gain, scatter, curvature = fit_noise_model(self.data, variance, ~usable)
            source = (f"fitted from the variance plane against the data (rms scatter about the line {np.median(scatter):.2g} of the variance, "
                      f"max {scatter.max():.2g}; second-order term of a parabola over the data's range {np.median(curvature):+.2g} of the "
                      f"variance, largest {curvature[np.argmax(np.abs(curvature))]:+.2g})")  # fmt: skip
            # 1% of the variance for both: per-pixel calibrations (read noise, dark current, flat field) scatter a pipeline's
            # plane about the line by a fraction of a percent, and the parabola's term of one image is as noisy as that scatter
            if np.median(scatter) > 1e-2:
                log("WARNING: the variance plane is not a straight line in the data pixel by pixel, so it was not built from these pixel "
                    "values (or the data do not hold the sky): the fitted gain is then too shallow. Give noise_floor and noise_gain.")  # fmt: skip
            if abs(np.median(curvature)) > 1e-2:
                log("WARNING: the variance plane curves with the data (the second-order term above): the response may not be linear "
                    "at these fluxes, and the noise model is a straight line.")  # fmt: skip
            # a plane that does not rise with the flux (the fitted gain moves the variance by less than a part in a
            # million across the image's data, i.e. it is rounding): that image keeps its plane's level as a constant variance
            span = np.array([np.ptp(self.data[n][usable[n]]) for n in range(self.n_images)])
            flat = ~(self.noise_gain * span > 1e-6 * plane)
            if flat.any():
                self.noise_floor, self.noise_gain = np.where(flat, plane, self.noise_floor), np.where(flat, 0.0, self.noise_gain)
                log(f"the variance plane of {int(flat.sum())} of {self.n_images} images does not rise with the data: their variance is the "
                    "plane's median, whatever the model (variance_model='plane' keeps the plane pixel by pixel)")  # fmt: skip
        else:
            source = "given"
        model_var = self.noise_floor + self.noise_gain * np.maximum(level, 0.0)
        if not (np.all(np.isfinite(self.noise_floor)) and np.all(np.isfinite(self.noise_gain)) and np.all(self.noise_gain >= 0) and np.all(model_var > 0)):
            raise ValueError(f"{self.name}: the noise model is not usable (floor {self.noise_floor}, gain {self.noise_gain}): the gain must not "
                             "be negative and floor + gain x the data's level must be positive")  # fmt: skip
        text = (f"variance from the model: floor + gain x max(model, 0) per image, {source}; gain median {np.median(self.noise_gain):.4g} "
                f"(data units per electron), floor median {np.median(self.noise_floor):.4g}")  # fmt: skip
        if np.any(self.noise_gain > 0):
            electrons = np.where(self.noise_gain > 0, 1.0 / np.where(self.noise_gain > 0, self.noise_gain, 1.0), np.nan)  # per data unit
            text += (f", i.e. a read noise of {np.nanmedian(np.sqrt(np.maximum(self.noise_floor, 0.0)) * electrons):.3g} electrons; the data's "
                     f"level is {np.nanmedian(level * electrons):.4g} electrons per pixel (median)")  # fmt: skip
        log(text + f"; model variance at the data's level / the plane's median: {np.median(model_var / plane):.4f}")

    def _initial_scene(self, crtan):
        """The initial scene stacked with the given image offsets (init_scene.prepare_initial_scene)."""
        floor, pedestal, _ = training_floor(self.prior)
        return prepare_initial_scene(
            self.data, self.weight, self.mask, self.is_template, self.crpix, crtan, self.CD, self.scene_shape,
            self.scene_pixel_scale, self.ps_center[0], scene_scale=self.scene_scale0, transform=self.prior.transform,
            floor=floor, pedestal=pedestal, prior_scene_factor=self.prior_scene_factor, init_image=self.init_image, sky=self._sky_px,
            threshold_sigma=self.init_threshold_sigma, fill_sigma=self.init_fill_sigma, min_templates=self.init_min_templates,
            subsample=self.init_subsample,
        )  # fmt: skip

    def build_model(self):
        """The AstroPhot model (likelihood + prior), built once and cached.
        Every plot and diagnostic uses the same build, so the parameter
        layout matches the chain files. Estimates the initial fluxes on the way."""
        if self.model is not None:
            return self.model
        self.prepare()
        la = dict(self.likelihood_args)
        estimate = la["ps_flux0"] is None
        if estimate:
            la["ps_flux0"] = np.ones((self.n_sources, self.n_images))
        model = build_likelihood(**la)
        if estimate:
            self.ps_flux = self._estimate_fluxes(model)
            self.likelihood_args["ps_flux0"] = self.ps_flux
            for p in range(self.n_sources):
                model.models[f"ps_batch_model_{p}"].model.flux.allflux.value = self.ps_flux[p]
            model.meta.ps_flux0 = self.ps_flux
        widths = dict(self.prior_widths)
        if widths.get("wcs") is None:
            widths["wcs"] = self.data_pixel_scale
        widths["sky"] = self.sky_err
        self.model = build_prior(
            model, self.prior, prior_scene_factor=self.prior_scene_factor, prior_t_min=self.prior_t_min,
            **{f"{k}_prior_width": v for k, v in widths.items()},
        )  # fmt: skip
        return self.model

    def _estimate_fluxes(self, model):
        """The initial point-source fluxes per source and image (see
        init_flux_method); epochs without a detection start positive (the
        model's fluxes are positive). Templates get 1 (their flux is fixed
        at zero by the template indicator)."""
        if self.init_flux_method == "difference":
            return self._difference_fluxes()
        if self.init_flux_method != "model":
            raise ValueError(f"init_flux_method must be 'difference' or 'model', got {self.init_flux_method!r}")
        pix = model.models.pixelated_batch_model.model
        prepared = np.array(pix.I.logI.npvalue)  # the scene is stored as ln I (build_likelihood)
        raw = np.asarray(self.init_info["raw"], dtype=float) / self.scene_scale0
        pix.I.logI.value = np.log(np.where(raw > 0, raw, 1e-6 * max(float(raw.max()), 1e-30)))
        for p in range(self.n_sources):
            model.models[f"ps_batch_model_{p}"].model.flux.allflux.value = np.full(
                self.n_images, 1e-6
            )
        rendered = np.asarray(model().flatten("data")).reshape(self.data.shape)
        pix.I.logI.value = prepared
        residual = self.data - rendered
        fluxes = np.ones((self.n_sources, self.n_images))
        for p in range(self.n_sources):
            flux, err = aperture_fluxes(residual, self.weight, self.mask, self.crpix, self.crtan, self.CD, self.ps_center[p],
                                        self.psf_n, self.psf_Rd, self.init_aperture_fwhm)  # fmt: skip
            est = np.maximum(flux, err)
            est = np.where(np.isfinite(est) & (est > 0), est, 1.0)
            fluxes[p] = np.where(self.is_template, 1.0, est)
            sn = ~self.is_template
            log(
                f"initial flux of source {p} from aperture photometry ({self.init_aperture_fwhm:g} FWHM): "
                f"{np.array2string(flux[sn], precision=3)} +- {np.array2string(err[sn], precision=3)} on the {int(sn.sum())} transient epochs"
            )
        return fluxes

    def _difference_fluxes(self):
        """init_flux_method "difference": init_scene.difference_fluxes on the
        raw template stack with each epoch's Moffat PSF."""
        fluxes = np.ones((self.n_sources, self.n_images))
        sn = ~self.is_template
        for p in range(self.n_sources):
            flux, err, _ = difference_fluxes(
                self.data, self.weight, self.mask, self.is_template, self.crpix, self.crtan, self.CD, self.init_info["raw"],
                self.scene_pixel_scale, self.ps_center[0], self.ps_center[p], self._sky_px, self.psf_n, self.psf_Rd, mjd=self.mjd,
                radius_factor=self.init_fit_fwhm, match_factor=self.init_psf_match,
            )  # fmt: skip
            est = np.where(np.isfinite(flux) & (flux > 0), flux, 1.0)
            fluxes[p] = np.where(self.is_template, 1.0, est)
            log(
                f"initial flux of source {p} from the matched difference images (template = raw stack resampled per epoch, "
                f"PSF matched to {self.init_psf_match:g} x the broadest epoch, point source + background fitted within {self.init_fit_fwhm:g} FWHM; "
                f"non-positive epochs interpolated in mjd): {np.array2string(flux[sn], precision=3)} "
                f"+- {np.array2string(err[sn], precision=3)} on the {int(sn.sum())} transient epochs"
            )
        return fluxes

    def geometry_report(self):
        """Lines describing the pixel geometry: data cutouts, PSF footprint,
        scene grid and the prior's grid, plus the largest cutout the scene can
        model without PSF spill from outside its footprint."""
        self.prepare()
        N, H, W = self.data.shape
        Hp, Wp, up = self.psf_shape[0], self.psf_shape[1], self.psf_upsample
        Hpix, Wpix = self.scene_shape
        pix_scale = self.scene_pixel_scale
        ratio = self.data_pixel_scale / pix_scale  # scene pixels per data pixel (the upsampling)
        footprint = Hpix / ratio  # scene footprint in data pixels
        prior = self.prior
        psf_px = max(Hp, Wp)
        max_cutout = footprint - psf_px
        needed_scene = (H + psf_px) * ratio
        prior_pix = self.prior_pixel_scale * prior.pool_factor
        return [
            f"geometry: {N} cutouts of {H}x{W} data px at {self.data_pixel_scale:.4f} arcsec/px",
            f"  PSF: {Hp}x{Wp} data px, rendered at {up}x ({Hp * up}x{Wp * up} px)"
            + ("" if self.psf_basis is None else f"; basis PSF with {len(self.psf_basis['modes'])} modes (the Moffat fits serve the setup only)"),
            f"  scene: {Hpix}x{Wpix} scene px at {pix_scale:.4f} arcsec/px = {ratio:.2f}x upsampling, "
            f"footprint {footprint:.1f} data px ({Hpix * pix_scale:.1f} arcsec)"
            f"; scale = {self.scene_scale0:.4g} (ZP {self.zeropoint:g}: {self.njy_per_count:.4g} nJy/count, "
            f"prior pixel {self.prior_pixel_scale**2:g} arcsec^2)"
            + (f"; the prior sees the scene x{self.prior_scene_factor:g} brighter (prior_scene_factor)" if self.prior_scene_factor != 1 else ""),
            f"  prior: {'Gaussian field' if prior.architecture == 'grf' else 'trained'} on a {prior.size}x{prior.size} grid (pool {prior.pool_factor}), sigma in "
            f"[{prior.sigma_min:.3g}, {prior.sigma_max:.3g}]; one prior pixel = {prior_pix:.3f} arcsec vs the "
            f"{pix_scale:.4f} arcsec scene pixel (ratio {prior_pix / pix_scale:.2f}"
            + (": the prior sees structures that many times larger than it was trained on)" if abs(prior_pix / pix_scale - 1) > 1e-3 else ")"),
            f"  coverage: the convolution needs scene beyond the data by half the PSF on every side. "
            f"This cutout + PSF = {H + psf_px} data px = {needed_scene:.1f} scene px (scene has {Hpix}); "
            f"the largest cutout this scene models fully is footprint - PSF = {max_cutout:.1f} data px"
            + (f" and the {H}-px cutout exceeds it by {H - max_cutout:.1f} px (outer ring sees PSF spill from outside the scene)"
               if H > max_cutout else f", so the {H}-px cutout fits"),
        ]  # fmt: skip

    # Sampling
    #####################################################################
    def _level_cycles(self):
        """The most cycles a chain may spend at each level (tether_cycles, one entry per level)."""
        return np.broadcast_to(np.asarray(self.tether_cycles, dtype=int), (int(self.tether_levels),)).copy()

    def phase_of(self, step):
        """"tether" or "hold" for a step of the run in self.trace (before a run: of the longest possible tether phase)."""
        tether_total = int(self.trace["anneal_steps"]) if self.trace is not None else int(self._level_cycles().sum())
        return "tether" if step <= tether_total else "hold"

    def sample(self, seed=None):
        """Run the annealed tether and the hold (see the module docstring and
        tether.py) and write the products (products.py). Returns the trace
        dict (also kept as self.trace)."""
        n_chunk = int(self.chunk_steps)
        n_levels = int(self.tether_levels)
        cycles = self._level_cycles()
        if self.save_every % n_chunk != 0 or self.hold_steps % n_chunk != 0 or np.any(cycles % n_chunk != 0):
            raise ValueError("save_every, hold_steps and tether_cycles must be multiples of chunk_steps")
        C = self.num_chains
        timings = {}
        rng = jax.random.key(self.seed if seed is None else seed)
        files = self.files
        files.mkdir()
        if self.matmul_precision != _backend.MATMUL_PRECISION:
            _backend.configure(self.matmul_precision)
        log(f"matmul precision {_backend.MATMUL_PRECISION}, backend {jax.default_backend()}")

        with Timer("build model", timings):
            model = self.build_model()
        log(f"{self.name}: {self.n_images} cutouts ({int(self.is_template.sum())} templates), {self.n_sources} point source(s)")
        for line in self.geometry_report():
            log(line)
        with ck.ValidContext(model):
            x0, group1 = model.get_values()
        x0 = jnp.asarray(x0, dtype=DTYPE)
        group1 = jnp.asarray(group1, dtype=DTYPE)
        as_dev = lambda a: jnp.asarray(np.asarray(a), dtype=DTYPE)  # noqa: E731
        dim = x0.shape[0]
        log_lik, log_prior, images = make_log_parts(model, group1)
        log_prior_nuisance = make_nuisance_log_prior(model, group1)
        sde = sampler_sde(model)
        sigma_fn = make_sigma_fn(sde)
        pix = model.models.pixelated_batch_model.model
        scene_idx = block_indices(model, [pix.I.logI])
        scene_dev_idx = jnp.asarray(scene_idx)
        nuisance_idx = np.setdiff1d(np.arange(dim), scene_idx)
        n_scene = len(scene_idx)
        log_lik_nuisance = make_nuisance_log_lik(model, group1, pix.I.logI)
        log_lik_scene = make_scene_log_lik(model, group1, pix.I.logI)
        scene_mask = np.zeros(dim)
        scene_mask[scene_idx] = 1.0

        # The ladder
        rho, level_t = tether_levels(sde, self.tether_rho_start, self.tether_rho_end, n_levels)
        cycles_txt = f"{cycles[0]}" if np.all(cycles == cycles[0]) else "/".join(str(c) for c in cycles)
        t_start = float(start_time(sde, float(rho[0])))
        prior_scale = self.prior.config["sde"].get("data_std")
        if prior_scale is None:
            raise ValueError("the tie needs the prior's data scale (sde.data_std in its config.json)")
        prior_scale = float(prior_scale)
        width = tether_tie_width(rho, prior_scale)  # the tie's width r at every level
        inv_mass_z = 1.0 / (1.0 / rho**2 + width**2 / rho**4)  # z in the joint move: the prior at most 1 / rho^2 curved, plus the tie
        log(
            f"{n_levels} levels of at most {cycles_txt} cycles, rho = {rho[0]:.3g} ... {rho[-1]:.3g} in ln I (t = {level_t[0]:.3f} ... {level_t[-1]:.3f}; "
            f"sigma range [{sde.sigma_min:.3g}, {sde.sigma_max:.3g}]); tie width {width[0]:.3g} ... {width[-1]:.3g} (prior scale {prior_scale:.3g}); "
            f"{self.num_integration_steps} / {self.nuisance_integration_steps} leapfrog steps (scene / non-scene)"
        )
        if self.prior_t_min > 0:
            log(f"the prior is shown t_a = {self.prior_t_min:g} + {1 - self.prior_t_min:g} t (prior_t_min)")

        prior_offset_table = None
        if self.prior_energy_offset:
            rng, key_off = jax.random.split(rng)
            with Timer("prior energy offset calibration", timings):
                scene_log = np.asarray(x0)[scene_idx].reshape(pix.I.shape)
                prior_offset_table = calibrate_prior_offset(model, scene_log, key_off, self.prior_offset_sigmas)
        with Timer("Jacobian diagonals: geometry (analytic, includes compile)", timings):
            jac = SceneJacobian(
                self.crpix, self.crtan, self.CD, self.ps_center[0], self.scene_pixel_scale, pix.I.shape, self.data.shape[1:],
                self.weight, self.mask, self.psf_n, self.psf_Rd, self.psf_q, self.psf_PA, self.psf_shape, sub=self.psf_upsample,
            )  # fmt: skip
        for line in self.init_info["report"]:
            log(line)

        # The mean shift of the tie at every level (tether.py): (tie width^2 - true per-pixel variance) / 2
        rng, key_var = jax.random.split(rng)
        sig_cal = np.geomspace(float(sde.sigma_min), max(float(rho[0]), 2.0 * float(sde.sigma_min)), int(self.tether_shift_sigmas))
        with Timer("Tweedie residual variance calibration (includes compile)", timings):
            cal = calibrate_tweedie_variance(model, sig_cal, key_var, int(self.tether_shift_samples))
        v_pix = np.exp(np.interp(np.log(rho), np.log(cal["sigma"]), np.log(cal["pixel"])))  # the true per-pixel variance of ln I given z
        shift = 0.5 * np.clip(width**2 - v_pix, 0.0, None)
        log("mean shift of the tie = (tie width^2 - measured per-pixel Tweedie residual) / 2; rho: tie width^2 | measured | shift")
        for k in range(n_levels):
            log(f"  {rho[k]:8.4g}: {width[k] ** 2:9.4g} | {v_pix[k]:9.4g} | {shift[k]:.4g}")

        # Blocks: a non-scene coordinate moves for the chains whose level's diffusion time is at or below its t_release
        blocks = parameter_blocks(model, self.release_t)
        t_release = np.full(dim, np.inf)
        for b in blocks:
            if b.name == "scene_scale" and self.freeze_scene_scale:
                b.freeze()
            if b.name in self.frozen_blocks:
                b.freeze()
                log(f"{b.name} frozen at its initial values (frozen_blocks)")
            t_release[b.idx] = np.inf if b.t_release >= t_start else b.t_release
        scale0 = float(pix.scale.npvalue)

        def jacobian_terms(I_sq):
            return jac.curvature(I_sq, scale0).ravel(), jac.jj_diag(I_sq, scale0)

        with Timer("Jacobian diagonals (analytic, includes compile)", timings):
            I0_sq = np.exp(2.0 * np.asarray(x0, dtype=np.float64)[scene_idx]).reshape(pix.I.shape)
            curv_now, jj_now = jacobian_terms(I0_sq)
        if not np.all(np.isfinite(jj_now)):
            raise RuntimeError(f"{self.name}: non-finite Jacobian diagonal")
        with Timer("Gauss-Newton mass matrix (includes compile)", timings):
            inv_mass0, _, flat, gn_curv, precision = setup_inverse_mass(
                model, images, x0, scene_idx, blocks, self.weight, self.mask, scene_curvature=curv_now
            )
        if np.any(flat):
            t_release[flat] = -np.inf
            log(f"{int(np.sum(flat))} coordinates are constrained by neither the likelihood nor a proper prior and stay frozen")
        log(f"{dim} parameters: {n_scene} scene pixels")
        for b in blocks:
            log(f"  {b.name:11s} {len(b.idx):5d} coords, released at t <= {b.t_release:.3g}, median inv_mass0 {np.median(inv_mass0[b.idx]):.3g}")

        lin, gibbs_fn = None, None
        if self.linear_gibbs:
            lin = linear_coordinates(model, flat)
            data_flat, weight_flat = flat_data_weight(model)
            gibbs_fn = make_linear_gibbs_fn(images, as_dev(data_flat), as_dev(weight_flat), lin, noise=model.meta.noise)
            log(f"linear refresh once per chunk of {int(np.sum(lin['source'] < 0))} sky levels + {int(np.sum(lin['source'] >= 0))} point source fluxes")
        walls = {}
        center_idx = np.concatenate([b.idx for b in blocks if b.name == "ps_center"] or [np.zeros(0, dtype=int)]).astype(int)
        if self.ps_position_range is not None and len(center_idx):
            walls = {"wall_idx": center_idx, "wall_center": self.ps_center.ravel().astype(np.float32),
                     "wall_half": np.full(len(center_idx), self.ps_position_range, dtype=np.float32)}  # fmt: skip
            log(f"point source position walled to +-{self.ps_position_range:g} arcsec of the input position (reflecting)")

        # Kernels. Their Metropolis tests take the log densities as double-float pairs (ddsum): the totals are too
        # large for a float32 difference of them to be the same on every machine
        as_pairs = lambda f: partial(f, pair=True)  # noqa: E731
        tether_run = make_tether_runner(
            as_pairs(log_prior), as_pairs(log_lik_scene), sigma_fn, scene_idx, nuisance_idx, n_chunk, prior_scale,
            as_pairs(log_lik_nuisance), log_prior_nuisance, int(self.num_integration_steps), int(self.nuisance_integration_steps), **walls,
        )  # fmt: skip
        lower = make_lower_fn(log_prior, sigma_fn, scene_idx, int(self.tether_lower_steps), self.max_abs_log_scene)
        hold_target = make_target(log_lik, log_prior)
        hold_target_scene = make_target(as_pairs(log_lik), as_pairs(log_prior), lik_scene=as_pairs(log_lik_scene),
                                        scene_idx=scene_idx, nuisance_idx=nuisance_idx)  # fmt: skip
        hold_run = make_hold_runner(
            hold_target_scene, int(self.num_integration_steps), n_chunk, as_dev(scene_mask), as_pairs(log_lik_nuisance), log_prior_nuisance,
            int(self.nuisance_integration_steps), scene_idx, nuisance_idx, max_abs_scene=self.max_abs_log_scene, **walls,
        )  # fmt: skip
        score_fn = make_score_fn(hold_target, scene_idx)
        plain_loglik = jax.jit(jax.vmap(lambda x: log_lik(x, jnp.zeros((), DTYPE))))
        prior_grad = jax.grad(log_prior)
        tweedie_fn = jax.jit(jax.vmap(
            lambda y, t: jnp.exp(y[scene_dev_idx] + sigma_fn(t) ** 2 * prior_grad(y, t)[scene_dev_idx]).reshape(pix.I.shape),
        ))  # fmt: skip

        # Schedule and trace. The schedule is the longest the tether phase may last; the part the chains did not need is cut
        # out of the trace when the last of them has finished the ladder.
        tether_total = int(cycles.sum())
        ts = np.concatenate([np.repeat(level_t, cycles), np.zeros(int(self.hold_steps))])
        total = len(ts)
        chunk_bounds = [(s, s + n_chunk) for s in range(0, total, n_chunk)]
        n_chunks = len(chunk_bounds)
        level_starts = np.concatenate([[0], np.cumsum(cycles)[:-1]]).astype(int)
        draws_from = min(total, tether_total + self.hold_adapt_chunks * n_chunk) if self.hold_steps > 0 else total
        nan = lambda *shape: np.full(shape, np.nan)  # noqa: E731
        trace = {
            "name": self.name,
            "sampler": "tether",
            "settings": json.dumps(self.settings(), default=str),
            "num_chains": C,
            "warmup_steps": 0,
            "anneal_steps": tether_total,  # the tether phase's length
            "plateau_steps": cycles,  # the levels: length, first step and diffusion time (the median chain's once the run is done)
            "plateau_step": level_starts,
            "plateau_t": level_t,
            "tether_rho": rho,
            "tether_tie_width": width,
            "tether_mean_shift": shift,
            "hold_steps": self.hold_steps,
            "chunk_steps": n_chunk,
            "t_start": t_start,
            "prior_t_min": self.prior_t_min,
            **({"prior_offset_sigma": prior_offset_table[0], "prior_offset_value": prior_offset_table[1]} if prior_offset_table is not None else {}),
            "draws_from_step": draws_from,
            "score_fields": np.array(SCORE_FIELDS),
            "scene_idx": scene_idx,
            "scene_shape": np.array(pix.I.shape),
            **{f"block_idx_{b.name}": b.idx for b in blocks},
            "inv_mass0": inv_mass0.astype(np.float32),
            "inv_mass0_setup": inv_mass0.astype(np.float32),
            "jj_diag_setup": jj_now.astype(np.float32),
            "jj_diag": jj_now.astype(np.float32),
            "mass_refresh_step": [],
            "gauss_newton_curvature": gn_curv.astype(np.float32),
            "t": ts,
            **{k: nan(total, C) for k in TETHER_TRACE},
            "divergent": np.zeros((total, C), dtype=bool),
            "divergent_nuis": np.zeros((total, C), dtype=bool),
            "steps_done": 0,
            "chunk_step": np.array([e for _, e in chunk_bounds]),
            "chunk_t": ts[[e - 1 for _, e in chunk_bounds]],
            "step_size": nan(n_chunks, C),
            "step_size_nuis": nan(n_chunks, C),
            "scores": nan(n_chunks, C, len(SCORE_FIELDS)),
            "chunk_logdensity": nan(n_chunks, C),
            "chunk_loglik": nan(n_chunks, C),  # the plain (unsoftened) log likelihood of x at the end of the chunk
            **({
                "lin_idx": lin["idx"], "lin_image": lin["image"], "lin_source": lin["source"], "lin_is_log": lin["is_log"],
                "gibbs_accept": nan(n_chunks, C),
                "cond_mean": np.full((n_chunks, C, len(lin["idx"])), np.nan, dtype=np.float32),
                "cond_cov": np.full((n_chunks, C, len(lin["idx"]), len(lin["idx"])), np.nan, dtype=np.float32),
            } if lin is not None else {}),
            "saved_step": [],
            "saved_t": [],
            "saved_level": [],
            "block_names": np.array([b.name for b in blocks]),
            "block_t_release": np.array([b.t_release for b in blocks]),
            "block_release_step": np.full(len(blocks), -1),
            "block_release_t": np.full(len(blocks), np.nan),
            "chunk_level": np.full((n_chunks, C), -1, dtype=np.int16),  # the level of every chain in every tether chunk (-1: the hold)
            "pace_step": [], "pace_chain": [], "pace_from": [], "pace_to": [], "pace_reason": [],  # every change of level; to = n_levels: finished
        }  # fmt: skip
        self.trace = trace
        for bi, b in enumerate(blocks):
            if b.t_release >= t_start:
                b.released_chunk = -1
                trace["block_release_step"][bi], trace["block_release_t"][bi] = 0, t_start

        # State: x at the clean initial scene, z that scene noised to the first level, per chain
        positions = jnp.tile(x0, (C, 1))
        rng, key_start = jax.random.split(rng)
        z = positions[:, scene_dev_idx] + float(rho[0]) * jax.random.normal(key_start, (C, n_scene), DTYPE)
        log(f"x starts at the initial scene, z at that scene + N(0, {rho[0]:.3g}^2) in ln I per chain")
        ll0 = np.asarray(plain_loglik(positions))
        log(f"log likelihood of the initial state: {ll0[0]:.6g}")
        if not np.all(np.isfinite(ll0)):
            raise RuntimeError(f"{self.name}: non-finite log likelihood at the starting point")
        step_x = np.full(C, float(self.initial_step_size))
        step_n = np.full(C, float(self.initial_step_size))
        step_hold = np.full(C, float(self.hold_initial_step_size))
        rewarm_until = self.tether_rewarm_chunks
        rewarm_nuis_until = self.tether_rewarm_chunks
        warm_nuis_until = np.zeros(C, dtype=int)  # per chain: fast adaptation of the non-scene step until this chunk
        inv_mass0_dev = as_dev(inv_mass0)
        inv_mass_hold, hold_active = None, None
        settle, scene_hat, z_saved = [], [], []
        files.chains.unlink(missing_ok=True)
        tpath, zpath = files.trace, files.path("tether_z.npz")

        pacer = LevelPacer(n_levels, C, cycles // n_chunk, int(self.tether_pace_blocks), float(self.tether_pace_sigma))
        # x's inverse mass in the joint move, per level: set from the chains' scenes when the first chain arrives
        level_mass = {0: tether_scene_inverse_mass(curv_now, float(rho[0]), float(width[0]))}
        level_steps = {}  # level -> (scene, non-scene) step sizes: the median over the chains last there
        # the softening: every chain's extra likelihood variance is rho^2 diag(JJ^T) at its own level and its own scene
        # (diag(JJ^T) goes as the flux squared, so it is taken at the chain's scene when it arrives at a level)
        chain_jj = np.tile(np.asarray(jj_now, dtype=np.float64), (C, 1))
        chain_extra = lambda: as_dev((rho[lev] ** 2)[:, None] * chain_jj)  # noqa: E731

        def own_jj(chains):
            """diag(J J^T) of each of `chains` at its own scene."""
            xs = np.asarray(positions[:, scene_dev_idx], dtype=np.float64)[chains]
            return np.stack([jac.jj_diag(np.exp(2.0 * x).reshape(pix.I.shape), scale0) for x in xs])

        def save(step, in_tether):
            # the levels are the chains' own at this moment (a chain the pacer has just sent down is saved with the z of its
            # new level); saved_t is the median chain's diffusion time
            t_each = level_t[pacer.level] if in_tether else np.zeros(C)
            save_chain_states(model, positions, group1, files.chains)
            trace["saved_step"].append(step)
            trace["saved_t"].append(float(np.median(t_each)))
            trace["saved_level"].append(pacer.level.copy() if in_tether else np.full(C, n_levels))
            write_trace(tpath, trace)
            # the Tweedie estimate of the clean scene: of z at its level in the tether phase, of x in the hold
            y = positions.at[:, scene_dev_idx].set(z) if in_tether else positions
            scene_hat.append(np.asarray(tweedie_fn(y, as_dev(t_each)), dtype=np.float32))
            np.savez(files.tweedie, scene_hat=np.stack(scene_hat), saved_step=np.array(trace["saved_step"]), saved_t=np.array(trace["saved_t"]))
            if in_tether:
                z_saved.append(np.asarray(z, dtype=np.float32).reshape((C,) + tuple(pix.I.shape)))
                np.savez(zpath, z=np.stack(z_saved), saved_step=np.array(trace["saved_step"][: len(z_saved)]),
                         saved_rho=np.array([float(sigma_fn(tt)) for tt in trace["saved_t"][: len(z_saved)]]),
                         saved_level=np.array(trace["saved_level"][: len(z_saved)]), rho=rho)  # fmt: skip

        def refresh_jacobian(s0, what):
            """The scene curvature and diag(JJ^T) at the per-pixel median over chains of the squared scene
            (the median, so that one chain's spike does not set the masses of all)."""
            nonlocal curv_now, jj_now
            I_sq = np.median(np.exp(2.0 * np.asarray(positions[:, scene_dev_idx], dtype=np.float64)), axis=0).reshape(pix.I.shape)
            curv_new, jj_new = jacobian_terms(I_sq)
            if not (np.all(np.isfinite(curv_new)) and np.all(np.isfinite(jj_new))):
                log(f"WARNING: non-finite Jacobian terms at step {s0}; the previous ones are kept")
                return
            log(
                f"Jacobian refreshed at step {s0} ({what}): scene curvature max {np.max(curv_now):.3g} -> {np.max(curv_new):.3g}, "
                f"diag(JJ^T) median {np.median(jj_now):.3g} -> {np.median(jj_new):.3g}, max {np.max(jj_now):.3g} -> {np.max(jj_new):.3g}"
            )
            curv_now, jj_now = curv_new, jj_new
            trace["jj_diag"] = jj_new.astype(np.float32)
            trace["mass_refresh_step"].append(s0)

        log(
            f"self-paced levels: a block is {n_chunk} cycles; a chain goes down when its log likelihood has not risen over "
            f"{pacer.window} blocks (a level's band needs {pacer.quorum} chains); one more than {pacer.n_sigma:g} sigma below the band is let "
            f"through, named, and judged at the end of the run; at most {cycles_txt} cycles per level and {tether_total} in all"
        )
        save(0, True)
        log(f"schedule: at most {tether_total} tether cycles + {self.hold_steps} hold = {total} steps in {n_chunks} chunks")
        fmt = lambda a: np.array2string(np.asarray(a), precision=3)  # noqa: E731
        adapt = lambda step, acc, warming: adapt_step_size(  # noqa: E731
            step, acc, self.target_acceptance, self.acceptance_tol,
            self.step_down_warmup if warming else self.step_down, self.step_up_warmup if warming else self.step_up,
        )  # fmt: skip

        # Chunk loop
        # ----------------------------------------------------------------
        ci = -1
        while ci + 1 < len(chunk_bounds):  # the list is cut short when the chains finish the ladder early
            ci += 1
            s0, s1 = chunk_bounds[ci]
            in_tether = s0 < tether_total
            if in_tether:  # "t" of the trace follows the median chain
                lev = pacer.level.copy()
                ts[s0:s1] = trace["chunk_t"][ci] = float(np.median(level_t[lev]))
                nuis_on = bool(np.any((float(level_t[lev].min()) <= t_release) & (scene_mask == 0)))
            if s0 == tether_total:
                # The hold starts from z, taken to the prior's smallest noise level by its reverse diffusion: z is a
                # scene of the prior at the hold's own noise level by construction, whereas x carries a per-pixel
                # scatter of the last level's tie width that the hold would first have to remove.
                ll_x = np.asarray(plain_loglik(positions))
                if level_t[-1] > 0:
                    rng, key = jax.random.split(rng)
                    with Timer("lower z", timings, quiet=True):
                        z = lower(jax.random.split(key, C), positions, z, as_dev(np.full(C, level_t[-1])), as_dev(np.zeros(C)))
                positions = positions.at[:, scene_dev_idx].set(z)
                jax.block_until_ready(positions)
                log(f"the hold starts from z taken from rho {rho[-1]:.3g} to sigma_min by the prior's reverse diffusion: "
                    f"plain log L of x {fmt(ll_x)} -> of z {fmt(np.asarray(plain_loglik(positions)))}")  # fmt: skip
                # every block not yet released is released, and the scene mass is the posterior's at the chains' scenes
                with Timer("mass / Jacobian refresh", timings, quiet=True):
                    refresh_jacobian(s0, "hold start")
                inv_mass0 = inv_mass0.copy()
                inv_mass0[scene_idx] = 1.0 / (np.maximum(curv_now, 0.0) + precision[scene_idx])
                trace["inv_mass0"] = inv_mass0.astype(np.float32)
                inv_mass_hold = as_dev(inv_mass0 + self.mass_sigma_fraction * float(sigma_fn(0.0)) ** 2 * scene_mask)
                for bi, b in enumerate(blocks):
                    if b.released_chunk is None and np.isfinite(b.t_release):
                        b.released_chunk = ci
                        trace["block_release_step"][bi], trace["block_release_t"][bi] = s0, 0.0
                        rewarm_nuis_until = ci + self.rewarm_chunks
                        log(f"released {b.name} at the hold start")
                hold_active = as_dev(0.0 <= t_release)
                nuis_on = bool(np.any((0.0 <= t_release) & (scene_mask == 0)))
                step_n = step_n * self.hold_step_factor
                rewarm_until = ci + self.tether_rewarm_chunks
                log(f"hold starts at step {s0}: scene inv_mass0 median {np.median(inv_mass0[scene_idx]):.3g}, min {np.min(inv_mass0[scene_idx]):.3g}; "
                    f"scene step size {fmt(step_hold)}, non-scene {fmt(step_n)}")  # fmt: skip

            rng, key = jax.random.split(rng)
            keys = jax.random.split(key, C)
            with Timer("sampling", timings, quiet=True) as tm:
                if in_tether:
                    positions, z, ctrace = tether_run(
                        keys, positions, z, as_dev(step_x), as_dev(step_n), as_dev(np.stack([level_mass[k] for k in lev])),
                        as_dev(inv_mass_z[lev]), inv_mass0_dev, as_dev(level_t[lev]), chain_extra(), as_dev(t_release), as_dev(shift[lev]),
                    )  # fmt: skip
                else:
                    positions, ctrace = hold_run(keys, positions, as_dev(step_hold), as_dev(step_n), inv_mass_hold, hold_active)
                jax.block_until_ready(positions)
            for name, v in ctrace.items():
                if name in trace:
                    trace[name][s0:s1] = np.asarray(v).T
            trace["steps_done"] = s1

            # linear refresh of the sky levels and fluxes that are free for every chain
            gibbs_acc = None
            if gibbs_fn is not None:
                t_high = float(level_t[lev].max()) if in_tether else 0.0
                active = (t_high <= t_release[lin["idx"]]).astype(np.float64)
                if active.any():
                    rng, key = jax.random.split(rng)
                    with Timer("linear gibbs", timings, quiet=True):
                        extra = chain_extra() if in_tether else jnp.zeros((C, len(jj_now)), DTYPE)
                        positions, g_acc, c_mean, c_cov = gibbs_fn(jax.random.split(key, C), positions, extra, as_dev(active))
                        jax.block_until_ready(positions)
                    gibbs_acc = np.asarray(g_acc)
                    trace["gibbs_accept"][ci], trace["cond_mean"][ci], trace["cond_cov"][ci] = gibbs_acc, np.asarray(c_mean), np.asarray(c_cov)

            # diagnostics at the end of the chunk
            ll_end = np.asarray(plain_loglik(positions))
            trace["chunk_loglik"][ci] = ll_end
            if in_tether:
                trace["chunk_logdensity"][ci] = np.asarray(ctrace["logdensity"])[:, -1]
                trace["step_size"][ci] = step_x
            else:
                with Timer("scores", timings, quiet=True):
                    scores, logp_end = score_fn(positions, inv_mass_hold)
                trace["scores"][ci], trace["chunk_logdensity"][ci] = np.asarray(scores), np.asarray(logp_end)
                trace["step_size"][ci] = step_hold
            trace["step_size_nuis"][ci] = step_n if nuis_on else np.nan

            # step size adaptation for the next chunk (until the draws start)
            acc_x = np.asarray(ctrace["accept_prob"]).mean(axis=1)
            acc_n = np.nanmean(np.asarray(ctrace["accept_prob_nuis"]), axis=1) if nuis_on else None
            used = np.array(step_hold, dtype=float), np.array(step_n, dtype=float)
            if s1 < draws_from:
                warming = ci < rewarm_until
                if in_tether:
                    step_x = adapt(step_x, acc_x, warming)
                else:
                    step_hold = adapt(step_hold, acc_x, warming)
                if nuis_on and in_tether:
                    acc_n = np.where(np.isfinite(acc_n), acc_n, self.target_acceptance)  # no free non-scene coordinate at that chain's level
                    step_n = np.where((ci < warm_nuis_until) | (ci < rewarm_nuis_until), adapt(step_n, acc_n, True), adapt(step_n, acc_n, False))
                elif nuis_on:
                    step_n = adapt(step_n, acc_n, ci < rewarm_nuis_until)
            if tether_total < s1 <= draws_from:
                settle.append((used[0], acc_x, used[1], acc_n))
            if s1 == draws_from and s1 > tether_total:
                recent = settle[-self.hold_settle_chunks :] if self.hold_settle_chunks else []
                if recent:
                    step_hold = settled_step_size([r[0] for r in recent], [r[1] for r in recent], step_hold, self.target_acceptance, self.acceptance_tol)
                    if nuis_on and all(r[3] is not None for r in recent):
                        step_n = settled_step_size([r[2] for r in recent], [r[3] for r in recent], step_n, self.target_acceptance, self.acceptance_tol)
                log(f"step sizes frozen at step {s1}: {fmt(step_hold)}, non-scene {fmt(step_n)}; the states saved from here on are the posterior draws")

            # self-pacing: every chain's block goes to the pacer, and the chains it sends down are moved
            pace_note = ""
            if in_tether:
                trace["chunk_level"][ci] = lev
                for k in np.unique(lev):  # the step sizes a chain arriving at this level later starts from
                    level_steps[int(k)] = tuple(float(np.median(a[lev == k])) for a in (step_x, step_n))
                events = pacer.update(ll_end)
                end_now = s1 == tether_total or (bool(pacer.done.all()) and s1 % self.save_every == 0)
                if end_now and not pacer.done.all():  # out of time: the stragglers go straight to the last level
                    late = np.flatnonzero(~pacer.done)
                    log(f"  WARNING: the tether phase is at its longest ({tether_total} cycles) with chain(s) {late.tolist()} not finished "
                        f"(levels {(pacer.level[late] + 1).tolist()} of {n_levels}); they are taken to the last level as they are")  # fmt: skip
                    events = [e for e in events if e[0] not in late] + [(int(c), int(lev[c]), n_levels - 1, "down: OUT OF TIME") for c in late if lev[c] < n_levels - 1]
                    pacer.level[late], pacer.flagged[late], pacer.done[late] = n_levels - 1, True, True
                for c, a, b, why in events:
                    trace["pace_step"].append(s1); trace["pace_chain"].append(int(c)); trace["pace_from"].append(int(a))
                    trace["pace_to"].append(int(b)); trace["pace_reason"].append(why)
                    log(f"  chain {c}: level {a + 1} (rho {rho[a]:.3g}) -> " + (f"level {b + 1} (rho {rho[b]:.3g})" if b < n_levels else "finished") + f"; {why}")
                moved = [(c, a, b) for c, a, b, _ in events if b < n_levels and b != a]
                if moved:
                    new_levels = sorted({b for _, _, b in moved} - set(level_mass))
                    for k in new_levels:  # the first chain to reach a level sets its mass matrix (and frees what is released there)
                        with Timer("mass / Jacobian refresh", timings, quiet=True):
                            refresh_jacobian(s1, f"first chain at level {k + 1}, rho {rho[k]:.3g}")
                        level_mass[k] = tether_scene_inverse_mass(curv_now, float(rho[k]), float(width[k]))
                        for bi, b_ in enumerate(blocks):
                            if b_.released_chunk is None and level_t[k] <= b_.t_release:
                                b_.released_chunk = ci + 1
                                trace["block_release_step"][bi], trace["block_release_t"][bi] = s1, level_t[k]
                                log(f"released {b_.name} at step {s1} for the chains at level {k + 1} or below (t={level_t[k]:.3f}, rho {rho[k]:.3g})")
                    # z down by the prior's reverse diffusion (the chains that stay get a dummy pair of levels and are not touched)
                    t_from, t_to, going_down = np.full(C, level_t[0]), np.full(C, level_t[min(1, n_levels - 1)]), np.zeros(C, bool)
                    for c, a, b in moved:
                        t_from[c], t_to[c], going_down[c] = level_t[a], level_t[b], True
                        if b in level_steps and b not in new_levels:
                            step_x[c], step_n[c] = level_steps[b]
                        elif any(level_t[b] <= b_.t_release < level_t[a] for b_ in blocks):  # a block is freed for this chain
                            step_n[c] *= self.release_step_factor
                            warm_nuis_until[c] = ci + 1 + self.rewarm_chunks
                    rng, key_d, _ = jax.random.split(rng, 3)
                    with Timer("lower z", timings, quiet=True):
                        z_low = lower(jax.random.split(key_d, C), positions, z, as_dev(t_from), as_dev(t_to))
                        z = jnp.where(jnp.asarray(going_down)[:, None], z_low, z)
                        jax.block_until_ready(z)
                    which = np.flatnonzero(going_down)  # their softening follows their own scene to the new level
                    with Timer("mass / Jacobian refresh", timings, quiet=True):
                        new_jj = own_jj(which)
                        ok = np.all(np.isfinite(new_jj), axis=1)
                        chain_jj[which[ok]] = new_jj[ok]
                counts = np.bincount(pacer.level[~pacer.done], minlength=n_levels)
                pace_note = (f" | chains per level {counts.tolist()} + {int(pacer.done.sum())} finished; band median "
                             f"{fmt(pacer.band[:, 0])} sigma {fmt(pacer.band[:, 1])}; block noise {fmt(pacer.noise)}")  # fmt: skip
                if end_now:
                    cut = tether_total - s1  # the cycles of the schedule that were not needed: taken out of the trace
                    if cut > 0:
                        n_cut = cut // n_chunk
                        for name in ("t", "divergent", "divergent_nuis") + TETHER_TRACE:
                            trace[name] = np.delete(trace[name], np.s_[s1:tether_total], axis=0)
                        for name in ("chunk_t", "step_size", "step_size_nuis", "scores", "chunk_logdensity", "chunk_loglik",
                                     "gibbs_accept", "cond_mean", "cond_cov", "chunk_level"):  # fmt: skip
                            if name in trace:
                                trace[name] = np.delete(trace[name], np.s_[ci + 1 : ci + 1 + n_cut], axis=0)
                        ts = trace["t"]
                        chunk_bounds[ci + 1 :] = [(a - cut, b - cut) for a, b in chunk_bounds[ci + 1 + n_cut :]]
                        trace["chunk_step"] = np.array([e for _, e in chunk_bounds])
                        tether_total, total, draws_from, n_chunks = s1, total - cut, draws_from - cut, len(chunk_bounds)
                        trace["anneal_steps"], trace["draws_from_step"] = tether_total, draws_from
                    median_level = np.median(trace["chunk_level"][: ci + 1], axis=1)
                    starts = np.array([int(np.argmax(median_level >= k)) * n_chunk if np.any(median_level >= k) else tether_total for k in range(n_levels)])
                    trace["plateau_step"], trace["plateau_steps"] = starts, np.diff(np.append(starts, tether_total))  # the median chain's levels
                    log(f"every chain has finished the ladder at step {s1}: the tether phase took {s1} of the schedule's {s1 + cut} cycles; "
                        f"let through {np.flatnonzero(pacer.flagged).tolist()}")  # fmt: skip

            if s1 % self.save_every == 0 or s1 == total:
                with Timer("save state", timings, quiet=True):
                    save(s1, in_tether)

            if in_tether:
                rms = np.sqrt(-2.0 * np.asarray(ctrace["logtie"])[:, -1] / n_scene)  # rms of (x - what it is tied to) / the tie's width
                log(
                    f"step {s1}/{total} levels {(lev + 1).tolist()} [tether] {tm.elapsed:.1f} s | plain log L {fmt(ll_end)} | "
                    f"acc {fmt(acc_x)} eps {fmt(step_x)} | rms tie residual / width {fmt(rms)}"
                    + (f" | nuis acc {fmt(acc_n)} eps {fmt(step_n)}" if nuis_on else "")
                    + (f" | gibbs acc {fmt(gibbs_acc)}" if gibbs_acc is not None else "")
                    + pace_note
                )
            else:
                log(
                    f"step {s1}/{total} t=0 [hold] {tm.elapsed:.1f} s | acc {fmt(acc_x)} | eps {fmt(step_hold)} | "
                    f"logp {fmt(np.asarray(ctrace['logdensity'])[:, -1])} | log L {fmt(ll_end)}"
                    + (f" | nuis acc {fmt(acc_n)} eps {fmt(step_n)}" if nuis_on else "")
                    + (f" | gibbs acc {fmt(gibbs_acc)}" if gibbs_acc is not None else "")
                )
            if not np.all(np.isfinite(np.asarray(ctrace["logdensity"]))):
                log("  WARNING: non-finite log density in this chunk")
            for c in np.where(acc_x < self.stuck_acceptance)[0]:
                log(f"  WARNING: chain {c} looks stuck (acceptance {acc_x[c]:.3f})")

        # A chain that ends the run far below the others is marked; nothing is removed
        ll_draw = trace["loglik"][draws_from:total] if total > draws_from else trace["chunk_loglik"][-1:]
        stat = np.asarray(ll_draw, dtype=np.float64).mean(axis=0)
        med, sig = float(np.median(stat)), _robust_sigma(stat)
        low = (stat - med) / max(sig, 1e-300) if sig > 0 else np.zeros(C)
        clipped = low < -float(self.tether_pace_sigma)
        trace["chain_low_sigma"], trace["chain_clipped"], trace["pace_let_through"] = low, clipped, pacer.flagged.copy()
        write_trace(tpath, trace)
        through = np.flatnonzero(pacer.flagged)
        log(f"end of the run: log L over the draws, median {med:.1f}, robust sigma {sig:.2f} over the chains; per chain {fmt(low)} sigma. "
            + (f"CLIPPED (more than {float(self.tether_pace_sigma):g} sigma low): chain(s) {np.flatnonzero(clipped).tolist()}" if clipped.any() else "No chain is clipped")
            + (f"; let through low in the tether: {through.tolist()}, of which healed {[int(c) for c in through if not clipped[c]]}" if len(through) else ""))  # fmt: skip

        save_json(files.timings, timings)
        try:
            stats = jax.devices()[0].memory_stats()
            if stats and "peak_bytes_in_use" in stats:
                timings["peak_device_memory_GB"] = stats["peak_bytes_in_use"] / 1e9
                save_json(files.timings, timings)
                log(f"peak device memory {stats['peak_bytes_in_use'] / 1e9:.2f} GB ({C} chains)")
        except Exception:  # noqa: BLE001
            pass
        log(f"finished {self.name}; total {sum(v for v in timings.values() if isinstance(v, (int, float))) / 60:.1f} min")
        return trace

    # Products, plots and diagnostics
    #####################################################################
    def load_trace(self):
        """The trace of the run on disk (products.py)."""
        return self.files.load_trace()

    def likelihood_fluxes(self, correct=False):
        """The likelihood-only fluxes of the run (products.likelihood_flux_moments):
        {"mean", "std", "shift"} (P, N), free to be negative, next to the
        posterior of the positive model flux in the chain file. "shift" is
        the estimated correction for the states having been sampled with
        flux > 0, applied only with `correct`."""
        return likelihood_flux_moments(self.load_trace(), correct=correct)

    def plot_all(self, raise_errors=False):
        """Every figure (plots.py) from the products on disk."""
        from . import plots

        return plots.plot_all(self, raise_errors=raise_errors)

    def plot_progress(self):
        from . import plots

        return plots.plot_progress(self)

    def plot_scenes(self, max_panels=16):
        from . import plots

        return plots.plot_scenes(self, max_panels=max_panels)

    def plot_tweedie(self, max_panels=16):
        from . import plots

        return plots.plot_tweedie(self, max_panels=max_panels)

    def plot_lightcurve(self):
        from . import plots

        return plots.plot_lightcurve(self)

    def plot_flux_traces(self):
        from . import plots

        return plots.plot_flux_traces(self)

    def plot_parameter_traces(self):
        from . import plots

        return plots.plot_parameter_traces(self)

    def plot_fit_state(self, chain=0, index=-1):
        from . import plots

        return plots.plot_fit_state(self, chain=chain, index=index)

    def describe_init(self):
        """Where the initial scene sits relative to the prior (diagnostics.py);
        returns the report lines (also logged)."""
        from . import diagnostics

        return diagnostics.describe_init(self)

    def diagnose_stall(self, n_last=4):
        """Post-mortem of a run whose chain stalled (diagnostics.py); returns
        the report lines (also logged)."""
        from . import diagnostics

        return diagnostics.diagnose_stall(self, n_last=n_last)

    def run(self, plots=True):
        """sample() then plot_all(); plotting errors are logged, not raised."""
        trace = self.sample()
        if plots:
            try:
                self.plot_all()
            except Exception:  # noqa: BLE001
                log(f"plotting failed:\n{traceback.format_exc()}")
        return trace

    def __repr__(self):
        return f"Novamac({self.name!r}: {self.n_images} images, {self.n_sources} source(s), out_dir={str(self.files.out_dir)!r})"


__all__ = ["Novamac"]
