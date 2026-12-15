"""
The setup pieces Novamac.sample assembles around the kernels: the diffusion
time a run starts from, the parameter blocks, the prior energy offset, the
residual variance of the denoised scene, the data and linear-coordinate
tables for the linear refresh, the mass matrix and the chain-file writers.
The kernels are in tether.py (the tether phase) and hmc.py (the hold); the
loop is Novamac.sample (inference.py).
"""

import inspect
import os

import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np

from ._backend import DTYPE
from .hmc import block_indices, flat_index, make_gauss_newton_fn, sampler_sde
from .psf import psf_params
from .utils import log


# Noise schedule
#####################################################################
def start_time(sde, sigma_start):
    """t at which sigma(t) = sigma_start on the prior's VE schedule (1 if sigma_start is None)."""
    if sigma_start is None:
        return 1.0
    t = float(np.log(sigma_start / sde.sigma_min) / np.log(sde.sigma_max / sde.sigma_min))
    if not 0.0 < t <= 1.0:
        raise ValueError(f"sigma_start={sigma_start} is outside the prior's sigma range [{sde.sigma_min}, {sde.sigma_max}]")
    return t


# Parameter blocks
#####################################################################
class Block:
    """A named set of non-scene coordinates that is released together: frozen
    while the diffusion time of the chain's level is above `t_release`, free
    from then on (np.inf, or None given: free from the start; -np.inf after
    freeze(): never moves). `groups` partitions `idx` into sets of coordinates
    that share no data pixels, one Gauss-Newton probe each
    (hmc.make_gauss_newton_fn). `released_chunk` is for the loop to record
    the chunk at which the block was released."""

    def __init__(self, name, groups, t_release):
        self.name = name
        self.groups = [np.asarray(g, dtype=int) for g in groups]
        self.idx = np.concatenate(self.groups)
        self.t_release = np.inf if t_release is None else float(t_release)
        self.released_chunk = None

    def freeze(self):
        self.t_release = -np.inf


BLOCK_NAMES = ("scene_scale", "sky", "alignment", "ps_flux", "ps_center", "psf")


def parameter_blocks(model, release_t):
    """The non-scene blocks with their decoupled groups: per-image parameters
    decouple across images (the likelihood is a sum over images), so one
    group per parameter type / component. `release_t` maps block names to
    their t_release (a block it does not name is free from the start). Blocks
    without coordinates are left out."""
    pix = model.models.pixelated_batch_model.model
    sky = model.models.sky_batch_model.model
    if model.meta.psf_kind == "basis":  # one group per mode: the coefficients of a mode, one per image
        coef = psf_params(model)["coef"]
        psf_groups = [np.array([i for i, (p, ix) in enumerate(flat_index(model)) if p is coef and ix[-1] == k], dtype=int)
                      for k in range(np.shape(model.meta.psf_coef0)[1])]  # fmt: skip
    else:
        psf_groups = [block_indices(model, [p]) for p in psf_params(model).values()]
    crtan = [t.crtan for t in model.target.images]
    ps = [model.models[f"ps_batch_model_{p}"].model for p in range(model.meta.shapes["P"])]
    groups = {
        "scene_scale": [block_indices(model, [pix.scale])],
        "sky": [block_indices(model, [sky.I0])],
        "alignment": [block_indices(model, crtan, element=(k,)) for k in range(2)],
        "ps_flux": [block_indices(model, [m.flux.allflux]) for m in ps],
        "ps_center": [[i] for m in ps for i in block_indices(model, [m.center])],
        "psf": psf_groups,
    }
    unknown = set(release_t) - set(groups)
    if unknown:
        raise ValueError(f"release_t names unknown blocks {sorted(unknown)}; known: {BLOCK_NAMES}")
    blocks = [Block(name, g, release_t.get(name)) for name, g in groups.items()]
    return [b for b in blocks if len(b.idx)]


# Prior energy offset
#####################################################################
def calibrate_prior_offset(model, scene_log, rng_key, n_sigmas=64):
    """
    Install model.meta.prior_energy_offset: the mean per-pixel energy of the
    initial scene noised to sigma, E(scene_log + sigma z, sigma) / N, on a
    log-spaced grid of `n_sigmas` sigma over the prior's range, interpolated
    in log sigma, divided by the prior's offset multiplicity. Must run before
    log_prior is first traced. Returns (sigmas, values), the values being
    what is passed as the prior's pixel_offset.

    The multiplicity: how many times the prior takes `pixel_offset` off per
    pixel, measured as (E(x, sigma, 0) - E(x, sigma, 1)) / N. 1 for the
    ncsnpp_energy prior (one map, one subtraction per pixel); the
    ncsnpp_encoder prior subtracts it on every level of its pyramid, area
    weighted, so the offset comes off once per level and the total is
    levels x N x pixel_offset. Passing the per-pixel energy there would
    leave a total of (levels - 1) x N x E/N ~ 5e7 in float32 (spacing ~4
    nats), which quantises the Metropolis test to noise and collapses the
    step sizes. model.meta.prior_offset_multiplicity records it.
    """
    prior = model.meta.host_prior
    sde = sampler_sde(model)
    sigmas = np.exp(np.linspace(np.log(sde.sigma_min), np.log(sde.sigma_max), n_sigmas))
    # in the prior's coordinate: the prior is shown the scene prior_scene_factor times brighter
    scene = jnp.asarray(scene_log, DTYPE) + float(np.log(getattr(model.meta, "prior_scene_factor", 1.0)))
    n_pix = scene.size
    z = jax.random.normal(rng_key, scene.shape, DTYPE)
    values = np.array([float(prior.energy(scene + float(sg) * z, float(sg))) / n_pix for sg in sigmas])
    s0 = float(sigmas[0])
    mult = (float(prior.energy(scene + s0 * z, s0, 0.0)) - float(prior.energy(scene + s0 * z, s0, 1.0))) / n_pix
    if not np.isfinite(mult) or abs(mult - round(mult)) > 1e-3 or round(mult) < 1:
        raise RuntimeError(f"the prior's pixel_offset multiplicity measured as {mult:.6g}, not a positive integer")
    mult = float(round(mult))
    model.meta.prior_offset_multiplicity = mult
    values = values / mult
    log_sig = jnp.asarray(np.log(sigmas), DTYPE)
    if np.all(values > 0) or np.all(values < 0):
        # the "dae" level is ~ (s^2 + sigma^2) / sigma^2, a power law at small
        # sigma: linear interpolation in log-log is nearly exact, whereas linear
        # in the value overshoots between nodes by a few percent of ~600 per
        # pixel, a sawtooth of ~1e4 in the total log prior with one tooth per
        # node. The sign is whatever the prior's energy convention gives; the
        # magnitude is what follows the power law.
        sign = float(np.sign(values[0]))
        log_vals = jnp.asarray(np.log(np.abs(values)), DTYPE)
        model.meta.prior_energy_offset = lambda sigma: sign * jnp.exp(jnp.interp(jnp.log(sigma), log_sig, log_vals))
    else:
        vals = jnp.asarray(values, DTYPE)
        model.meta.prior_energy_offset = lambda sigma: jnp.interp(jnp.log(sigma), log_sig, vals)
    return sigmas, values


# Residual variance of the denoised scene
#####################################################################
def calibrate_tweedie_variance(model, sigmas, rng_key, n_samples=16, n_steps=128):
    """
    Measure v(sigma), the per-pixel residual variance of the denoised scene,
    on the prior's own samples: draw `n_samples` scenes x_0 from the prior
    (probability flow, `n_steps` Heun steps), noise each to x_t = x_0 +
    sigma z, denoise with Tweedie's formula, D = x_t + sigma^2 score(x_t,
    sigma), and average (D - x_0)^2 over pixels and samples. That is the
    variance of a single clean scene pixel (in log I) about its denoised
    value at noise level sigma.

    The tether uses it to centre its tie. The tie is N(x; D(z), r^2), the
    Gaussian closure of the clean scene given the noisy one, and its width r
    is larger than the scatter there really is (r^2 > v). x is ln I and the
    data see I = exp(x): a scene drawn from the tie has mean flux
    exp(D + r^2 / 2) per pixel where a real scene given z has
    exp(D + v / 2), so x would be brighter than a scene of z should be and
    the likelihood, which fixes the flux of x, would push D(z) faint by the
    difference. Centring the tie on D(z) - (r^2 - v) / 2, with v
    interpolated to the level's noise scale, makes the two mean fluxes
    agree.

    v is made non-decreasing in sigma (running maximum). Returns
    {"sigma", "pixel"}: the sigmas given and v at each.
    """
    prior = model.meta.host_prior
    k_sample, k_noise = jax.random.split(rng_key)
    x_clean = jnp.asarray(prior.sample(k_sample, n=n_samples, n_steps=n_steps), DTYPE)  # (n, 1, H, W), the prior's coordinate
    noise = jax.random.normal(k_noise, x_clean.shape, DTYPE)
    pixel = []
    for sg in np.asarray(sigmas, dtype=np.float64):
        x_t = x_clean + float(sg) * noise
        den = x_t + float(sg) ** 2 * jnp.asarray(prior.score(x_t, float(sg)), DTYPE).reshape(x_t.shape)
        pixel.append(float(jnp.mean((den - x_clean) ** 2)))
    return {"sigma": np.asarray(sigmas, dtype=np.float64), "pixel": np.maximum.accumulate(np.asarray(pixel, dtype=np.float64))}


# Data layout
#####################################################################
def flat_data_weight(model):
    """Data and inverse variance (0 on masked / bad pixels) flattened in exactly
    the order log_likelihood / model_image_flat use."""
    target = model.target[model.window]
    data = np.asarray(target.flatten("data"), dtype=np.float64)
    variance = np.asarray(target.flatten("variance"), dtype=np.float64)
    mask = np.asarray(target.flatten("mask"), dtype=bool)
    weight = np.where(mask | ~np.isfinite(variance) | (variance <= 0), 0.0, 1.0 / np.where(variance > 0, variance, 1.0))
    data = np.where(weight > 0, data, 0.0)  # a nan under the mask must not reach a matrix product (0 * nan = nan)
    return data, weight


def linear_coordinates(model, frozen):
    """
    Table of the coordinates that enter the model image linearly in their
    physical value (see hmc.make_linear_gibbs_fn): every image's sky level
    (group 0, identity transform, the Gaussian prior of build_prior if it has
    one: prior_mean / prior_prec) and every non-template image's
    point source flux for each source p (group p + 1, log transform, the
    flat-in-flux prior of build_prior: slope 1 in ln flux). `frozen` marks
    coordinates that never move (template fluxes); they are left out.
    """
    entries = flat_index(model)
    sky = model.models.sky_batch_model.model
    P = model.meta.shapes["P"]
    N = len(model.target.images)
    H, W = np.asarray(model.target.images[0].data).shape[-2:]
    params = {id(sky.I0): (0, False, None)}
    sky_width = model.meta.prior_widths.get("sky")
    sky0 = np.asarray(model.meta.sky_I0, dtype=float)
    for p in range(P):
        ps = model.models[f"ps_batch_model_{p}"].model
        params[id(ps.flux.allflux)] = (p + 1, True, p)
    idx, group, image, is_log, source, prior_mean, prior_prec = [], [], [], [], [], [], []
    for i, (param, ix) in enumerate(entries):
        if id(param) not in params or frozen[i]:
            continue
        g, lg, src = params[id(param)]
        n = int(ix[0]) if len(ix) else 0
        has_prior = src is None and sky_width is not None
        prior_mean.append(float(sky0[n]) if has_prior else 0.0)
        prior_prec.append(1.0 / float(sky_width[n]) ** 2 if has_prior else 0.0)
        idx.append(i)
        group.append(g)
        image.append(n)
        is_log.append(lg)
        source.append(-1 if src is None else src)
    return {
        "idx": np.array(idx, dtype=int), "group": np.array(group, dtype=int), "image": np.array(image, dtype=int),
        "is_log": np.array(is_log, dtype=bool), "prior_mean": np.array(prior_mean), "prior_prec": np.array(prior_prec),
        "prior_slope": np.array(is_log, dtype=float),  # log prior = slope x the unconstrained coordinate: + ln flux
        "source": np.array(source, dtype=int), "pix_image": np.repeat(np.arange(N), int(H) * int(W)), "n_images": N,
    }  # fmt: skip


# Mass matrix
#####################################################################
def prior_precision(model, weight, mask):
    """
    Per-coordinate precision of the Gaussian priors in unconstrained space
    (0 where there is no prior), and a mask of the point source flux
    coordinates, whose prior is improper (flat in the flux): they need the
    likelihood, and those without it (template images, an epoch with no
    usable pixel) are frozen for good. The flux prior has no curvature in
    ln flux; its precision here is 1, the scale of the posterior's exp(ln
    flux) tail below the noise, which caps the mass variance of a faint
    epoch at 1 e-fold^2. Also returns the prior-width variances (1 /
    precision; for a sky without a prior the data-only guess 1 / sum(weight)):
    the variance each coordinate has from its prior alone. Returns
    (precision, prior-width variance, flux mask), one value per coordinate.
    """
    widths = model.meta.prior_widths
    sigma_min = float(sampler_sde(model).sigma_min)
    pix = model.models.pixelated_batch_model.model
    sky = model.models.sky_batch_model.model
    psf = psf_params(model)
    is_template = np.asarray(model.meta.is_template, dtype=bool)
    unmasked_weight = np.sum(np.asarray(weight) * ~np.asarray(mask, dtype=bool), axis=(1, 2))

    # (prior precision, prior-width variance) per Param; callables take the element index
    scale_w, sky_w = widths.get("scene_scale"), widths.get("sky")
    rules = {
        id(pix.I.logI): (1.0 / sigma_min**2, sigma_min**2),  # the prior at sigma_min is at most this curved
        id(pix.scale): (0.0 if scale_w is None else 1.0 / scale_w**2, 1.0 if scale_w is None else scale_w**2),
        id(sky.I0): lambda idx: (
            (0.0, 1.0 / unmasked_weight[idx[0] if idx else 0]) if sky_w is None
            else (1.0 / sky_w[idx[0] if idx else 0] ** 2, sky_w[idx[0] if idx else 0] ** 2)
        ),
    }
    if model.meta.psf_kind == "basis":
        basis_w = np.asarray(widths["psf_basis"], dtype=float)  # (K,): one width per mode
        rules[id(psf["coef"])] = lambda idx: (1.0 / basis_w[idx[-1]] ** 2, basis_w[idx[-1]] ** 2)
    else:
        rules[id(psf["n"])] = (1.0 / widths["psf_n"] ** 2, widths["psf_n"] ** 2)
        rules[id(psf["fwhm"])] = (1.0 / widths["psf_fwhm"] ** 2, widths["psf_fwhm"] ** 2)  # log-transformed: relative width
        rules[id(psf["e1"])] = (1.0 / widths["psf_e"] ** 2, widths["psf_e"] ** 2)
        rules[id(psf["e2"])] = (1.0 / widths["psf_e"] ** 2, widths["psf_e"] ** 2)
    for target in model.target.images:
        rules[id(target.crtan)] = (1.0 / widths["wcs"] ** 2, widths["wcs"] ** 2)
    flux_params = set()
    for p in range(model.meta.shapes["P"]):
        ps = model.models[f"ps_batch_model_{p}"].model
        rules[id(ps.center)] = (1.0 / widths["ps_position"] ** 2, widths["ps_position"] ** 2)
        rules[id(ps.flux.allflux)] = lambda idx: (0.0 if is_template[idx[0] if idx else 0] else 1.0, 1.0)
        flux_params.add(id(ps.flux.allflux))

    entries = flat_index(model)
    precision = np.zeros(len(entries))
    reference = np.ones(len(entries))
    flux = np.zeros(len(entries), dtype=bool)
    unknown = set()
    for i, (param, idx) in enumerate(entries):
        rule = rules.get(id(param))
        if rule is None:
            unknown.add(param.name)
            continue
        precision[i], reference[i] = rule(idx) if callable(rule) else rule
        flux[i] = id(param) in flux_params
    if unknown:
        log(f"WARNING: no prior rule for {sorted(unknown)}, treated as unconstrained")
    return precision, reference, flux


def setup_inverse_mass(model, images, x0, scene_idx, blocks, weight, mask, scene_curvature):
    """
    inv_mass0: Gauss-Newton estimate of the posterior variance per
    coordinate, 1 / (diag(J^T W J) + prior precision), evaluated once at the
    initial state x0. The scene's curvature is given (`scene_curvature`, one
    value per scene coordinate: the analytic jacobian.SceneJacobian term);
    the blocks are probed with their groups (hmc.make_gauss_newton_fn).
    Coordinates with neither likelihood nor prior curvature, and
    point source fluxes without likelihood curvature (template images, an
    epoch with no usable pixel: their flat prior alone is improper), are
    marked flat, given unit inverse mass, and frozen by the caller.
    Returns (inv_mass0, prior-width variance, flat mask, likelihood
    curvature, prior precision), each one value per coordinate.
    """
    groups = [g for b in blocks for g in b.groups]
    idx = np.concatenate(groups)
    curvature = np.zeros(x0.shape[0])
    _, w = flat_data_weight(model)  # weights in exactly the order log_likelihood / images flatten the data
    gauss_newton = make_gauss_newton_fn(images, groups)
    curvature[idx] = np.nan_to_num(np.asarray(gauss_newton(x0, jnp.asarray(w, DTYPE)), dtype=np.float64))
    curvature[scene_idx] = np.nan_to_num(np.asarray(scene_curvature, dtype=np.float64))
    precision, reference, flux = prior_precision(model, weight, mask)
    total = np.maximum(curvature, 0.0) + precision
    flat = (total <= 0) | (flux & (curvature <= 0))
    inv_mass0 = np.where(flat, 1.0, 1.0 / np.where(flat, 1.0, total))
    return inv_mass0, reference, flat, curvature, precision


# Disk output helpers
#####################################################################
def save_chain_states(model, positions, group1, path):
    """Append the current state of every chain to the run's chain file,
    creating it on first use. The chains are caskade's batch axis: the
    positions (chains, dim) are set on the model in one batched set_values
    (the valid-range mapping runs once per parameter for all chains), and
    one save_state / append_state writes every parameter once, so the file
    holds each sampled parameter as (saved, chains, *shape) and each static
    parameter as (saved, *shape). The single-state values are put back
    afterwards (restore_values): caskade sizes the parameters of its forward
    calls from the stored values, so a chain-batched model would break the
    next kernel the sampler compiles."""
    single_state = snapshot_values(model)
    with ck.ValidContext(model):
        model.set_values((positions, group1))
    if path.exists():
        model.append_state(str(path))
    else:
        if "compression" in inspect.signature(model.save_state).parameters:
            # uncompressed appends: the file is written every save_every steps
            # and gzip gains little on float32 samples (an option of caskade > 1.1.5)
            model.save_state(str(path), appendable=True, compression=None)
        else:
            model.save_state(str(path), appendable=True)
    restore_values(model, single_state)


def snapshot_values(model):
    """The stored value of every dynamic parameter, per group (restore_values)."""
    return [[p.value for p in model.dynamic_params if p.group == g] for g in model.dynamic_param_groups]


def restore_values(model, values):
    """Put the values of snapshot_values back, parameter by parameter (outside
    a ValidContext, so they are assigned as they are). Needed after a
    chain-batched set_values: caskade infers a parameter's batch shape from
    its stored value, so a flat single-state set_values would be sized
    wrongly until the single-state values are back."""
    model.set_values(values if len(values) > 1 else values[0])


def write_trace(path, trace):
    """Flush the diagnostics to an npz atomically (write then rename)."""
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **{k: np.asarray(v) for k, v in trace.items()})
    os.replace(tmp, path)
