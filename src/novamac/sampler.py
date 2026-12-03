"""
Pieces of the annealed sampler that the Novamac class assembles: the
schedule, the parameter blocks and their release rules, the prior energy
offset, the linear-coordinate table for the Gibbs refresh, the setup mass
matrix, the initial step size search and the chain-file writers. The method
itself is described in hmc.py; the loop that runs it is Novamac.sample.
"""

import os

import inspect

import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np

from ._backend import DTYPE
from .hmc import block_indices, flat_index, make_gauss_newton_fn, sampler_sde
from .utils import log


# Schedule
#####################################################################
def start_time(sde, sigma_start):
    """t at which sigma(t) = sigma_start on the prior's VE schedule (1 if sigma_start is None)."""
    if sigma_start is None:
        return 1.0
    t = float(np.log(sigma_start / sde.sigma_min) / np.log(sde.sigma_max / sde.sigma_min))
    if not 0.0 < t <= 1.0:
        raise ValueError(f"sigma_start={sigma_start} is outside the prior's sigma range [{sde.sigma_min}, {sde.sigma_max}]")
    return t


def plateau_lengths(plateau_at, plateau_steps):
    """(fractions of t_start in anneal order, highest first; steps per plateau)
    from plateau_at (a number or a sequence) and plateau_steps (one number
    for every plateau, or one per plateau in anneal order). Both empty
    without plateaus (no plateau_steps above 0)."""
    steps = np.atleast_1d(np.asarray(plateau_steps, dtype=int))
    if not np.any(steps > 0):
        return np.zeros(0), np.zeros(0, dtype=int)
    fractions = [] if plateau_at is None else np.atleast_1d(np.asarray(plateau_at, dtype=float))
    if len(fractions) == 0 or np.any((fractions <= 0.0) | (fractions > 1.0)):
        raise ValueError(f"plateau_at={plateau_at} must be fractions of t_start in (0, 1] when plateau_steps > 0")
    fractions = np.asarray(sorted(set(fractions.tolist()), reverse=True))  # highest t first: anneal order
    if len(steps) not in (1, len(fractions)) or np.any(steps < 0):
        raise ValueError(f"plateau_steps={plateau_steps} must be one number or one non-negative number per plateau ({len(fractions)})")
    return fractions, np.broadcast_to(steps, fractions.shape).copy()


def build_schedule(t_start, warmup_steps, anneal_steps, hold_steps, plateau_at=None, plateau_steps=0):
    """The diffusion time per step: warmup_steps at t_start, linear to 0
    over anneal_steps, hold at 0. With plateau_steps > 0 the anneal pauses
    at each of the fractions of t_start in plateau_at (a number or a
    sequence) for plateau_steps steps (one number, or one per plateau in
    anneal order, highest t first): each pause sits right after the first
    anneal step whose t is <= that fraction times t_start, so the anneal
    phase is anneal_steps + the plateaus' total long. Returns (t per step,
    the plateaus' first steps as an int array, empty without plateaus)."""
    anneal = t_start * (1.0 - np.arange(1, anneal_steps + 1) / anneal_steps)
    starts = []
    fractions, lengths = plateau_lengths(plateau_at, plateau_steps)
    if len(fractions):
        pieces, k0, paused = [], 0, 0
        for frac, n in zip(fractions, lengths):
            # the first anneal step at or below the fraction, with a tolerance so a
            # fraction that lands exactly on a step (k/17 with 4352 steps) is not
            # pushed one step late by rounding, which would break the whole-chunk
            # ramps of ramp_predictor_only
            k = int(np.argmax(anneal <= frac * t_start * (1.0 + 1e-9)))
            starts.append(warmup_steps + k + 1 + paused)
            pieces += [anneal[k0 : k + 1], np.full(n, anneal[k])]
            k0, paused = k + 1, paused + int(n)
        anneal = np.concatenate(pieces + [anneal[k0:]])
    return np.concatenate([np.full(warmup_steps, t_start), anneal, np.zeros(hold_steps)]), np.asarray(starts, dtype=int)


def ramp_chunks(ts, ts_prev, chunk_bounds, below_t=np.inf):
    """Per chunk, whether every step of it lowers t (a ramp chunk) as opposed
    to none of them (warmup, plateau, hold), and the chunk starts at or below
    `below_t` (the t it ramps down from; inf = every ramp chunk). A chunk that
    mixes ramp and fixed-t steps is an error: the predictor-only ramps
    (Novamac.ramp_predictor_only) run a whole chunk one way or the other, so
    the warmup, every ramp segment and every plateau must be whole chunks
    (multiples of chunk_steps)."""
    ts, ts_prev = np.asarray(ts), np.asarray(ts_prev)
    ramp = ts < ts_prev
    out = []
    for s0, s1 in chunk_bounds:
        r = ramp[s0:s1]
        if r.any() and not r.all():
            raise ValueError(
                f"chunk {s0}-{s1} mixes anneal ramp and fixed-t steps; with ramp_predictor_only the warmup, "
                "every ramp segment and every plateau must be whole chunks (e.g. plateau_steps and "
                "anneal_steps / (number of plateaus + 1) multiples of chunk_steps)"
            )
        out.append(bool(r.all()) and float(ts_prev[s0:s1].max()) <= below_t)
    return np.asarray(out)


# Parameter blocks
#####################################################################
class Block:
    """A frozen-then-released set of coordinates. `groups` partitions `idx`
    into sets that share no data pixels / are decoupled in the Hessian (one
    probe each, see hmc.make_gauss_newton_fn and make_block_curvature_fn).
    Released at t <= t_earliest if the curvature criterion is met (probed
    periodically), at t <= t_latest regardless; t_latest == t_earliest means
    an unconditional release."""

    def __init__(self, name, groups, t_earliest, t_latest=None):
        self.name = name
        self.groups = [np.asarray(g, dtype=int) for g in groups]
        self.idx = np.concatenate(self.groups)
        self.t_earliest = np.inf if t_earliest is None else float(t_earliest)
        self.t_latest = self.t_earliest if t_latest is None else float(t_latest)
        assert self.t_latest <= self.t_earliest, f"{name}: latest release must not precede earliest"
        self.released_chunk = None  # chunk index at which the block was released
        self.last_probe_chunk = None

    def freeze(self):
        self.t_earliest = self.t_latest = -np.inf


BLOCK_NAMES = ("scene_scale", "sky", "alignment", "ps_flux", "ps_center", "psf")


def parameter_blocks(model, release_t, release_latest_t):
    """The non-scene blocks with their decoupled groups: per-image parameters
    decouple across images (the likelihood is a sum over images), so one
    group per parameter type / component."""
    pix = model.models.pixelated_batch_model.model
    psf, sky = pix.psf, model.models.sky_batch_model.model
    crtan = [t.crtan for t in model.target.images]
    ps = [model.models[f"ps_batch_model_{p}"].model for p in range(model.meta.shapes["P"])]
    groups = {
        "scene_scale": [block_indices(model, [pix.scale])],
        "sky": [block_indices(model, [sky.I0])],
        "alignment": [block_indices(model, crtan, element=(k,)) for k in range(2)],
        "ps_flux": [block_indices(model, [m.flux.allflux]) for m in ps],
        "ps_center": [[i] for m in ps for i in block_indices(model, [m.center])],
        "psf": [block_indices(model, [p]) for p in (psf.n, psf.Rd.fwhm, psf.q.e1, psf.q.e2)],
    }
    unknown = set(release_t) - set(groups)
    if unknown:
        raise ValueError(f"release_t names unknown blocks {sorted(unknown)}; known: {BLOCK_NAMES}")
    blocks = [Block(name, g, release_t.get(name), release_latest_t.get(name)) for name, g in groups.items()]
    return [b for b in blocks if len(b.idx)]



# Chain restarts
#####################################################################
def lagging_chains(loglik, lag_chunks, gap, persist):
    """
    The chain restart test: which chains have had a log-likelihood more than
    `gap` below the top chain's for `persist` consecutive chunks. `loglik`
    (C,) is the chains' log-likelihood at the end of this chunk and
    `lag_chunks` (C,) the consecutive chunks each has lagged so far. Returns
    (lagging (C,) bool, updated lag_chunks); a lagging chain's count is reset
    (it restarts from the top chain). The top chain never lags.
    """
    loglik = np.asarray(loglik, dtype=float)
    behind = (loglik.max() - loglik) > gap
    lag_chunks = np.where(behind, np.asarray(lag_chunks) + 1, 0)
    lagging = lag_chunks >= persist
    lag_chunks = np.where(lagging, 0, lag_chunks)
    return lagging, lag_chunks


def accept_copy(logp_source, logp_chain, u):
    """
    Metropolis test of a chain copy: the lagging chain is proposed the
    source chain's state and takes it with probability
    min(1, pi(source) / pi(chain)), the proposal treated as symmetric (the
    source would be proposed the chain's state in the reverse move).
    `logp_*` are the full annealed log densities of the two states at the
    same t, `u` a uniform draw. Returns (accepted, log alpha).
    """
    log_alpha = float(logp_source) - float(logp_chain)
    if not np.isfinite(log_alpha):
        log_alpha = np.inf if np.isfinite(logp_source) else -np.inf  # a finite state beats a non-finite one
    return bool(np.log(u) < log_alpha), log_alpha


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
    levels x N x pixel_offset. Passing the per-pixel energy there left a
    total of (levels - 1) x N x E/N ~ 5e7 in float32 (spacing ~4 nats), the
    Metropolis test was quantised to noise and the step sizes collapsed.
    model.meta.prior_offset_multiplicity records it.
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
        # pixel, which showed as a sawtooth of ~1e4 in the logged log prior
        # with one tooth per node (the last one ending at sigma_min, i.e. at
        # the hold start). The sign is whatever the prior's energy convention
        # gives; the magnitude is what follows the power law.
        sign = float(np.sign(values[0]))
        log_vals = jnp.asarray(np.log(np.abs(values)), DTYPE)
        model.meta.prior_energy_offset = lambda sigma: sign * jnp.exp(jnp.interp(jnp.log(sigma), log_sig, log_vals))
    else:
        vals = jnp.asarray(values, DTYPE)
        model.meta.prior_energy_offset = lambda sigma: jnp.interp(jnp.log(sigma), log_sig, vals)
    return sigmas, values


# Residual variance of the denoised scene
#####################################################################
def calibrate_tweedie_variance(model, images, x0, scene_idx, sigmas, rng_key, jac=None, scale=1.0, valid=None, n_samples=16, n_steps=128):
    """
    Measure v(sigma), the residual log-variance of the Tweedie-denoised scene
    that the likelihood's broadening assumes (hmc.make_broadening_fn), on the
    prior's own samples: draw `n_samples` scenes x_0 from the prior
    (probability flow, `n_steps` Heun steps), noise each to x_0 + sigma z and
    denoise, D = x_t + sigma^2 score(x_t, sigma). Two answers, per sigma:

      "pixel"  mean over pixels and samples of (D - x_0)^2: the variance of a
               single scene pixel about its denoised value. The trace of the
               denoiser's Jacobian over the pixel count is this over sigma^2.
      "data"   the v that makes the broadening right where it is used, in the
               model images: with F(.) the rendered images (images(x) with the
               scene replaced) and jj(D) = diag(J J^T) at the denoised scene
               (jac.jj_diag), expm1(v) = mean over samples of
               sum_p (F(D) - F(x_0))_p^2 / sum_p jj(D)_p, the sums over the
               pixels `valid`. Needs `jac`.

    The two differ because the denoiser's errors are correlated between
    neighbouring scene pixels: it removes the pixel-scale noise but not the
    part of it that looks like a smooth change of brightness, and a PSF
    footprint adds the errors of the pixels under it coherently. The
    broadening's jj assumes them independent, so the per-pixel variance
    understates the scatter of a model pixel by about the number of scene
    pixels the errors are correlated over.

    Both are made non-decreasing in sigma (running maximum). Returns
    {"sigma", "pixel", "data" (None without jac), "data_median"}.
    """
    prior = model.meta.host_prior
    shift = float(np.log(getattr(model.meta, "prior_scene_factor", 1.0)))  # prior coordinate - scene coordinate
    k_sample, k_noise = jax.random.split(rng_key)
    x_clean = jnp.asarray(prior.sample(k_sample, n=n_samples, n_steps=n_steps), DTYPE)  # (n, 1, H, W), the prior's coordinate
    noise = jax.random.normal(k_noise, x_clean.shape, DTYPE)
    scene_dev = jnp.asarray(scene_idx)
    x0 = jnp.asarray(x0, DTYPE)
    shape = x_clean.shape[-2:]

    def render(scene):  # the model images of the initial state with its scene replaced (prior coordinate in)
        return np.asarray(images(x0.at[scene_dev].set((scene - shift).ravel())), dtype=np.float64)

    valid = np.ones(0, dtype=bool) if valid is None else np.asarray(valid, dtype=bool).ravel()
    clean_images = [render(x_clean[i, 0]) for i in range(n_samples)] if jac is not None else None
    pixel, data, data_med = [], [], []
    for sg in np.asarray(sigmas, dtype=np.float64):
        x_t = x_clean + float(sg) * noise
        den = x_t + float(sg) ** 2 * jnp.asarray(prior.score(x_t, float(sg)), DTYPE).reshape(x_t.shape)
        pixel.append(float(jnp.mean((den - x_clean) ** 2)))
        if jac is None:
            continue
        ratio = []
        for i in range(n_samples):
            diff = render(den[i, 0]) - clean_images[i]
            jj = jac.jj_diag(np.exp(2.0 * (np.asarray(den[i, 0], dtype=np.float64) - shift)).reshape(shape), scale)
            ratio.append(np.sum(diff[valid] ** 2) / np.sum(jj[valid]))
        data.append(float(np.log1p(np.mean(ratio))))
        data_med.append(float(np.log1p(np.median(ratio))))
    mono = lambda v: np.maximum.accumulate(np.asarray(v, dtype=np.float64))  # noqa: E731
    return {
        "sigma": np.asarray(sigmas, dtype=np.float64),
        "pixel": mono(pixel),
        "data": mono(data) if jac is not None else None,
        "data_median": np.asarray(data_med) if jac is not None else None,
    }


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
    precision; for a sky without a prior the data-only guess 1 / sum(weight))
    used as the reference in the release criterion.
    """
    widths = model.meta.prior_widths
    sigma_min = float(sampler_sde(model).sigma_min)
    pix = model.models.pixelated_batch_model.model
    psf, sky = pix.psf, model.models.sky_batch_model.model
    is_template = np.asarray(model.meta.is_template, dtype=bool)
    unmasked_weight = np.sum(np.asarray(weight) * ~np.asarray(mask, dtype=bool), axis=(1, 2))

    # (prior precision, reference variance) per Param; callables take the element index
    scale_w, sky_w = widths.get("scene_scale"), widths.get("sky")
    rules = {
        id(pix.I.logI): (1.0 / sigma_min**2, sigma_min**2),  # the prior at sigma_min is at most this curved
        id(pix.scale): (0.0 if scale_w is None else 1.0 / scale_w**2, 1.0 if scale_w is None else scale_w**2),
        id(psf.n): (1.0 / widths["psf_n"] ** 2, widths["psf_n"] ** 2),
        id(psf.Rd.fwhm): (1.0 / widths["psf_fwhm"] ** 2, widths["psf_fwhm"] ** 2),  # log-transformed: relative width
        id(psf.q.e1): (1.0 / widths["psf_e"] ** 2, widths["psf_e"] ** 2),
        id(psf.q.e2): (1.0 / widths["psf_e"] ** 2, widths["psf_e"] ** 2),
        id(sky.I0): lambda idx: (
            (0.0, 1.0 / unmasked_weight[idx[0] if idx else 0]) if sky_w is None
            else (1.0 / sky_w[idx[0] if idx else 0] ** 2, sky_w[idx[0] if idx else 0] ** 2)
        ),
    }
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


def setup_inverse_mass(model, images, x0, scene_idx, blocks, weight, mask, scene_curvature=None, likelihood=True):
    """
    inv_mass0: Gauss-Newton estimate of the t = 0 posterior variance per
    coordinate, 1 / (diag(J^T W J) + prior precision), evaluated once at the
    initial state. The scene's curvature is given (`scene_curvature`, one
    value per scene coordinate: the analytic jacobian.SceneJacobian term),
    the blocks are probed with their groups. Coordinates with neither
    likelihood nor prior curvature, and point source fluxes without
    likelihood curvature (template images, an epoch with no usable pixel:
    their flat prior alone is improper), are reported and frozen by the caller.
    Returns (inv_mass0, reference variance, flat mask, curvature, prior precision).
    """
    groups = [g for b in blocks for g in b.groups]
    idx = np.concatenate(groups)
    curvature = np.zeros(x0.shape[0])
    if likelihood:  # no likelihood, no likelihood curvature (and no inf * 0 from an overflowing start)
        _, w = flat_data_weight(model)  # weights in exactly the order log_likelihood / images flatten the data
        gauss_newton = make_gauss_newton_fn(images, groups)
        curvature[idx] = np.nan_to_num(np.asarray(gauss_newton(x0, jnp.asarray(w, DTYPE)), dtype=np.float64))
        if scene_curvature is not None:
            curvature[scene_idx] = np.nan_to_num(np.asarray(scene_curvature, dtype=np.float64))
    precision, reference, flux = prior_precision(model, weight, mask)
    total = np.maximum(curvature, 0.0) + precision
    flat = (total <= 0) | (flux & (curvature <= 0))
    inv_mass0 = np.where(flat, 1.0, 1.0 / np.where(flat, 1.0, total))
    return inv_mass0, reference, flat, curvature, precision


# Initial step size
#####################################################################
def find_initial_step_size(runner_1step, rng, positions, inv_mass0, t, jj, t_release, scene_mask, as_dev,
                           initial_step_size=0.1, tune_nuis=False, max_rounds=30):
    """
    Stan-style search: double (halve) the step size while single HMC steps
    are accepted with probability above (below) 0.5, stop at the first
    crossing. Per chain. With tune_nuis the non-scene sub-step's step size
    is searched at the same time from its own acceptance. Returns
    (rng, step_size, step_size_nuis, first_trace), the last the runner's
    trace of the first trial step from the starting point (the caller's
    start diagnostic).
    """
    num_chains = positions.shape[0]
    keys = ("accept_prob", "accept_prob_nuis") if tune_nuis else ("accept_prob",)
    step = {k: np.full(num_chains, initial_step_size) for k in keys}
    direction = {k: np.zeros(num_chains) for k in keys}
    done = {k: np.zeros(num_chains, dtype=bool) for k in keys}
    ts = as_dev(np.array([t]))
    nuis = lambda: step.get("accept_prob_nuis", step["accept_prob"])  # noqa: E731
    first_trace = None
    for _ in range(max_rounds):
        rng, key = jax.random.split(rng)
        _, ctrace = runner_1step(
            jax.random.split(key, num_chains), positions, as_dev(step["accept_prob"]), as_dev(nuis()), as_dev(inv_mass0),
            ts, ts, jj, as_dev(t_release), as_dev(scene_mask),
        )  # fmt: skip
        if first_trace is None:
            first_trace = ctrace
        for k in keys:
            acc = np.asarray(ctrace[k])[:, 0]
            new_direction = np.where(acc > 0.5, 1.0, -1.0)
            done[k] |= (direction[k] != 0) & (new_direction != direction[k])
            direction[k] = np.where(done[k], direction[k], new_direction)
            step[k] = np.where(done[k], step[k], step[k] * np.where(direction[k] > 0, 2.0, 0.5))
        if all(np.all(d) for d in done.values()):
            break
    return rng, step["accept_prob"], nuis(), first_trace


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
            # and gzip saved little on float32 samples (caskade > 1.1.5)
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
