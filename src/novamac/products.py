"""
The files a run writes and the readers for them.

All products of a run live in one directory under one name prefix:

  {name}_chains.h5        caskade state file with every saved state of every
                          chain, the chains as the batch axis of each sampled
                          parameter. Saved state k is the chains' position at
                          step trace["saved_step"][k]; index 0 is the starting
                          point. The scene in it is always x, the clean scene
                          the likelihood sees. Physical parameter values.
  {name}_trace.npz        the record of the run (keys below), rewritten after
                          every save, so a run in progress can be read.
  {name}_tweedie.npz      scene_hat (saved, chains, H, W): the prior's
                          estimate of the clean scene at every saved state,
                          in the scene's flux units. In the tether phase
                          it is exp(z + rho^2 score(z)), z and rho those of
                          each chain's level; in the hold the same estimate
                          of x at the prior's smallest noise level. With
                          saved_step and saved_t as in the trace.
  {name}_tether_z.npz     z (saved, chains, H, W): the noisy scene z, in ln I,
                          at every saved state of the tether phase, with
                          saved_step, saved_level, saved_rho (the median
                          chain's noise level) and rho (the ladder).
  {name}_timings.json     wall-clock seconds per stage.
  {name}_<figure>.pdf     the plots (novamac.plots).

The run has two phases. In the tether phase every chain walks down a ladder
of noise levels at its own pace; one step is one cycle of the tether. The
hold is plain HMC on the posterior at t = 0, and its states saved from
draws_from_step on are the posterior draws. A chunk is a group of steps run
in one call, after which the step sizes are adapted and the per-chunk
entries recorded.

The trace
---------
The run:
  name, sampler ("tether"), settings (the Novamac settings as JSON),
  num_chains, chunk_steps (steps per chunk), hold_steps, steps_done (the
  steps recorded so far; the per-step and per-chunk entries beyond it are
  not filled yet), draws_from_step (the hold's step sizes are fixed from
  this step on and the saved states are posterior draws), t_start (the
  diffusion time of the first level), prior_t_min.

The schedule. These keys keep the names the readers that exist look up.
What they hold belongs to the tether phase: the "anneal" is that phase and a
"plateau" is one of its levels.
  warmup_steps    always 0
  anneal_steps    the length of the tether phase in steps: the hold starts
                  after it
  plateau_step, plateau_steps, plateau_t
                  the first step, the length and the diffusion time of each
                  level, as the median chain went through them (while the
                  tether phase is still running: the longest the schedule
                  allows, like anneal_steps)
  tether_rho, tether_tie_width, tether_mean_shift
                  per level: the noise level rho of z (in ln I), the width
                  of the Gaussian tying x to the denoised z, and the shift of
                  that Gaussian's centre

Per step (steps,):
  t               diffusion time of the median chain's level (0 in the hold)
Per step and chain (steps, chains):
  logdensity      log density of the state the step ends on: the tether's
                  joint density of (x, z) at the chain's level, the
                  posterior in the hold
  loglik          log likelihood of x as the kernel evaluates it: with the
                  tether's extra variance in the tether phase, plain in the
                  hold
  logprior        log prior: of z at its noise level in the tether phase, of
                  x in the hold, plus the priors of the non-scene parameters
  logtie          log density of the tie between x and z (nan in the hold)
  accept_prob, log_alpha
                  acceptance probability and log Metropolis ratio of the
                  scene transition: x and z in one move in the tether phase,
                  x in the hold
  accept_prob_nuis, log_alpha_nuis
                  the same for the transition of the non-scene parameters
  divergent, divergent_nuis
                  whether the transition's log Metropolis ratio fell below
                  the hold kernel's divergence threshold; set in the hold

Per chunk (chunks,) or (chunks, chains):
  chunk_step      the last step of each chunk
  chunk_t         t at the end of the chunk
  chunk_level     the level of every chain in every tether chunk, -1 in the
                  hold
  step_size, step_size_nuis
                  step sizes of the two transitions during the chunk
  chunk_logdensity, chunk_loglik
                  log density and PLAIN log likelihood of x at the end of the
                  chunk. chunk_loglik is the likelihood to compare between
                  chains, levels and phases.
  scores, score_fields
                  (chunks, chains, fields): norms of the likelihood and prior
                  scores of the posterior at t = 0 (hmc.make_score_fn);
                  score_fields names the last axis
  gibbs_accept, cond_mean, cond_cov
                  the linear refresh of the sky levels and point-source
                  fluxes: the fraction of images whose refresh was accepted,
                  and the mean and covariance of the likelihood's
                  conditional of the refreshed coordinates given the rest of
                  the state
                  (likelihood_flux_moments)
  lin_idx, lin_image, lin_source, lin_is_log
                  the refreshed coordinates: index in the parameter vector,
                  image, point source (-1 for a sky level), and whether the
                  coordinate is the logarithm of the quantity

Saved states (saved,):
  saved_step, saved_t, saved_level
                  step, median chain's t, and level of every chain (saved,
                  chains; the number of levels once in the hold)

Parameter blocks and masses:
  scene_idx, scene_shape, block_names, block_idx_<name>
                  where the scene and each non-scene block sit in the
                  parameter vector
  block_t_release, block_release_step, block_release_t
                  the diffusion time at or below which a block is free, and
                  the step and time at which it was first freed (-1 and nan
                  for a block that stays fixed)
  inv_mass0, inv_mass0_setup, gauss_newton_curvature
                  the diagonal inverse mass in force, the one made at setup,
                  and the likelihood curvature behind it
  jj_diag, jj_diag_setup, mass_refresh_step
                  diag(J J^T) of the images with respect to the log scene,
                  current and at setup, and the steps at which it and the
                  scene mass were recomputed
  prior_offset_sigma, prior_offset_value
                  the prior's per-pixel energy offset against noise level

Pacing:
  pace_step, pace_chain, pace_from, pace_to, pace_reason
                  every change of level of a chain (pace_to equal to the
                  number of levels: the chain has finished the ladder)
  chain_low_sigma, chain_clipped, pace_let_through
                  per chain at the end of the run: how far its log likelihood
                  over the draws lies from the chains' median in robust
                  standard deviations, whether that marks it as an outlier,
                  and whether it was let through a level while low

The readers here and in plots.py and diagnostics.py look up these keys only,
so a trace that holds further keys loads and plots the same.
"""

import json
import warnings
from pathlib import Path

import h5py
import numpy as np
from caskade.warnings import InvalidValueWarning


class RunFiles:
    """Paths of one run's products: `RunFiles(out_dir, name)`."""

    def __init__(self, out_dir, name: str):
        self.out_dir = Path(out_dir)
        self.name = str(name)

    def mkdir(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        return self.out_dir

    def path(self, suffix: str) -> Path:
        return self.out_dir / f"{self.name}_{suffix}"

    @property
    def chains(self) -> Path:
        """The caskade chain file: every saved state of every chain, the chains
        as the batch axis of each sampled parameter (sampler.save_chain_states)."""
        return self.path("chains.h5")

    @property
    def trace(self) -> Path:
        return self.path("trace.npz")

    @property
    def tweedie(self) -> Path:
        return self.path("tweedie.npz")

    @property
    def timings(self) -> Path:
        return self.path("timings.json")

    def figure(self, what: str, ext: str = "pdf") -> Path:
        return self.path(f"{what}.{ext}")

    def exists(self) -> bool:
        return self.trace.exists()

    def load_trace(self) -> dict:
        return dict(np.load(self.trace, allow_pickle=False))

    def load_timings(self) -> dict:
        return json.loads(self.timings.read_text())

    def num_chains(self) -> int:
        return int(self.load_trace()["num_chains"])

    def __repr__(self):
        return f"RunFiles({str(self.out_dir)!r}, {self.name!r})"


# Chain file helpers
#####################################################################
def num_saved_states(h5file) -> int:
    """Number of states appended to the open chain file (h5py.File). Every
    param dataset has the same leading sample axis, so read it off the first
    appendable one found."""
    found = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.attrs.get("appendable", False):
            found.append(obj.shape[0])
            return True  # stop walking

    h5file.visititems(visit)
    if not found:
        raise ValueError(f"{h5file.filename} holds no appendable parameter datasets")
    return found[0]


def load_chain_state(model, h5file, index: int, chain: int):
    """Set the model parameters to saved state `index` of chain `chain` from
    the open chain file (an h5py.File). Negative indices count from the end.
    caskade loads the state with the chains as the batch axis of every
    sampled parameter; the chain's values are then selected so the model is
    an ordinary single-state model again."""
    # caskade restores the valid range one bound at a time, which raises a
    # spurious "outside the valid range" warning for cyclic params like PA
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InvalidValueWarning)
        model.load_state(h5file, index=index)
    n_chains = chain_axis_length(h5file)
    for p in model.dynamic_params:
        v = p.value
        if v is not None and v.ndim >= 1 and v.shape[0] == n_chains and not (p.group == 1):
            p.value = v[chain]


def chain_axis_length(h5) -> int:
    """The number of chains in the chain file: the batch axis of the scene."""
    found = []

    def visit(name, obj):
        if name.endswith("pixelated_batch_model/model/I/value") and isinstance(obj, h5py.Dataset):
            found.append(obj.shape[1])
            return True

    h5.visititems(visit)
    if not found:
        raise ValueError(f"{h5.filename}: no scene dataset")
    return found[0]


def read_param_history(h5, suffix, n_chains=None):
    """All saved states of one parameter, read straight from the chain file:
    the dataset whose path ends with `suffix` (e.g. "ps_batch_model_0/model/
    flux/value"). caskade stores appendable values with the sample index as
    the leading axis and the sampler sets the chains as the batch axis of the
    sampled parameters, so a sampled parameter comes back as (n_saved,
    n_chains, *param_shape) and a static one as (n_saved, *param_shape); with
    `n_chains` given a static parameter is repeated over a chain axis so
    every result has the chain axis."""
    found = []

    def visit(name, obj):
        if name.endswith(suffix) and isinstance(obj, h5py.Dataset):
            found.append((obj[()], str(obj.attrs.get("node_type", ""))))
            return True

    h5.visititems(visit)
    if not found:
        raise ValueError(f"{h5.filename}: no dataset ending in {suffix}")
    value, node_type = found[0]
    value = np.asarray(value)
    if n_chains is not None and ("static" in node_type or value.ndim < 2 or value.shape[1] != n_chains):
        value = np.broadcast_to(value[:, None], (value.shape[0], n_chains) + value.shape[1:])
    return value


# Where the chain file keeps the PSF of each image. Moffat: the sampled
# coordinates (psf.moffat_to_shape; caskade files a parameter under the first
# node that links it, so n, fwhm, e1 and e2 sit below one of the Moffat
# pointers) and the Moffat parameters the model renders, saved as evaluated
# pointers. Basis PSF: the coefficients, below the weights pointer.
PSF_DATASETS = {"n": "/n/value", "fwhm": "/fwhm/value", "e1": "/e1/value", "e2": "/e2/value",
                "Rd": "_psf/Rd/value", "q": "_psf/q/value", "PA": "_psf/PA/value"}  # fmt: skip
PSF_BASIS_DATASETS = {"coef": "/coef/value"}


def read_psf_history(h5, n_chains=None):
    """All saved states of the PSF parameters, {name: read_param_history}:
    for the Moffat the sampled n, fwhm, e1, e2 and the Rd, q, PA they give
    (one value per image); for the basis PSF the coefficients `coef` (K per
    image)."""
    found = []
    h5.visititems(lambda name, obj: found.append(name) if name.endswith(PSF_BASIS_DATASETS["coef"]) else None)
    datasets = PSF_BASIS_DATASETS if found else PSF_DATASETS
    return {k: read_param_history(h5, suffix, n_chains) for k, suffix in datasets.items()}


def read_scene_history(h5):
    """All saved states of the pixelated scene (n_saved, n_chains, H, W),
    physical flux (the prior's units; the model renders scale x I)."""
    return read_param_history(h5, "pixelated_batch_model/model/I/value")


def collect_fluxes(files: RunFiles, n_chains: int = None):
    """
    Point-source fluxes at every saved state of every chain, read from the
    chain file without building the model: (chains, saved, P, N). The flux
    is a pointer parameter (allflux x template indicator) and caskade saved
    its evaluated value, so it is already zero on template images.
    """
    with h5py.File(files.chains, "r") as h5:
        n_chains = chain_axis_length(h5) if n_chains is None else n_chains
        per_ps = []
        p = 0
        while True:
            try:
                per_ps.append(read_param_history(h5, f"ps_batch_model_{p}/model/flux/value", n_chains))
            except ValueError:
                break
            p += 1
    return np.transpose(np.stack(per_ps, axis=2), (1, 0, 2, 3))  # (saved, chains, P, N) -> (chains, saved, P, N)


def draw_states(trace):
    """Which saved states are posterior draws: those of the hold saved from
    draws_from_step on. The tether phase's states follow the tether's own
    densities, and until draws_from_step the hold still adapts its step
    sizes, which a kernel that leaves the posterior invariant must not do."""
    return np.asarray(trace["saved_step"]) >= int(trace["draws_from_step"])


def summarize_draws(fluxes, trace):
    """Mean and standard deviation of the point-source fluxes over the
    posterior draws (chains x draw states): (P, N) each, or None without
    any draw. `fluxes` is collect_fluxes' (chains, saved, P, N)."""
    draws = draw_states(trace)[: fluxes.shape[1]]
    if not draws.any():
        return None
    f = fluxes[:, draws].reshape(-1, *fluxes.shape[2:])
    return f.mean(axis=0), f.std(axis=0), f.shape[0]


def likelihood_flux_moments(trace, correct=False):
    """
    The likelihood-only point-source fluxes: what the data say about each
    flux without the positivity constraint, the number to hand to an
    analysis that wants fluxes with Gaussian errors (it can be negative on a
    faint epoch).

    At every chunk of the draws (the hold from draws_from_step on) the
    linear refresh stores, per chain, the mean and covariance of the
    likelihood's conditional of each flux given the rest of the state (scene,
    alignment, PSF): forced photometry on the data minus that state's scene.
    With a fixed variance plane the conditional is a Gaussian; with the
    variance from the model it is not quite one, and the moments stored are
    its own (hmc.make_linear_gibbs_fn integrates them). The estimate is the
    mixture of those conditionals over the states: the mean of their means,
    and the mean of their variances plus the scatter of their means, so the
    uncertainty of the scene is included.

    The states were sampled with flux > 0, so the density of the conditional
    means m over the states carries the factor prod_k Phi(m_k / std_k) (the
    part of each conditional the constraint keeps), which favours a scene
    that is fainter under the transient and so raises every flux of a source
    with many epochs consistent with zero, together: on the mocks +0.09 std
    per epoch on average, a common offset of about its own error (1.5 at
    worst) on a light curve with tens of undetected epochs. "shift" is an
    estimate of that offset, as the correction that would remove it: the
    factor divided out of the Gaussian that matches the states' means (mean
    mu, covariance S). With g and H the gradient and Hessian of
    - sum_k ln Phi(m_k / std_k) at mu, the means have covariance
    S' = (S^-1 - H)^-1 and mean mu + S' g under a prior flat in the flux on
    the whole real line; H is capped where it would more than double the
    variance of the means along some direction. It is reported and not
    applied: it removes the offset on average over mocks, but it is
    proportional to S, which 16 chains fix to some 40%, so on the light
    curves where it is large it moves by as much as the offset between runs
    of the same data. Read a shift below about -0.3 as a flag that the
    baseline of that light curve may sit high. `correct` applies it (mean
    mu + S' g, std from S').

    Returns {"mean", "std"}: (P, N), nan on template images and where the
    flux was not refreshed, "shift": (P, N), the correction of the mean in
    units of std (<= 0, about -0.5 with 25 undetected epochs), applied only
    with `correct`, and "n_states"; None if the run stored no conditionals
    or has no draw chunk yet. The posterior of the sampled (positive) flux
    is summarize_draws.
    """
    if "cond_mean" not in trace:
        return None
    n_chunks = int(np.sum(trace["chunk_step"] <= int(trace["steps_done"])))
    in_draws = trace["chunk_step"][:n_chunks] >= int(trace["draws_from_step"])
    hold = np.where(in_draws & np.all(np.isfinite(trace["cond_mean"][:n_chunks]), axis=(1, 2)))[0]
    k = np.where(np.asarray(trace["lin_source"]) >= 0)[0]
    if len(hold) == 0 or len(k) == 0:
        return None
    means = trace["cond_mean"][hold].astype(np.float64)[:, :, k].reshape(-1, len(k))  # (S, K)
    var = np.einsum("sckk->sck", trace["cond_cov"][hold].astype(np.float64))[:, :, k].reshape(-1, len(k)).mean(axis=0)
    mu = means.mean(axis=0)
    spread = np.atleast_2d(np.cov(means.T, bias=True))  # (K, K): the scene's part of the uncertainty
    from scipy.special import log_ndtr

    sd = np.sqrt(var)
    z = mu / sd
    r = np.exp(-0.5 * z**2 - 0.5 * np.log(2 * np.pi) - log_ndtr(z))  # phi / Phi
    g, h = -r / sd, r * (z + r) / var
    top = np.linalg.eigvalsh(np.sqrt(h)[:, None] * spread * np.sqrt(h)[None, :])[-1]
    h = h * min(1.0, 0.5 / top) if top > 0 else h
    free = np.linalg.solve(np.eye(len(k)) - spread * h[None, :], spread)  # S': the scatter of the means without the factor
    mean = mu + free @ g if correct else mu
    std = np.sqrt(var + np.diagonal(free if correct else spread))
    shift = free @ g / std
    source, image = np.asarray(trace["lin_source"])[k], np.asarray(trace["lin_image"])[k]
    shape = (int(source.max()) + 1, int(np.max(trace["lin_image"])) + 1)
    out = {name: np.full(shape, np.nan) for name in ("mean", "std", "shift")}
    out["mean"][source, image], out["std"][source, image], out["shift"][source, image] = mean, std, shift
    out["n_states"] = len(means)
    return out
