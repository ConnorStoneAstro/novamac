"""
The files a run writes and the readers for them.

All products of a run live in one directory under one name prefix:

  {name}_chain{c}.h5      caskade state file for chain c. Saved state k is
                          the chain position at step trace["saved_step"][k]
                          (diffusion time trace["saved_t"][k]). Index 0 is
                          the starting point. Physical parameter values.
  {name}_trace.npz        per step: t, logdensity, loglik, logprior,
                          accept_prob, log_alpha, divergent, predictor_rms
                          (and the *_nuis versions for the non-scene
                          sub-step). Per chunk: step_size, scores
                          (hmc.SCORE_FIELDS), the Gibbs acceptance and
                          conditionals. Plus inv_mass0, the Jacobian
                          diagonal, block indices, the release / probe /
                          restart history and the settings. Rewritten after
                          every save.
  {name}_tweedie.npz      scene_hat (saved, chains, H, W): the Tweedie
                          estimate exp(x + sigma_t^2 score) of the scene at
                          every saved state, in the scene's flux units.
  {name}_timings.json     wall-clock seconds per stage.
  {name}_<figure>.pdf     the plots (novamac.plots).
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
    # A chain file written before the scene was stored as ln I (build_likelihood: I is now a pointer to logI) holds
    # I as the sampled parameter and no logI. caskade needs the file's graph, so the model takes that shape for the
    # load and gets its pointer back afterwards.
    scene = model.models.pixelated_batch_model.model.I
    old_layout = not _has_dataset(h5file, "pixelated_batch_model/model/I/logI/value")
    if old_layout:
        log_scene = scene.logI
        scene.unlink("logI")
        scene.to_dynamic(np.exp(np.asarray(log_scene.npvalue)))
    # caskade restores the valid range one bound at a time, which raises a
    # spurious "outside the valid range" warning for cyclic params like PA
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InvalidValueWarning)
            model.load_state(h5file, index=index)
        n_chains = chain_axis_length(h5file)
        for p in model.dynamic_params:
            v = p.value
            if v is not None and v.ndim >= 1 and v.shape[0] == n_chains and not (p.group == 1):
                p.value = v[chain]
    finally:
        if old_layout:
            import jax.numpy as jnp

            loaded = np.asarray(scene.npvalue)
            scene.valid = None
            scene.value = lambda p: jnp.exp(p.logI.value)
            scene.logI = log_scene
            log_scene.value = np.log(loaded)


def _has_dataset(h5, suffix) -> bool:
    """Whether the open file holds a dataset whose path ends with `suffix`."""
    found = []
    h5.visititems(lambda name, obj: found.append(name) or True if name.endswith(suffix) and isinstance(obj, h5py.Dataset) else None)
    return bool(found)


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


# Where the chain file keeps the PSF of each image: the sampled coordinates
# (psf.moffat_to_shape; caskade files a parameter under the first node that
# links it, so n, fwhm, e1 and e2 sit below one of the Moffat pointers) and
# the Moffat parameters the model renders, saved as evaluated pointers.
PSF_DATASETS = {"n": "/n/value", "fwhm": "/fwhm/value", "e1": "/e1/value", "e2": "/e2/value",
                "Rd": "_psf/Rd/value", "q": "_psf/q/value", "PA": "_psf/PA/value"}  # fmt: skip


def read_psf_history(h5, n_chains=None):
    """All saved states of the PSF parameters, {name: read_param_history}:
    the sampled n, fwhm, e1, e2 and the Moffat Rd, q, PA they give."""
    return {k: read_param_history(h5, suffix, n_chains) for k, suffix in PSF_DATASETS.items()}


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
    """Which saved states are posterior draws: those saved once every kernel
    was fixed (step >= draws_from_step; for an older trace, the t = 0 states)."""
    saved_step = np.asarray(trace["saved_step"])
    if "draws_from_step" in trace:
        return saved_step >= int(trace["draws_from_step"])
    return np.asarray(trace["saved_t"]) == 0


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

    At every chunk of the draw phase the linear Gibbs refresh stores, per
    chain, the likelihood's conditional Gaussian of each flux given the rest
    of the state (scene, alignment, PSF): forced photometry on the data minus
    that state's scene. The estimate is the mixture of those Gaussians over
    the states: the mean of their means, and the mean of their variances plus
    the scatter of their means, so the uncertainty of the scene is included.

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
    draws_from = int(trace["draws_from_step"]) if "draws_from_step" in trace else None
    in_draws = trace["chunk_step"][:n_chunks] >= draws_from if draws_from is not None else trace["chunk_t"][:n_chunks] == 0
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
