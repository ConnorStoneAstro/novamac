"""
Diagnostics that read a run's products (and the model) to say what went
wrong, for use at scale when a run misbehaves:

  describe_init(nm)   where the initial scene sits relative to the prior,
                      in the prior's own coordinate x = log I: the prior's
                      landmarks (sky pedestal, data_mean, sigma range), the
                      initial scene by percentile with the data's sky
                      statistics it came from, and the saved chain states by
                      percentile. A start whose sky sits e-folds above or
                      below the prior's pedestal is outside the prior's
                      distribution; the init settings are what to change.
  diagnose_stall(nm)  post-mortem for a run in which a chain's acceptance
                      collapsed, at the last saved states and on the
                      posterior at t = 0, the density the hold samples: the
                      acceptance and step sizes of the last chunks, the
                      target's values and gradient norms per chain, the
                      numerical resolution of the log density, single HMC
                      transitions over a step-size scan, and transitions
                      with one block frozen at a time (which block limits
                      the step size).
"""

import json
import warnings
from functools import partial

import caskade as ck
import h5py
import jax
import jax.numpy as jnp
import numpy as np

from . import _backend
from ._backend import DTYPE
from .build_prior import training_floor
from .hmc import make_log_parts, make_sigma_fn, make_target, sampler_sde
from .products import load_chain_state, num_saved_states, read_scene_history
from .sampler import calibrate_prior_offset
from .tether import hmc_transition
from .utils import log

PCT = [0.1, 1, 10, 50, 90, 99, 99.9]


def _fmt(x):
    return "  ".join(f"{v:7.2f}" for v in np.percentile(x, PCT))


def describe_init(nm):
    """See the module docstring. Returns the report lines (also logged)."""
    nm.prepare()
    lines = []
    out = lambda s: (lines.append(s), log(s))  # noqa: E731
    prior = nm.prior
    s = prior.transform.softening
    sde = prior.config["sde"]
    factor = nm.prior_scene_factor
    floor, pedestal, sky_njy = training_floor(prior)
    out(f"prior: softening s = {s:g} nJy/prior px, training sky floor {floor:.3g}, pedestal {pedestal:.3g}: "
        f"zero flux at {sky_njy:.3g} nJy/prior px = log I {np.log(sky_njy):.3f}, "
        f"data_mean = {sde.get('data_mean')}, data_std = {sde.get('data_std')}, sigma in [{sde['sigma_min']:.4g}, {sde['sigma_max']:.4g}]")
    out(f"units: 1 data unit = {nm.njy_per_count:.4g} nJy (ZP {nm.zeropoint:g}); scale = {nm.scene_scale0:.4g}; prior scene factor {factor:g}"
        + (f" (the prior's landmarks above are {np.log(factor):.3f} higher in log I than the scene units below)" if factor != 1 else ""))
    for line in nm.init_info["report"]:
        out(line)
    out(f"data pixel {nm.data_pixel_scale:.4f} arcsec, scene pixel {nm.scene_pixel_scale:.4f} arcsec ({nm.data_pixel_scale / nm.scene_pixel_scale:.2f}x upsampling)")
    init_I = nm.likelihood_args["pix_init"] / nm.scene_scale0  # prior units after the transform
    head = "  ".join(f"{p:>7g}" for p in PCT)
    out(f"percentiles of log I, columns: {head}")
    out(f"  initial scene (transformed)   {_fmt(np.log(init_I))}")
    raw = nm.init_info["raw"]
    pos = raw[raw > 0]
    if pos.size:
        out(f"  raw init > 0 ({pos.size}/{raw.size} px), as data units/arcsec^2 -> log nJy/prior px: {_fmt(np.log(pos / nm.scene_scale0))}")
    data, mask = nm.data, nm.mask
    edge = np.ones(data.shape[-2:], bool)
    edge[4:-4, 4:-4] = False
    sky_level = np.array([np.median(d[edge & ~m]) if (edge & ~m).any() else np.nan for d, m in zip(data, mask)])
    sky_rms = np.array([1.4826 * np.median(np.abs(d[edge & ~m] - lv)) if (edge & ~m).any() else np.nan for d, m, lv in zip(data, mask, sky_level)])
    out(f"cutouts: median of the outer 4-px border per image: median {np.nanmedian(sky_level):.4g}, range [{np.nanmin(sky_level):.4g}, {np.nanmax(sky_level):.4g}] (data units/px); "
        f"robust rms {np.nanmedian(sky_rms):.4g}; initial sky (per arcsec^2) median {np.median(nm.sky):.4g}, range [{nm.sky.min():.4g}, {nm.sky.max():.4g}]")
    out(f"  the sky level per data pixel, as log nJy/prior px, would be "
        f"{np.log(max(np.nanmedian(sky_level), 1e-30) / nm.data_pixel_scale**2 / nm.scene_scale0):.2f}")
    if not nm.files.exists():
        out("no run products yet (the chain states are reported once a run exists)")
        return lines
    trace = nm.load_trace()
    C = int(trace["num_chains"])
    with h5py.File(nm.files.chains, "r") as h5:
        n = num_saved_states(h5)
        all_scenes = read_scene_history(h5)  # (saved, chains, H, W)
    for c in range(C):
        scenes = all_scenes[:, c]
        for k in sorted({0, 1, n // 2, n - 1}):
            if k < n:
                out(f"  chain {c} saved state {k:2d} (t={float(trace['saved_t'][k]):.3f}) {_fmt(np.log(np.clip(scenes[k], 1e-30, None)))}")
        frac_dark = float(np.mean(np.log(np.clip(scenes[-1], 1e-30, None)) < np.log(sky_njy / factor) - 3))
        out(f"  chain {c}: fraction of final pixels more than 3 e-folds below the prior's sky level: {frac_dark:.3%}")
    return lines


def diagnose_stall(nm, n_last=4):
    """
    See the module docstring. Returns the report lines (also logged).

    Everything is evaluated on the posterior at t = 0, log L(x) + log p_0(x),
    at the last saved state of every chain. That is the density the hold
    samples, so for a stall in the hold the report describes the chain's own
    target. The tether phase samples a different density at every level (x
    tied to z, a softened likelihood), which is not rebuilt here: for a stall
    there the first table, read from the trace, is what describes the run,
    and the rest says whether the posterior at the scenes the chains reached
    is itself well behaved.

    The transitions of parts 3 and 4 are the sampler's own HMC transition
    (tether.hmc_transition) on that posterior, with the hold's inverse mass
    (the trace's inv_mass0 plus mass_sigma_fraction x sigma_min^2 on the
    scene), the step sizes of the last chunk and the run's numbers of
    leapfrog steps, the scene and the non-scene coordinates moved separately as in the hold.
    They leave out the hold's reflecting walls, so a chain pressed against a
    wall is not reproduced. A coordinate the sampler keeps fixed inside a
    free block has no force (that is why it is fixed) and adds nothing to
    the energy error.
    """
    lines = []
    out = lambda s: (lines.append(s), log(s))  # noqa: E731
    fmt = lambda a, precision=3: np.array2string(np.asarray(a), precision=precision, max_line_width=100000)  # noqa: E731
    trace = nm.load_trace()
    ends = trace["chunk_step"][trace["chunk_step"] <= int(trace["steps_done"])].astype(int)
    n_chunks = len(ends)
    if n_chunks == 0:
        out("no steps recorded yet, nothing to diagnose")
        return lines
    starts = np.concatenate([[0], ends[:-1]])
    hold_start = int(trace["anneal_steps"])  # the trace's name for the length of the tether phase
    C = int(trace["num_chains"])
    blocks = {"scene": trace["scene_idx"], **{str(name): trace[f"block_idx_{name}"] for name in trace["block_names"]}}
    inv_mass0 = trace["inv_mass0"].astype(np.float64)

    # 1. acceptance and step sizes over the last chunks, from the trace
    out("acceptance, median log acceptance ratio and step size per chain over the last chunks, "
        "for the scene transition (x and z together in the tether phase) and the non-scene one")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a chain without a free non-scene coordinate has only nan there
        for ci in range(max(n_chunks - n_last, 0), n_chunks):
            s0, s1 = int(starts[ci]), int(ends[ci])
            out(f"step {s1} [{'tether' if s1 <= hold_start else 'hold'}], t={float(trace['chunk_t'][ci]):.4f}")
            for label, suffix in (("scene", ""), ("non-scene", "_nuis")):
                acc = np.nanmean(trace["accept_prob" + suffix][s0:s1], axis=0)
                la = np.nanmedian(trace["log_alpha" + suffix][s0:s1], axis=0)
                out(f"  {label:9s} acceptance {fmt(acc)}; log alpha {fmt(la)}; step size {fmt(trace['step_size' + suffix][ci], 4)}")
    out("inv_mass0 block medians: " + "  ".join(f"{k} {np.median(inv_mass0[idx]):.3g}" for k, idx in blocks.items() if len(idx)))
    n_bad = int(np.sum(inv_mass0 <= 0)) + int(np.sum(~np.isfinite(inv_mass0)))
    out(f"inv_mass0: {n_bad} coordinates are zero / non-finite, smallest positive {np.min(inv_mass0[inv_mass0 > 0]):.3g}")

    # 2. the posterior at t = 0 at the last saved state of every chain
    model = nm.build_model()
    with ck.ValidContext(model):
        x_init, group1 = model.get_values()
    group1 = jnp.asarray(group1, DTYPE)
    # the prior's per-pixel energy offset, installed as the sampler installs it and before the prior is first traced
    # (without it the log density is ~1e7 and float32 resolves differences only to ~1)
    if "prior_offset_value" in trace:
        pix = model.models.pixelated_batch_model.model
        calibrate_prior_offset(model, np.asarray(x_init)[trace["scene_idx"]].reshape(pix.I.shape), jax.random.key(123), len(trace["prior_offset_sigma"]))
        out("prior energy offset installed (as in the sampler)")
    log_lik, log_prior, _ = make_log_parts(model, group1)
    target = make_target(partial(log_lik, pair=True), partial(log_prior, pair=True))  # double-float totals, as the sampler's kernels take them
    t0 = jnp.zeros((), DTYPE)
    finals = []
    with h5py.File(nm.files.chains, "r") as h5:
        for c in range(C):
            load_chain_state(model, h5, -1, c)
            with ck.ValidContext(model):
                x, _ = model.get_values()
            finals.append(jnp.asarray(x, DTYPE))
    finals = jnp.stack(finals)
    ll, lp, gl, gp = (np.asarray(v, dtype=np.float64) for v in jax.jit(jax.vmap(lambda y: target.parts(y, t0)))(finals))
    out(f"the posterior at t = 0 at the last saved state (step {int(trace['saved_step'][-1])}) of every chain")
    out(f"{'chain':>5} {'log L':>14} {'log prior':>14} {'|grad L|':>10} {'|grad p|':>10} {'|grad p| scene':>14} {'finite':>7}")
    for c in range(C):
        finite = bool(np.isfinite(ll[c]) & np.isfinite(lp[c]) & np.all(np.isfinite(gl[c])) & np.all(np.isfinite(gp[c])))
        out(f"{c:5d} {ll[c]:14.6g} {lp[c]:14.6g} {np.linalg.norm(gl[c]):10.3g} {np.linalg.norm(gp[c]):10.3g} {np.linalg.norm(gp[c][trace['scene_idx']]):14.3g} {str(finite):>7}")

    # 2b. numerical resolution of the log density, at the chain that accepted least in the last chunk
    worst = int(np.nanargmin(np.nanmean(trace["accept_prob"][starts[-1] : ends[-1]], axis=0)))
    x = finals[worst]
    value_and_grad = jax.jit(lambda y: target.value_and_grad(y, t0))
    full = lambda pair: float(pair[0]) + float(pair[1])  # noqa: E731  (a double-float total, in float64)
    (lp_a, _), g_full = value_and_grad(x)
    (lp_b, _), _ = value_and_grad(x + 0.0)
    lp_a, lp_b = full(lp_a), full(lp_b)
    out(f"log density resolution at the last state of chain {worst} (the Metropolis test needs ~0.01); "
        f"matmul precision = {_backend.MATMUL_PRECISION}, backend = {jax.default_backend()}:")
    out(f"  same state evaluated twice: {lp_a:.6f} vs {lp_b:.6f} (difference {lp_b - lp_a:.3g}; nonzero = the terms themselves differ between two evaluations on this device)")
    for name in ("scene", "alignment", "psf", "ps_center"):
        if name not in blocks or len(blocks[name]) == 0:
            continue
        i = int(np.asarray(blocks[name])[0])
        for d in (1e-2, 1e-3, 1e-4):
            meas = full(value_and_grad(x.at[i].add(d))[0][0]) - lp_a
            out(f"  {name:10s} coord {i}: shift {d:g} -> measured change {meas:+.5f}, gradient predicts {float(g_full[i]) * d:+.5f}")
    la_hold = trace["log_alpha"][hold_start : int(trace["steps_done"])]
    la_hold = la_hold[np.isfinite(la_hold)]
    if la_hold.size:
        out(f"  hold log alpha: percentiles 5/25/50/75/95 = {np.round(np.percentile(la_hold, [5, 25, 50, 75, 95]), 3)}; "
            f"fraction with |log alpha| < 0.01: {np.mean(np.abs(la_hold) < 0.01):.3f}; fraction exactly 0: {np.mean(la_hold == 0):.3f}")

    # 3. single transitions from the last states over a step-size scan
    settings = json.loads(str(trace["settings"]))  # the run's own, whatever nm was built with
    # the hold's inverse mass: the trace's, plus mass_sigma_fraction x sigma_min^2 on the scene coordinates
    inv_mass_hold = inv_mass0.copy()
    inv_mass_hold[np.asarray(blocks["scene"], dtype=int)] += float(settings["mass_sigma_fraction"]) * float(make_sigma_fn(sampler_sde(model))(0.0)) ** 2
    im0 = jnp.asarray(inv_mass_hold, DTYPE)
    n_tries, key, transitions = 4, jax.random.key(0), {}

    def log_alpha(n_leap, eps, active):
        """Per chain, the median over n_tries momentum draws of the log Metropolis ratio of one transition."""
        nonlocal key
        if n_leap not in transitions:
            transitions[n_leap] = jax.jit(jax.vmap(
                lambda k, y, e, a: hmc_transition(k, y, e, im0, a, n_leap, lambda q: target.value_and_grad(q, t0))[4],
                in_axes=(0, 0, 0, None),
            ))  # fmt: skip
        tries = []
        for _ in range(n_tries):
            key, k = jax.random.split(key)
            tries.append(np.asarray(transitions[n_leap](jax.random.split(k, C), finals, jnp.asarray(eps, DTYPE), jnp.asarray(active, DTYPE))))
        return np.median(tries, axis=0)

    def mask_of(names):
        active = np.zeros(len(inv_mass0))
        for name in names:
            active[np.asarray(blocks[name], dtype=int)] = 1.0
        return active

    free = [str(name) for name, step in zip(trace["block_names"], trace["block_release_step"]) if step >= 0]
    moves = [("scene", ["scene"], int(settings["num_integration_steps"]), np.asarray(trace["step_size"][n_chunks - 1], dtype=np.float64)),
             ("non-scene", free, int(settings["nuisance_integration_steps"]), np.asarray(trace["step_size_nuis"][n_chunks - 1], dtype=np.float64))]  # fmt: skip
    moves = [m for m in moves if m[1] and np.all(np.isfinite(m[3]))]
    out(f"single HMC transitions from the last states at the last chunk's step sizes: median log acceptance ratio per chain over {n_tries} momentum draws")
    out("  if a 10x or 100x smaller step size recovers acceptance the target just got stiffer; if nothing does, the target itself is broken")
    for label, names, n_leap, eps in moves:
        for scale in (10.0, 1.0, 0.1, 0.01, 0.001):
            out(f"  {label:9s} move ({n_leap} leapfrog steps), step size x{scale:<5g}: log alpha {fmt(log_alpha(n_leap, eps * scale, mask_of(names)), 2)}")

    # 4. which block limits the non-scene step size? transitions with one block frozen at a time
    if len(free) > 1 and moves and moves[-1][0] == "non-scene":
        _, _, n_leap, eps = moves[-1]
        out("non-scene transitions with one block frozen at a time, step size x1 / x10:")
        out("  a block whose freezing lets a 10x larger step be accepted is the one limiting the step size")
        for frozen in ["none"] + free:
            active = mask_of([name for name in free if name != frozen])
            out(f"  frozen {frozen:11s}: log alpha x1 {fmt(log_alpha(n_leap, eps, active), 2)}, x10 {fmt(log_alpha(n_leap, 10.0 * eps, active), 2)}")
    return lines
