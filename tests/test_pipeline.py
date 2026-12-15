"""
The package end to end on the synthetic fixtures, and the pieces of the
model the sampler is assembled from.

One run goes through every stage of Novamac.sample (the setup calibrations,
the self-paced tether phase, the block releases, the non-scene HMC, the
linear refresh, the hold with its adaptation and its draws), then every
plot and both diagnostics, with the products checked for their layout and
for finite values. It is not a statistical test: the prior is random
weights. Its time goes to the jit compiles.

The other tests build the model only: the prior's time remapping, the
likelihood wrappers that differentiate with respect to one part of the
parameter vector, the sky prior, and the likelihood-only flux moments.
"""

import json

import caskade as ck
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import FAST_SETTINGS
from novamac import Novamac
from novamac._backend import DTYPE
from novamac.hmc import block_indices, make_log_parts, make_nuisance_log_lik, make_scene_log_lik, make_sigma_fn, sampler_sde, settled_step_size
from novamac.products import (
    RunFiles,
    collect_fluxes,
    draw_states,
    likelihood_flux_moments,
    load_chain_state,
    num_saved_states,
    read_param_history,
    read_scene_history,
)
from novamac.sampler import linear_coordinates, prior_precision

# the figures of plot_all (plots.py), all pdf; the two core_pix images are png
FIGURES = (
    "sample_progress", "sample_scene", "sample_tweedie", "sample_fluxes", "sample_flux_trace",
    "sample_alignment_trace", "sample_nuisance_trace", "fit_fluxes", "fit_target_shifts",
    "residual_histogram", "target", "fit_model", "fit_residual", "fit_psf",
)  # fmt: skip

# what a run records in its trace file (products.py), besides one block_idx_<name> per parameter block
TRACE_KEYS = (
    "name", "sampler", "settings", "num_chains", "chunk_steps", "hold_steps", "steps_done", "draws_from_step", "t_start", "prior_t_min",
    "warmup_steps", "anneal_steps", "plateau_step", "plateau_steps", "plateau_t", "tether_rho", "tether_tie_width", "tether_mean_shift",
    "t", "logdensity", "loglik", "logprior", "logtie", "accept_prob", "log_alpha", "divergent", "accept_prob_nuis", "log_alpha_nuis",
    "divergent_nuis", "chunk_step", "chunk_t", "chunk_level", "step_size", "step_size_nuis", "chunk_logdensity", "chunk_loglik", "scores",
    "score_fields", "gibbs_accept", "cond_mean", "cond_cov", "lin_idx", "lin_image", "lin_source", "lin_is_log", "saved_step", "saved_t",
    "saved_level", "scene_idx", "scene_shape", "block_names", "block_t_release", "block_release_step", "block_release_t", "inv_mass0",
    "inv_mass0_setup", "gauss_newton_curvature", "jj_diag", "jj_diag_setup", "mass_refresh_step", "prior_offset_sigma",
    "prior_offset_value", "pace_step", "pace_chain", "pace_from", "pace_to", "pace_reason", "chain_low_sigma", "chain_clipped",
    "pace_let_through",
)  # fmt: skip


def _check_schedule(nm, trace, s):
    """The two phases: a tether phase whose length the chains set themselves,
    then exactly hold_steps of the hold. Returns (tether steps, total steps)."""
    n, C, n_levels = s["chunk_steps"], s["num_chains"], s["tether_levels"]
    tether, total = int(trace["anneal_steps"]), int(trace["steps_done"])
    # a chain needs a full pacing window at a level before it can leave it, and no level lasts longer than its cap
    assert tether % n == 0 and n_levels * s["tether_pace_blocks"] * n <= tether <= n_levels * s["tether_cycles"]
    assert total == tether + s["hold_steps"] and int(trace["hold_steps"]) == s["hold_steps"]
    assert nm.phase_of(tether) == "tether" and nm.phase_of(tether + 1) == "hold"
    n_tether, n_chunks = tether // n, total // n
    assert np.array_equal(trace["chunk_step"], n * np.arange(1, n_chunks + 1))

    # the part of the schedule the chains did not need is not in the trace
    assert trace["t"].shape == (total,)
    for k in ("logdensity", "loglik", "logprior", "logtie", "accept_prob", "log_alpha", "accept_prob_nuis", "log_alpha_nuis", "divergent", "divergent_nuis"):
        assert trace[k].shape == (total, C), k
    for k in ("chunk_t", "chunk_level", "step_size", "step_size_nuis", "chunk_logdensity", "chunk_loglik", "scores", "gibbs_accept", "cond_mean", "cond_cov"):
        assert len(trace[k]) == n_chunks, k
    for k in ("logdensity", "loglik", "logprior", "accept_prob", "chunk_logdensity", "chunk_loglik", "step_size"):
        assert np.all(np.isfinite(trace[k])), k
    # t follows the median chain down the ladder and is 0 in the hold; the tie exists in the tether phase only
    assert np.all(trace["t"][:tether] > 0) and np.all(np.diff(trace["t"][:tether]) <= 0) and np.all(trace["t"][tether:] == 0)
    assert np.all(np.isfinite(trace["logtie"][:tether])) and np.all(np.isnan(trace["logtie"][tether:]))
    # the scores describe the posterior at t = 0: recorded in the hold only
    assert np.all(np.isnan(trace["scores"][:n_tether])) and np.all(np.isfinite(trace["scores"][n_tether:]))

    # the ladder
    rho = np.asarray(trace["tether_rho"])
    np.testing.assert_allclose(rho, np.geomspace(s["tether_rho_start"], s["tether_rho_end"], n_levels), rtol=1e-6)
    sigma = make_sigma_fn(sampler_sde(nm.build_model()))
    np.testing.assert_allclose(sigma(np.asarray(trace["plateau_t"])), rho, rtol=1e-5)
    assert float(trace["t_start"]) == pytest.approx(float(trace["plateau_t"][0]))
    width, shift = np.asarray(trace["tether_tie_width"]), np.asarray(trace["tether_mean_shift"])
    assert width.shape == shift.shape == (n_levels,) and np.all((0 < width) & (width < rho)) and np.all(np.isfinite(shift)) and np.all(shift >= 0)

    # every chain starts at the first level, only ever goes down, and is at the last one when the tether phase ends
    levels = np.asarray(trace["chunk_level"])
    assert levels.shape == (n_chunks, C) and np.all(levels[0] == 0) and np.all(np.diff(levels[:n_tether], axis=0) >= 0)
    assert np.all(levels[n_tether - 1] == n_levels - 1) and np.all(levels[n_tether:] == -1)
    # ... one level at a time: every chain leaves every level once, and the last one to finish ends the phase
    chain, frm, to = (np.asarray(trace[k], dtype=int) for k in ("pace_chain", "pace_from", "pace_to"))
    assert np.all(to == frm + 1) and len(trace["pace_reason"]) == len(chain) == C * n_levels
    for c in range(C):
        assert sorted(frm[chain == c]) == list(range(n_levels)), f"chain {c}"
    assert int(np.max(trace["pace_step"])) == tether
    # the levels as the median chain went through them
    starts = np.asarray(trace["plateau_step"], dtype=int)
    assert starts[0] == 0 and np.all(np.diff(starts) >= 0) and int(np.sum(trace["plateau_steps"])) == tether
    # the marks of the end of the run: one value per chain
    assert np.shape(trace["chain_low_sigma"]) == np.shape(trace["pace_let_through"]) == (C,)
    assert np.array_equal(trace["chain_clipped"], np.asarray(trace["chain_low_sigma"]) < -nm.tether_pace_sigma)
    return tether, total


def _check_products(nm, trace, s, tether, total):
    """The files of a run (products.py): the trace, the chain file, the
    Tweedie estimates, the tether's z and the timings."""
    C, every = s["num_chains"], s["save_every"]
    files = nm.files
    assert files.trace.exists() and files.chains.exists() and files.tweedie.exists() and files.timings.exists()
    saved_step = np.asarray(trace["saved_step"], dtype=int)
    n_saved = len(saved_step)
    assert np.array_equal(saved_step, np.arange(0, total + 1, every))  # the starting point, then every save_every steps
    saved_level = np.asarray(trace["saved_level"])
    assert saved_level.shape == (n_saved, C) and np.all(saved_level[0] == 0)
    assert np.all(saved_level[saved_step > tether] == s["tether_levels"])  # the hold's states carry the number of levels

    on_disk = files.load_trace()
    missing = (set(TRACE_KEYS) | {f"block_idx_{name}" for name in on_disk["block_names"]}) - set(on_disk)
    assert not missing, f"not in the trace file: {sorted(missing)}"
    assert str(on_disk["sampler"]) == "tether" and int(on_disk["num_chains"]) == C and int(on_disk["steps_done"]) == total
    assert json.loads(str(on_disk["settings"]))["tether_levels"] == s["tether_levels"]
    assert len(on_disk["prior_offset_value"]) == len(on_disk["prior_offset_sigma"]) == s["prior_offset_sigmas"]
    assert np.array_equal(on_disk["saved_step"], saved_step) and np.array_equal(on_disk["chunk_step"], trace["chunk_step"])

    fluxes = collect_fluxes(files, C)
    assert fluxes.shape == (C, n_saved, nm.n_sources, nm.n_images) and np.all(np.isfinite(fluxes))
    assert np.load(files.tweedie)["scene_hat"].shape == (n_saved, C) + nm.scene_shape
    z = np.load(files.path("tether_z.npz"))["z"]  # z is saved through the tether phase, the starting point included
    assert z.shape == (1 + tether // every, C) + nm.scene_shape and np.all(np.isfinite(z))
    assert files.load_timings()

    # The chain file holds every saved state of every chain, the chains as the batch axis of the sampled
    # parameters; a chain's state loads into a single-state model; the sampler leaves the model single-state.
    model = nm.build_model()
    with ck.ValidContext(model):
        x, group1 = model.get_values()
    assert np.ndim(x) == 1, "the model is single-state after sample()"
    with h5py.File(files.chains, "r") as h5:
        assert num_saved_states(h5) == n_saved
        scenes = read_scene_history(h5)
        assert scenes.shape == (n_saved, C) + nm.scene_shape and np.all(np.isfinite(scenes))
        assert not np.allclose(scenes[-1, 0], scenes[-1, 1]), "chains differ"
        flux = read_param_history(h5, "ps_batch_model_0/model/flux/value", C)
        assert flux.shape == (n_saved, C, nm.n_images)
        # a static parameter is repeated over the chain axis on request
        assert read_param_history(h5, "template_indicator/value").shape == (n_saved, nm.n_images)
        assert read_param_history(h5, "template_indicator/value", C).shape == (n_saved, C, nm.n_images)
        # the scene is stored as ln I, with I a pointer to it; the file holds both
        np.testing.assert_allclose(read_param_history(h5, "pixelated_batch_model/model/I/logI/value"), np.log(scenes), rtol=1e-5, atol=1e-5)
        # a chain's saved state loads into a single-state model with those values
        load_chain_state(model, h5, -1, 1)
        scene = model.models.pixelated_batch_model.model.I
        assert scene.pointer and scene.logI.dynamic
        np.testing.assert_allclose(np.asarray(scene.value), scenes[-1, 1], rtol=1e-6)
        np.testing.assert_allclose(np.asarray(model.models.ps_batch_model_0.model.flux.value), flux[-1, 1], rtol=1e-6)
        # the point source never leaves its walls
        center = read_param_history(h5, "ps_batch_model_0/model/center/value", C)
    assert np.all(np.abs(center - nm.ps_center[0]) <= nm.ps_position_range * (1 + 1e-5))
    with ck.ValidContext(model):
        x1, _ = model.get_values()
        model.set_values((jnp.asarray(x1, DTYPE), jnp.asarray(group1, DTYPE)))  # a flat single-state set_values still works
    assert np.ndim(x1) == 1


def _check_blocks_and_masses(trace, s, tether):
    """Which blocks move from when, and the mass matrix refreshes."""
    names = [str(name) for name in trace["block_names"]]
    step = dict(zip(names, np.asarray(trace["block_release_step"], dtype=int)))
    t_at = dict(zip(names, np.asarray(trace["block_release_t"], dtype=float)))
    for name in ("sky", "alignment", "ps_flux", "ps_center"):  # free from the start
        assert step[name] == 0 and t_at[name] == pytest.approx(float(trace["t_start"])), name
    assert step["scene_scale"] == -1 and np.isnan(t_at["scene_scale"])  # stays at the unit conversion (freeze_scene_scale)
    # the PSF waits for the first chain to reach a level at or below its release time, or for the hold
    level_t = np.asarray(trace["plateau_t"], dtype=float)
    reached = level_t[level_t <= s["release_t"]["psf"]]
    if len(reached):
        assert 0 < step["psf"] < tether and t_at["psf"] == pytest.approx(reached[0])
    else:
        assert step["psf"] == tether and t_at["psf"] == 0.0
    # the non-scene HMC ran through both phases (the blocks free from the start), per chain and step
    assert np.all(np.isfinite(trace["accept_prob_nuis"])) and np.all(np.isfinite(trace["step_size_nuis"]))
    # the linear refresh of the sky levels and fluxes ran in every chunk
    accept = np.asarray(trace["gibbs_accept"])
    assert np.all((0 <= accept) & (accept <= 1)) and np.any(accept > 0) and np.all(np.isfinite(trace["cond_mean"]))
    assert np.all(np.asarray(trace["lin_source"])[np.asarray(trace["lin_is_log"])] >= 0)  # the fluxes are the log coordinates
    # the Jacobian terms and the scene mass are recomputed when the first chain reaches each further level and at the hold start
    refreshed = np.asarray(trace["mass_refresh_step"], dtype=int)
    assert len(refreshed) == s["tether_levels"] and np.all(np.diff(refreshed) > 0) and refreshed[-1] == tether
    assert not np.array_equal(trace["jj_diag"], trace["jj_diag_setup"])
    assert np.all(np.isfinite(trace["inv_mass0"])) and np.all(trace["inv_mass0"] > 0)
    scene_idx = np.asarray(trace["scene_idx"])
    assert not np.array_equal(trace["inv_mass0"][scene_idx], trace["inv_mass0_setup"][scene_idx])


def _check_draw_phase(nm, trace, s, tether, total):
    """The step sizes adapt for hold_adapt_chunks chunks of the hold and are
    then fixed, per chain, at the median of the step sizes that reached the
    target acceptance over the last hold_settle_chunks of them
    (hmc.settled_step_size), not at the last adapted value."""
    n = s["chunk_steps"]
    draws_from = int(trace["draws_from_step"])
    assert draws_from == min(total, tether + s["hold_adapt_chunks"] * n)
    assert int(draw_states(trace).sum()) == (total - draws_from) // s["save_every"] + 1
    chunk_step = np.asarray(trace["chunk_step"], dtype=int)
    # (the chunk ending at draws_from still ran with the adapted step; the settled one applies from the next)
    drawing = chunk_step > draws_from
    assert drawing.sum() == (total - draws_from) // n > 0
    window = np.where((chunk_step > tether) & (chunk_step <= draws_from))[0][-s["hold_settle_chunks"] :]
    for size, acc in (("step_size", "accept_prob"), ("step_size_nuis", "accept_prob_nuis")):
        assert np.all(trace[size][drawing] == trace[size][-1]), size
        acceptance = np.array([trace[acc][e - n : e].mean(axis=0) for e in chunk_step[window]])
        settled = settled_step_size(trace[size][window], acceptance, trace[size][window[-1]], nm.target_acceptance, nm.acceptance_tol)
        np.testing.assert_allclose(trace[size][-1], settled, rtol=1e-6, err_msg=size)


def test_posterior_run_plots_and_diagnostics(tmp_path, prior_dir, synthetic):
    inputs, _ = synthetic
    s = FAST_SETTINGS
    nm = Novamac(prior=prior_dir, out_dir=tmp_path / "out", name="syn_g", **s, **inputs)
    trace = nm.sample()
    assert trace is nm.trace
    tether, total = _check_schedule(nm, trace, s)
    _check_products(nm, trace, s, tether, total)
    _check_blocks_and_masses(trace, s, tether)
    _check_draw_phase(nm, trace, s, tether, total)

    # the likelihood-only fluxes: one per transient epoch, nan on the templates
    like = nm.likelihood_fluxes()
    sn = ~np.asarray(nm.is_template, dtype=bool)
    assert like["mean"].shape == like["std"].shape == (nm.n_sources, nm.n_images)
    assert np.all(np.isfinite(like["mean"][:, sn])) and np.all(like["std"][:, sn] > 0) and np.all(np.isnan(like["mean"][:, ~sn]))
    assert np.all(like["shift"][:, sn] <= 0) and like["n_states"] > 0

    paths = nm.plot_all(raise_errors=True)
    assert len(paths) > 0 and all(path.exists() and path.stat().st_size > 0 for path in paths)
    for what in FIGURES:
        assert nm.files.figure(what).exists(), f"{what} written"
    for scale in ("linear", "log"):
        assert nm.files.figure(f"core_pix_{scale}", "png").exists()

    # the reports are lines of text; what they say is for a reader
    for lines in (nm.describe_init(), nm.diagnose_stall(n_last=2)):
        assert len(lines) > 0 and all(isinstance(line, str) for line in lines)

    # a second process would construct the same Novamac and plot from the products
    again = Novamac(prior=prior_dir, out_dir=tmp_path / "out", name="syn_g", **s, **inputs)
    assert again.files.exists() and again.files.num_chains() == s["num_chains"]
    assert again.plot_progress().exists()
    assert RunFiles(tmp_path / "out", "syn_g").trace == nm.files.trace


def test_posterior_run_with_the_basis_psf(tmp_path, prior_dir):
    """The same run with the basis PSF in place of the Moffat: the PSF block
    is the coefficients, frozen at the projection of the supplied PSF images
    until its release, then sampled and saved, and the plots are written."""
    from novamac.products import read_psf_history
    from novamac.testing import make_psf_basis, make_synthetic_inputs

    inputs, truth = make_synthetic_inputs(n_template=3, n_sn=2, psf_basis=make_psf_basis())
    s = dict(FAST_SETTINGS, prior_widths={"wcs": None, "psf_basis": 0.01})
    nm = Novamac(prior=prior_dir, out_dir=tmp_path / "out", name="syn_basis", **s, **inputs)
    trace = nm.sample()
    tether, total = _check_schedule(nm, trace, s)
    _check_products(nm, trace, s, tether, total)
    _check_blocks_and_masses(trace, s, tether)
    with h5py.File(nm.files.chains, "r") as h5:
        coef = read_psf_history(h5, s["num_chains"])["coef"]
    assert coef.shape[1:] == (s["num_chains"],) + truth["psf_coef"].shape and np.all(np.isfinite(coef))
    assert np.allclose(coef[0], nm.psf_coef, atol=1e-6)  # the first saved state is above the release level
    assert np.abs(coef[-1] - coef[0]).max() > 1e-5  # released and moved
    paths = nm.plot_all(raise_errors=True)
    assert all(path.exists() and path.stat().st_size > 0 for path in paths)
    for what in ("fit_psf", "sample_nuisance_trace"):
        assert nm.files.figure(what).exists(), f"{what} written"


def test_unknown_setting_is_refused(prior_dir, synthetic):
    inputs, _ = synthetic
    assert set(FAST_SETTINGS) - {"verbose"} <= set(Novamac.setting_names())
    with pytest.raises(TypeError, match="unknown settings"):
        Novamac(prior=prior_dir, name="syn_g", **dict(FAST_SETTINGS, not_a_setting=1), **inputs)


def test_prior_t_min_remaps_the_prior_time(tmp_path, prior_dir, synthetic):
    """prior_t_min: the model's log prior at t is the plain model's at
    t_a = prior_t_min + (1 - prior_t_min) t, and the sampler's schedule
    (model.meta.prior_sde) has sigma_min = sigma(prior_t_min)."""
    inputs, _ = synthetic
    models = {}
    for t_min in (0.0, 0.1):
        nm = Novamac(prior=prior_dir, out_dir=tmp_path / f"out{t_min}", name="syn_g", **dict(FAST_SETTINGS, prior_t_min=t_min), **inputs)
        models[t_min] = nm.build_model()
    plain, floor = models[0.0], models[0.1]
    host = plain.meta.host_prior.sde
    assert sampler_sde(plain).sigma_min == pytest.approx(host.sigma_min)
    assert sampler_sde(floor).sigma_min == pytest.approx(float(host.sigma(0.1)))
    assert sampler_sde(floor).sigma_max == pytest.approx(host.sigma_max)
    for t in (0.0, 0.5, 1.0):
        assert float(sampler_sde(floor).sigma(t)) == pytest.approx(float(host.sigma(0.1 + 0.9 * t)), rel=1e-6)
    with ck.ValidContext(plain):
        x0, group1 = plain.get_values()
    x, group1 = jnp.asarray(x0, DTYPE), jnp.asarray(group1, DTYPE)
    _, lp_plain, _ = make_log_parts(plain, group1)
    _, lp_floor, _ = make_log_parts(floor, group1)
    for t in (0.0, 0.5, 1.0):
        assert float(lp_floor(x, t)) == pytest.approx(float(lp_plain(x, 0.1 + 0.9 * t)), rel=1e-5)
    with pytest.raises(ValueError, match="prior_t_min"):
        Novamac(prior=prior_dir, out_dir=tmp_path / "bad", name="syn_g", **dict(FAST_SETTINGS, prior_t_min=1.0), **inputs).build_model()


def test_nuisance_log_lik_matches_the_masked_full_gradient(tmp_path, prior_dir, synthetic):
    """make_nuisance_log_lik: same likelihood value as log_lik, its gradient
    with respect to the non-scene coordinates equals the full gradient's
    non-scene entries, and the model's parameter groups are restored."""
    inputs, _ = synthetic
    nm = Novamac(prior=prior_dir, out_dir=tmp_path / "out", name="syn_g", **FAST_SETTINGS, **inputs)
    model = nm.build_model()
    with ck.ValidContext(model):
        x0, group1 = model.get_values()
    x = jnp.asarray(x0, DTYPE)
    group1 = jnp.asarray(group1, DTYPE)
    pix = model.models.pixelated_batch_model.model
    scene_idx = block_indices(model, [pix.I.logI])
    nuis_idx = np.setdiff1d(np.arange(x.shape[0]), scene_idx)
    log_lik, _, _ = make_log_parts(model, group1)
    log_lik_nuis = make_nuisance_log_lik(model, group1, pix.I.logI)
    ev = jnp.zeros(())
    v_full, g_full = jax.value_and_grad(log_lik)(x, ev)
    vg = jax.jit(jax.value_and_grad(lambda y_n, scene: log_lik_nuis(y_n, scene, ev)))
    v_n, g_n = vg(x[nuis_idx], x[scene_idx])
    assert float(v_n) == pytest.approx(float(v_full), rel=1e-6)
    np.testing.assert_allclose(np.asarray(g_n), np.asarray(g_full)[nuis_idx], rtol=1e-5, atol=1e-6 * float(jnp.abs(g_full).max()))
    assert pix.I.logI.group == 0 and model.dynamic_param_groups == (0, 1)
    assert float(log_lik(x + 0.01, ev)) == pytest.approx(float(jax.value_and_grad(log_lik)(x + 0.01, ev)[0]))


def test_scene_log_lik_matches_the_masked_full_gradient(tmp_path, prior_dir, synthetic):
    """make_scene_log_lik: same likelihood value as log_lik, its gradient with
    respect to the scene equals the full gradient's scene entries, and the
    model's parameter groups are restored."""
    inputs, _ = synthetic
    nm = Novamac(prior=prior_dir, out_dir=tmp_path / "out", name="syn_g", **FAST_SETTINGS, **inputs)
    model = nm.build_model()
    with ck.ValidContext(model):
        x0, group1 = model.get_values()
    x = jnp.asarray(x0, DTYPE) + 0.05
    group1 = jnp.asarray(group1, DTYPE)
    pix = model.models.pixelated_batch_model.model
    scene_idx = block_indices(model, [pix.I.logI])
    nuis_idx = np.setdiff1d(np.arange(x.shape[0]), scene_idx)
    log_lik, _, _ = make_log_parts(model, group1)
    log_lik_scene = make_scene_log_lik(model, group1, pix.I.logI)
    ev = jnp.zeros(())
    v_full, g_full = jax.value_and_grad(log_lik)(x, ev)
    vg = jax.jit(jax.value_and_grad(lambda s, y_n: log_lik_scene(s, y_n, ev)))
    v_s, g_s = vg(x[scene_idx], x[nuis_idx])
    assert float(v_s) == pytest.approx(float(v_full), rel=1e-6)
    np.testing.assert_allclose(np.asarray(g_s), np.asarray(g_full)[scene_idx], rtol=1e-5, atol=1e-6 * float(jnp.abs(g_full).max()))
    assert pix.I.logI.group == 0 and model.dynamic_param_groups == (0, 1)
    assert all(p.group in (0, 1) for p in model.dynamic_params)
    assert float(log_lik(x + 0.01, ev)) == pytest.approx(float(jax.value_and_grad(log_lik)(x + 0.01, ev)[0]))


def test_sky_prior_enters_the_nuisance_prior_the_mass_and_the_gibbs_table(tmp_path, prior_dir, synthetic):
    """sky_err puts a Gaussian prior on each image's sky, centred on `sky`
    (0 when none is given): the nuisance log prior drops by the Gaussian
    term, the prior precision of the sky coordinates is 1 / sky_err^2, and
    the linear Gibbs table carries the same mean and precision."""
    inputs, _ = synthetic
    N = inputs["data"].shape[0]
    err = np.linspace(0.5, 2.0, N)
    nm = Novamac(prior=prior_dir, out_dir=tmp_path / "out", name="syn_g_sky", sky_err=err, **FAST_SETTINGS, **inputs)
    model = nm.build_model()
    assert np.all(nm.sky == 0) and np.allclose(model.meta.prior_widths["sky"], err)
    sky = model.models.sky_batch_model.model
    idx = block_indices(model, [sky.I0])
    with ck.ValidContext(model):
        x0, group1 = model.get_values()
        shift = np.linspace(-1.0, 1.0, N)
        x1 = np.array(x0)
        x1[idx] += shift
        lp0 = float(model.log_prior_nuisance((jnp.asarray(x0, DTYPE), jnp.asarray(group1, DTYPE))))
        lp1 = float(model.log_prior_nuisance((jnp.asarray(x1, DTYPE), jnp.asarray(group1, DTYPE))))
    assert lp1 - lp0 == pytest.approx(-0.5 * np.sum((shift / err) ** 2), rel=1e-4)
    precision, reference, _ = prior_precision(model, nm.weight, nm.mask)
    assert np.allclose(precision[idx], 1 / err**2) and np.allclose(reference[idx], err**2)
    lin = linear_coordinates(model, np.zeros(len(x0), bool))
    is_sky = lin["source"] < 0
    assert np.allclose(lin["prior_prec"][is_sky], 1 / err[lin["image"][is_sky]] ** 2) and np.all(lin["prior_mean"][is_sky] == 0)
    assert np.all(lin["prior_prec"][~is_sky] == 0)
    # without sky_err: no prior, the sky starts at the border median
    plain = Novamac(prior=prior_dir, out_dir=tmp_path / "out2", name="syn_g", **FAST_SETTINGS, **inputs).build_model()
    assert plain.meta.prior_widths["sky"] is None and np.all(prior_precision(plain, nm.weight, nm.mask)[0][idx] == 0)


def test_likelihood_flux_moments_and_the_positivity_shift():
    """Two states of one chain, one flux: the mixture's moments. Then two
    fluxes sharing a scene offset, the states selected with probability
    prod Phi(mean / std) as sampling with flux > 0 selects them: the default
    keeps the mixture and reports the shift, `correct` applies it and
    recovers the moments before the selection."""
    from scipy.stats import norm

    def trace_of(m, sd):  # (S, K) conditional means and stds, one chain, a sky level beside the fluxes
        S, K = m.shape
        cond_mean = np.zeros((S + 1, 1, K + 1), np.float32)  # chunk 0 is before the draw phase
        cond_mean[1:, 0, 1:] = m
        cond_cov = np.tile(np.eye(K + 1, dtype=np.float32), (S + 1, 1, 1, 1))
        cond_cov[1:, 0, np.arange(1, K + 1), np.arange(1, K + 1)] = sd**2
        return {
            "cond_mean": cond_mean, "cond_cov": cond_cov, "chunk_step": 8 * np.arange(1, S + 2), "steps_done": 8 * (S + 1), "draws_from_step": 16,
            "lin_source": np.array([-1] + [0] * K), "lin_image": np.arange(K + 1),
        }  # fmt: skip

    m, sd = np.array([[-1.0], [2.0]]), np.array([[1.0], [2.0]])
    plain = likelihood_flux_moments(trace_of(m, sd))
    assert plain["n_states"] == 2 and plain["shift"][0, 1] < 0
    assert np.isclose(plain["mean"][0, 1], m.mean()) and np.isnan(plain["mean"][0, 0])
    assert np.isclose(plain["std"][0, 1], np.sqrt(np.mean(sd**2) + m.var()))

    rng = np.random.default_rng(0)
    base, scene, sd = np.array([0.4, 1.0]), 0.4, np.ones(2)
    m = base + scene * rng.standard_normal((400000, 1))  # both fluxes move with the scene under the source
    m = m[rng.uniform(size=len(m)) < np.prod(norm.cdf(m / sd), axis=1)]
    plain = likelihood_flux_moments(trace_of(m, np.broadcast_to(sd, m.shape)))
    out = likelihood_flux_moments(trace_of(m, np.broadcast_to(sd, m.shape)), correct=True)
    assert np.all(plain["mean"][0, 1:] - base > 0.1)  # the selection raises both fluxes
    assert np.allclose(out["mean"][0, 1:], base, atol=0.02)
    assert np.allclose(out["std"][0, 1:], np.sqrt(sd**2 + scene**2), atol=0.02)
    assert np.all(out["shift"][0, 1:] < -0.1)
    assert np.allclose(plain["mean"][0, 1:] + plain["shift"][0, 1:] * plain["std"][0, 1:], out["mean"][0, 1:])  # the shift is the correction, unapplied
