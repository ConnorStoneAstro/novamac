"""
End-to-end runs on the synthetic fixtures through every stage of the
sampler (warmup, anneal with every block released and the non-scene HMC on,
the Gibbs refresh, the hold, the restart check), then every plot and both
diagnostics, with the outputs checked for existence and finite values. Not
a statistical test: the prior is random weights. The posterior run takes a
couple of minutes on a CPU (jit compiles dominate); the prior-only and
frozen test modes are marked slow.
"""

import shutil

import caskade as ck
import h5py
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import FAST_SETTINGS
from novamac import Novamac
from novamac._backend import DTYPE
from novamac.hmc import settled_step_size
from novamac.products import RunFiles, collect_fluxes, load_chain_state, num_saved_states, read_param_history, read_scene_history

FIGURES = (
    "sample_progress", "sample_scene", "sample_tweedie", "sample_fluxes", "sample_flux_trace",
    "sample_alignment_trace", "sample_nuisance_trace", "fit_fluxes", "fit_target_shifts",
    "residual_histogram", "target", "fit_model", "fit_residual", "fit_psf",
)  # fmt: skip


def _check_run(nm, trace, s=FAST_SETTINGS):
    assert int(trace["steps_done"]) == s["warmup_steps"] + s["anneal_steps"] + s["hold_steps"]
    assert np.all(np.isfinite(trace["logdensity"]))
    assert nm.files.tweedie.exists() and nm.files.timings.exists() and nm.files.chains.exists()
    fluxes = collect_fluxes(nm.files, s["num_chains"])
    assert fluxes.shape[0] == s["num_chains"] and fluxes.shape[1] == len(trace["saved_step"])
    assert np.all(np.isfinite(fluxes))
    _check_chain_files(nm, trace)


def _check_chain_files(nm, trace):
    """The chain file holds every saved state of every chain, the chains as
    the batch axis of the sampled parameters; a chain's state loads into a
    single-state model; the sampler leaves the model single-state."""
    s = FAST_SETTINGS
    C, n_saved = s["num_chains"], len(trace["saved_step"])
    model = nm.build_model()
    with ck.ValidContext(model):
        x, group1 = model.get_values()
    assert np.shape(x) == (int(trace["dim"]),) if "dim" in trace else np.ndim(x) == 1, "the model is single-state after sample()"
    with h5py.File(nm.files.chains, "r") as h5:
        assert num_saved_states(h5) == n_saved
        scenes = read_scene_history(h5)
        assert scenes.shape[:2] == (n_saved, C) and np.all(np.isfinite(scenes))
        assert not np.allclose(scenes[-1, 0], scenes[-1, 1]), "chains differ"
        flux = read_param_history(h5, "ps_batch_model_0/model/flux/value", C)
        assert flux.shape[:2] == (n_saved, C)
        # a static parameter is repeated over the chain axis on request
        ind = read_param_history(h5, "template_indicator/value")
        assert ind.shape == (n_saved, nm.n_images)
        assert read_param_history(h5, "template_indicator/value", C).shape == (n_saved, C, nm.n_images)
        # a chain's saved state loads into a single-state model with those values
        load_chain_state(model, h5, -1, 1)
        np.testing.assert_allclose(np.asarray(model.models.pixelated_batch_model.model.I.value), scenes[-1, 1], rtol=1e-6)
        np.testing.assert_allclose(np.asarray(model.models.ps_batch_model_0.model.flux.value), flux[-1, 1], rtol=1e-6)
        # the scene is stored as ln I, with I a pointer to it; the file holds both
        scene = model.models.pixelated_batch_model.model.I
        assert scene.pointer and scene.logI.dynamic
        np.testing.assert_allclose(read_param_history(h5, "pixelated_batch_model/model/I/logI/value"), np.log(scenes), rtol=1e-5, atol=1e-5)
    # a chain file written before the scene was stored as ln I (I the sampled parameter, no logI) still loads
    old = nm.files.chains.with_name("chains_old_layout.h5")
    shutil.copy(nm.files.chains, old)
    with h5py.File(old, "a") as h5:
        found = []
        h5.visit(lambda name: found.append(name) if name.endswith("pixelated_batch_model/model/I") else None)
        group = h5[found[0]]
        del group["logI"]
        group["value"].attrs["node_type"] = "dynamic"
    with h5py.File(old, "r") as h5:
        load_chain_state(model, h5, -1, 1)
        scene = model.models.pixelated_batch_model.model.I
        assert scene.pointer and scene.logI.dynamic
        np.testing.assert_allclose(np.asarray(scene.value), scenes[-1, 1], rtol=1e-5)
        np.testing.assert_allclose(np.asarray(scene.logI.value), np.log(scenes[-1, 1]), rtol=1e-5, atol=1e-5)
    with ck.ValidContext(model):
        x1, _ = model.get_values()
        model.set_values((jnp.asarray(x1, DTYPE), jnp.asarray(group1, DTYPE)))  # a flat single-state set_values still works
    assert np.ndim(x1) == 1


def test_posterior_run_plots_and_diagnostics(tmp_path, prior_dir, synthetic):
    inputs, truth = synthetic
    # a hold long enough for a draw phase: two chunks of adaptation, then two of draws
    settings = {**FAST_SETTINGS, "hold_steps": 32, "hold_adapt_chunks": 2}
    nm = Novamac(prior=prior_dir, out_dir=tmp_path / "out", name="syn_g", **settings, **inputs)
    trace = nm.sample()
    _check_run(nm, trace, settings)
    releasable = np.isfinite(trace["block_t_earliest"])
    assert np.all(trace["block_release_step"][releasable] >= 0), "every releasable block released"
    assert np.any(np.isfinite(trace["accept_prob_nuis"])), "non-scene HMC ran"
    assert np.any(np.isfinite(trace["gibbs_accept"])), "Gibbs refresh ran"
    assert "prior_offset_value" in trace
    assert "settings" in trace
    # the mass / Jacobian refresh ran at the end of the warmup (no plateaus here), before the draws
    assert list(np.asarray(trace["mass_refresh_step"], dtype=int)) == [FAST_SETTINGS["warmup_steps"]]
    assert not np.array_equal(trace["jj_diag"], trace["jj_diag_setup"]) and np.all(np.isfinite(trace["inv_mass0"]))
    # the draw phase: kernels fixed after hold_adapt_chunks chunks of the hold, no restarts after that
    s = settings
    hold_start = s["warmup_steps"] + s["anneal_steps"]
    expected = min(int(trace["steps_done"]), hold_start + s["hold_adapt_chunks"] * s["chunk_steps"])
    assert int(trace["draws_from_step"]) == expected
    n_chunks = len(trace["chunk_step"])
    frozen = trace["chunk_step"] >= expected
    # (the chunk ending at draws_from still ran with the adapted step; the settled one applies from the next)
    drawing = trace["chunk_step"] > expected
    assert drawing.sum() == 2
    assert np.all(trace["step_size"][drawing] == trace["step_size"][n_chunks - 1]) and np.all(trace["step_size_nuis"][drawing] == trace["step_size_nuis"][n_chunks - 1])
    # ... and it is the median of the hold's step sizes that reached the target, not the last adapted value
    window = np.where((trace["chunk_step"] > hold_start) & (trace["chunk_step"] <= expected))[0]
    acc = np.array([trace["accept_prob"][trace["chunk_step"][c] - s["chunk_steps"] : trace["chunk_step"][c]].mean(axis=0) for c in window])
    settled = settled_step_size(trace["step_size"][window], acc, trace["step_size"][window[-1]], nm.target_acceptance, nm.acceptance_tol)
    np.testing.assert_allclose(trace["step_size"][n_chunks - 1], settled, rtol=1e-6)
    # the point source never leaves its walls
    with h5py.File(nm.files.chains, "r") as h5:
        center = read_param_history(h5, "ps_batch_model_0/model/center/value", s["num_chains"])
    assert np.all(np.abs(center - nm.ps_center[0]) <= nm.ps_position_range * (1 + 1e-5))
    assert all(int(st) <= expected for st in trace["restart_step"])
    # the re-noise proposals: at every renoise_every steps before the hold, with a finite ratio per chain
    rn = np.asarray(trace["renoise_step"], dtype=int)
    assert list(rn) == [st for st in range(s["renoise_every"], hold_start, s["renoise_every"])]
    assert np.asarray(trace["renoise_accept"]).shape == (len(rn), s["num_chains"])
    assert np.all(np.isfinite(np.asarray(trace["renoise_log_alpha"])))
    assert np.all(np.isfinite(trace["chunk_logdensity"]))
    # the likelihood-only fluxes: one per transient epoch, nan on the templates
    like = nm.likelihood_fluxes()
    sn = ~np.asarray(nm.is_template, dtype=bool)
    assert like["mean"].shape == like["std"].shape == (nm.n_sources, nm.n_images)
    assert np.all(np.isfinite(like["mean"][:, sn])) and np.all(like["std"][:, sn] > 0) and np.all(np.isnan(like["mean"][:, ~sn]))
    assert np.all(like["shift"][:, sn] <= 0) and like["n_states"] > 0

    paths = nm.plot_all(raise_errors=True)
    for what in FIGURES:
        ext = "png" if what.startswith("core_pix") else "pdf"
        assert nm.files.figure(what, ext).exists(), f"{what} written"
    assert nm.files.figure("core_pix_log", "png").exists()
    assert len(paths) >= len(FIGURES)

    lines = nm.describe_init()
    assert any("initial scene" in line for line in lines) and any("saved state" in line for line in lines)
    lines = nm.diagnose_stall(n_last=2)
    assert any("frozen" in line for line in lines)

    # a second process would construct the same Novamac and plot from the products
    again = Novamac(prior=prior_dir, out_dir=tmp_path / "out", name="syn_g", **FAST_SETTINGS, **inputs)
    assert again.files.exists() and again.files.num_chains() == FAST_SETTINGS["num_chains"]
    assert again.plot_progress().exists()
    assert RunFiles(tmp_path / "out", "syn_g").trace == nm.files.trace


@pytest.mark.slow
def test_prior_only_run(tmp_path, prior_dir, synthetic):
    inputs, _ = synthetic
    nm = Novamac(prior=prior_dir, out_dir=tmp_path / "out", name="syn_g_prioronly", likelihood=False, **FAST_SETTINGS, **inputs)
    trace = nm.sample()
    _check_run(nm, trace)
    assert "pflow_reference" in trace
    assert np.all(trace["block_release_step"] < 0), "nothing released without a likelihood"
    nm.plot_all(raise_errors=True)
    assert nm.files.figure("sample_scene").exists()


@pytest.mark.slow
def test_frozen_run(tmp_path, prior_dir, synthetic):
    inputs, _ = synthetic
    nm = Novamac(prior=prior_dir, out_dir=tmp_path / "out", name="syn_g_frozen", freeze_non_scene=True, **FAST_SETTINGS, **inputs)
    trace = nm.sample()
    _check_run(nm, trace)
    assert np.all(trace["block_release_step"] < 0)
    assert not np.any(np.isfinite(trace["accept_prob_nuis"]))
    nm.plot_all(raise_errors=True)


@pytest.mark.slow
def test_plateau_run(tmp_path, prior_dir, synthetic):
    inputs, _ = synthetic
    s = dict(FAST_SETTINGS, plateau_steps=16, plateau_at=[0.7, 0.3], frozen_blocks=("sky",))
    nm = Novamac(prior=prior_dir, out_dir=tmp_path / "out", name="syn_g_plateau", **s, **inputs)
    trace = nm.sample()
    assert int(trace["steps_done"]) == s["warmup_steps"] + s["anneal_steps"] + 2 * s["plateau_steps"] + s["hold_steps"]
    assert int(trace["anneal_steps"]) == s["anneal_steps"] + 2 * s["plateau_steps"]
    starts = np.asarray(trace["plateau_step"], dtype=int)
    assert len(starts) == 2 and starts[0] < starts[1]
    assert s["warmup_steps"] < starts[0] and starts[1] + s["plateau_steps"] <= s["warmup_steps"] + int(trace["anneal_steps"])
    t_start = float(trace["t_start"])
    assert 0 < trace["plateau_t"][1] <= 0.3 * t_start < trace["plateau_t"][0] <= 0.7 * t_start
    # the predictor is idle on the plateaus: no scene displacement by it
    for p0 in starts:
        assert np.allclose(trace["predictor_rms"][p0 : p0 + s["plateau_steps"]], 0.0)
    assert int(trace["draws_from_step"]) > starts[1] + s["plateau_steps"]
    assert np.all(np.isfinite(trace["logdensity"]))
    # the mass / Jacobian refresh: after the warmup and at each plateau's first chunk
    refreshed, n = np.asarray(trace["mass_refresh_step"], dtype=int), s["chunk_steps"]
    assert list(refreshed) == [s["warmup_steps"]] + [int(-(-p0 // n) * n) for p0 in starts]
    assert not np.array_equal(trace["jj_diag"], trace["jj_diag_setup"])
    names = list(trace["block_names"]) if "block_names" in trace else []
    if "sky" in names:
        assert trace["block_release_step"][names.index("sky")] < 0, "the frozen sky block is never released"
    nm.plot_progress()
    assert nm.files.figure("sample_progress").exists()


def test_prior_t_min_remaps_the_prior_time(tmp_path, prior_dir, synthetic):
    """prior_t_min: the model's log prior at t is the plain model's at
    t_a = prior_t_min + (1 - prior_t_min) t, and the sampler's schedule
    (model.meta.prior_sde) has sigma_min = sigma(prior_t_min)."""
    import caskade as ck
    from novamac.hmc import make_log_parts, sampler_sde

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


def test_measured_tweedie_variance_run(tmp_path, prior_dir, synthetic):
    """tweedie_variance="data": the residual variance of the denoised scene
    is measured on prior samples at setup, per scene pixel and in the model
    images, logged in the trace and used by the broadening and the scalar
    Jacobian; the run completes with it."""
    inputs, _ = synthetic
    settings = dict(FAST_SETTINGS, tweedie_variance="data", tweedie_variance_samples=3, tweedie_variance_sigmas=4, tweedie_variance_steps=4)
    nm = Novamac(prior=prior_dir, out_dir=tmp_path / "out", name="syn_g", **settings, **inputs)
    trace = nm.sample()
    _check_run(nm, trace)
    sig = trace["tweedie_variance_sigma"]
    assert str(trace["tweedie_variance"]) == "data" and len(sig) == 4
    assert sig[-1] == pytest.approx(FAST_SETTINGS["sigma_start"], rel=1e-4) and np.all(np.diff(sig) > 0)
    for k in ("pixel", "data", "value"):
        v = trace[f"tweedie_variance_{k}"]
        assert v.shape == (4,) and np.all(np.isfinite(v)) and np.all(v > 0) and np.all(np.diff(v) >= 0)
    assert np.array_equal(trace["tweedie_variance_value"], trace["tweedie_variance_data"])
    # a scene pixel cannot be left with more than the noise it was given plus the prior's own spread
    assert np.all(trace["tweedie_variance_pixel"] < 10.0 * (sig**2 + 1.0))
    with pytest.raises(ValueError, match="tweedie_variance"):
        Novamac(prior=prior_dir, out_dir=tmp_path / "bad", name="syn_g", **dict(FAST_SETTINGS, tweedie_variance="bogus"), **inputs).sample()


def test_predictor_only_ramps_below_a_t_threshold(tmp_path, prior_dir, synthetic):
    """ramp_predictor_below: only the ramps starting at or below it are
    predictor-only, the ones above keep the corrector; with prior_t_min set."""
    inputs, _ = synthetic
    s = dict(
        FAST_SETTINGS, plateau_steps=16, plateau_at=[0.75, 0.5, 0.25], ramp_predictor_only=True,
        ramp_predictor_below=0.6, prior_t_min=0.1, frozen_blocks=("sky",),
    )  # fmt: skip
    nm = Novamac(prior=prior_dir, out_dir=tmp_path / "out", name="syn_g_ramps_low", **s, **inputs)
    trace = nm.sample()
    assert float(trace["prior_t_min"]) == 0.1
    t = np.asarray(trace["t"])
    t_prev = np.concatenate([[t[0]], t[:-1]])
    n = s["chunk_steps"]
    # a chunk is predictor-only when it ramps and starts at or below 0.6 (the
    # plateau t it ramps down from; a ramp that merely passes 0.6 is not), so
    # the first ramp (from t_start, above 0.6) keeps the corrector
    starts = np.array([t_prev[c] for c in range(0, len(t), n) if t[c] < t_prev[c]])
    assert starts.max() > 0.6 and 0 < np.sum(starts <= 0.6) < len(starts)
    pred = np.concatenate([np.repeat((t[c] < t_prev[c]) & (t_prev[c] <= 0.6), n) for c in range(0, len(t), n)])
    assert pred.sum() == n * np.sum(starts <= 0.6)
    acc = np.asarray(trace["accept_prob"])
    assert np.all(np.isnan(acc[pred])) and np.all(np.isfinite(acc[~pred]))
    assert int(np.sum(trace["predictor_chunks"])) == int(np.sum(starts <= 0.6))
    # the predictor-only ramps evaluate no likelihood: log density nan there, log prior everywhere
    lp = np.asarray(trace["logdensity"])
    assert np.all(np.isnan(lp[pred])) and np.all(np.isfinite(lp[~pred])) and np.all(np.isfinite(trace["logprior"]))


def test_predictor_only_ramp_run(tmp_path, prior_dir, synthetic):
    """ramp_predictor_only: the chunks where t decreases are the prior's
    reverse diffusion alone (scene displaced, no acceptance, no Gibbs refresh,
    no re-noise proposal), the plateaus, warmup and hold sample as usual."""
    inputs, _ = synthetic
    s = dict(FAST_SETTINGS, plateau_steps=16, plateau_at=[0.75, 0.5, 0.25], ramp_predictor_only=True, frozen_blocks=("sky",))
    nm = Novamac(prior=prior_dir, out_dir=tmp_path / "out", name="syn_g_ramps", **s, **inputs)
    trace = nm.sample()
    total = s["warmup_steps"] + s["anneal_steps"] + 3 * s["plateau_steps"] + s["hold_steps"]
    assert int(trace["steps_done"]) == total
    t = np.asarray(trace["t"])
    ramp = np.concatenate([[False], t[1:] < t[:-1]])
    assert ramp.sum() == s["anneal_steps"]
    # the ramps are plain prior diffusion and evaluate no likelihood: log density
    # and log likelihood nan there, log prior finite everywhere, and the chunk-end
    # diagnostics (scores, chunk_logdensity, chunk_loglik) nan on the ramp chunks
    lp, ll = np.asarray(trace["logdensity"]), np.asarray(trace["loglik"])
    assert np.all(np.isnan(lp[ramp])) and np.all(np.isnan(ll[ramp])), "a ramp step evaluated the likelihood"
    assert np.all(np.isfinite(lp[~ramp])) and np.all(np.isfinite(trace["logprior"]))
    pc = np.asarray(trace["predictor_chunks"], dtype=bool)
    cl = np.asarray(trace["chunk_logdensity"])[: len(pc)]
    assert np.all(np.isnan(cl[pc])) and np.all(np.isfinite(cl[~pc]))
    assert np.all(np.isnan(np.asarray(trace["scores"])[: len(pc)][pc]))
    acc, prms = np.asarray(trace["accept_prob"]), np.asarray(trace["predictor_rms"])
    assert np.all(np.isnan(acc[ramp])) and np.all(prms[ramp] > 0), "ramp steps are predictor-only"
    assert np.all(np.isfinite(acc[~ramp])) and np.allclose(prms[~ramp], 0.0, atol=1e-5), "fixed-t steps are HMC without predictor"
    n = s["chunk_steps"]
    ramp_chunk_ends = {int(e) for e in np.arange(n, total + 1, n) if ramp[e - 1]}
    assert not ramp_chunk_ends & {int(e) for e in trace["renoise_step"]}, "no re-noise proposal on a ramp chunk"
    if "gibbs_accept" in trace:
        g = np.asarray(trace["gibbs_accept"], dtype=float)
        for e in ramp_chunk_ends:
            assert np.all(np.isnan(g[e // n - 1])), "no Gibbs refresh on a ramp chunk"


def test_nuisance_log_lik_matches_the_masked_full_gradient(tmp_path, prior_dir, synthetic):
    """make_nuisance_log_lik: same likelihood value as log_lik, its gradient
    with respect to the non-scene coordinates equals the full gradient's
    non-scene entries, and the model's parameter groups are restored."""
    import jax
    import caskade as ck
    from novamac.hmc import block_indices, make_log_parts, make_nuisance_log_lik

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
    import jax
    import caskade as ck
    from novamac.hmc import block_indices, make_log_parts, make_scene_log_lik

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
    import caskade as ck
    from novamac.hmc import block_indices
    from novamac.sampler import linear_coordinates, prior_precision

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

    from novamac.products import likelihood_flux_moments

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
