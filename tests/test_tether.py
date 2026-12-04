"""The tether sampler (novamac.tether): its cycle against a Gaussian problem
with a known stationary distribution, and a tiny end-to-end run."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from novamac.tether import (
    NovamacTether,
    hmc_transition,
    make_lower_fn,
    make_tether_runner,
    tether_levels,
    tether_scene_inverse_mass,
    tether_tie_width,
    trim_outliers,
)

S, D = 4, 5  # scene coordinates, all coordinates (one non-scene)
SIGMA_MIN, SIGMA_MAX = 0.05, 5.0
sigma_fn = lambda t: SIGMA_MIN * (SIGMA_MAX / SIGMA_MIN) ** t  # noqa: E731


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(7, D)).astype(np.float32)
    ns = rng.uniform(0.3, 0.6, 7).astype(np.float32)
    pm = rng.normal(size=D).astype(np.float32)
    ps = rng.uniform(0.5, 1.5, D).astype(np.float32)
    y = (A @ rng.normal(size=D) + ns * rng.normal(size=7)).astype(np.float32)
    A_j, ns_j, pm_j, ps_j, y_j = (jnp.asarray(a) for a in (A, ns, pm, ps, y))
    lik = lambda x, ev: -0.5 * jnp.sum((y_j - A_j @ x) ** 2 / (ns_j**2 + ev))  # noqa: E731
    full = lambda xs, xn: jnp.concatenate([xs, xn])  # noqa: E731
    return dict(
        A=A, ns=ns, pm=pm, ps=ps, y=y, log_lik=lik,
        log_prior=lambda x, t: -0.5 * jnp.sum((x[:S] - pm_j[:S]) ** 2 / (ps_j[:S] ** 2 + sigma_fn(t) ** 2)) - 0.5 * (x[S] - pm_j[S]) ** 2 / ps_j[S] ** 2,
        lik_scene=lambda xs, xn, ev: lik(full(xs, xn), ev),
        nuisance_log_lik=lambda xn, xs, ev: lik(full(xs, xn), ev),
        nuisance_log_prior=lambda x: -0.5 * (x[S] - pm_j[S]) ** 2 / ps_j[S] ** 2,
    )  # fmt: skip


def test_hmc_transition_samples_a_gaussian():
    sd = jnp.asarray([0.5, 2.0, 1.0])
    vg = lambda q: ((-0.5 * jnp.sum((q / sd) ** 2), jnp.zeros(())), -q / sd**2)  # noqa: E731

    def chain(key):
        def step(q, k):
            q, _, _, acc, _ = hmc_transition(k, q, 0.6, sd**2, 1.0, 4, vg)
            return q, (q, acc)

        return jax.lax.scan(step, jnp.zeros(3), jax.random.split(key, 400))[1]

    qs, acc = jax.jit(jax.vmap(chain))(jax.random.split(jax.random.key(0), 64))
    qs = np.asarray(qs)[:, 100:].reshape(-1, 3)
    assert 0.6 < float(np.mean(acc)) <= 1.0
    assert np.allclose(qs.std(axis=0), np.asarray(sd), rtol=0.05)
    assert np.all(np.abs(qs.mean(axis=0)) < 0.05 * np.asarray(sd) + 0.03)


@pytest.mark.parametrize("soften,tie,joint,guide", [(0.0, 1.0, False, "plain"), (1.0, 1.0, False, "plain"), (1.0, 0.5, False, "plain"), (1.0, 1.0, True, "plain"),
                                                    (0.0, 1.0, False, "denoised"), (0.0, 1.0, False, "denoised-scalar"), (1.0, 0.7, True, "denoised"),
                                                    (0.0, 1.0, False, "denoised-exact-joint"), (1.0, 0.5, False, "plain-exact-joint")])  # fmt: skip
def test_tether_cycle_stationary_distribution(toy, soften, tie, joint, guide):
    """x is distributed as the softened likelihood times the prior noised by
    sqrt(rho^2 + (tie rho)^2), the non-scene coordinate under its own prior.
    With the denoised guide the prior's part is instead the denoised z plus
    the tie: variance ps^4 / (ps^2 + rho^2) + w^2 per scene coordinate, whatever
    the scalar Jacobian of the force (the Metropolis test uses the density).
    The "-joint" cases move x and z in one transition and carry a mean shift
    (x is tied to centre - shift), which moves the prior's part of the mean."""
    guide, jacobian, move = (guide.split("-") + ["", ""])[:3]
    shift = 0.3 if move else 0.0
    t = 0.45
    rho = sigma_fn(t)
    jj = np.sum(toy["A"][:, :S] ** 2, axis=1).astype(np.float32)
    var = toy["ns"] ** 2 + soften * rho**2 * jj
    s = 0.9  # the prior scale the guide is told (the toy's scales are 0.5 to 1.5, so its Jacobian is approximate)
    scene_var = toy["ps"][:S] ** 2 + rho**2 + (tie * rho) ** 2
    if guide == "denoised":
        scene_var = toy["ps"][:S] ** 4 / (toy["ps"][:S] ** 2 + rho**2) + float(tether_tie_width(rho, tie, guide, s)) ** 2
    prior_var = np.concatenate([scene_var, toy["ps"][S:] ** 2])
    cov = np.linalg.inv(toy["A"].T @ np.diag(1 / var) @ toy["A"] + np.diag(1 / prior_var))
    prior_mean = toy["pm"] - np.concatenate([np.full(S, shift), np.zeros(D - S)])
    mean = cov @ (toy["A"].T @ (toy["y"] / var) + prior_mean / prior_var)

    n, C = 32, 256
    run = make_tether_runner(toy["log_prior"], toy["lik_scene"], sigma_fn, np.arange(S), np.array([S]), n, 4, 4, soften, tie,
                             toy["nuisance_log_lik"], toy["nuisance_log_prior"], 4, joint_log_lik=toy["log_lik"] if joint else None,
                             guide=guide, prior_scale=s, jacobian=jacobian or "exact", move="joint" if move else "alternate")  # fmt: skip
    key = jax.random.key(7)
    x = jnp.tile(jnp.asarray(toy["pm"]), (C, 1))
    z = x[:, :S] + rho * jax.random.normal(key, (C, S))
    eps = jnp.full(C, 0.5)
    inv_mass = jnp.asarray(np.concatenate([np.ones(S), np.diag(cov)[S:]]), jnp.float32)
    inv_mass_x = jnp.asarray(np.diag(cov)[:S], jnp.float32)
    xs, acc = [], []
    for i in range(24):
        key, k = jax.random.split(key)
        x, z, tr = run(jax.random.split(k, C), x, z, eps, eps, eps, inv_mass_x, 0.5 * (tie * rho) ** 2, inv_mass, t, jnp.asarray(jj),
                       jnp.full(D, jnp.inf), shift)  # fmt: skip
        if i >= 8:
            xs.append(np.asarray(x))
        acc.append([float(np.mean(tr[k_])) for k_ in ("accept_prob", "accept_prob_z") + (() if joint else ("accept_prob_nuis",))])
    assert np.all(np.isfinite(np.asarray(tr["logdensity"])))
    assert np.min(acc) > 0.5
    xs = np.concatenate(xs)  # 16 chunk ends x 256 chains
    sd = np.sqrt(np.diag(cov))
    assert np.all(np.abs(xs.mean(axis=0) - mean) < 0.08 * sd), (xs.mean(axis=0), mean)
    assert np.allclose(xs.std(axis=0), sd, rtol=0.08), (xs.std(axis=0), sd)
    # the z marginal: the prior at level rho given x, i.e. x's marginal convolved back through the tie
    assert np.all(np.isfinite(np.asarray(z)))


def test_lowering_z_follows_the_prior_marginal(toy):
    """The reverse diffusion between two levels maps the prior's marginal at
    one noise level to the one at the next."""
    t0, t1 = 0.6, 0.45
    C = 4096
    lower = make_lower_fn(toy["log_prior"], sigma_fn, np.arange(S), n_steps=4)
    key0, key1 = jax.random.split(jax.random.key(11))
    sd0 = np.sqrt(toy["ps"][:S] ** 2 + sigma_fn(t0) ** 2)
    z = jnp.asarray(toy["pm"][:S]) + jnp.asarray(sd0) * jax.random.normal(key0, (C, S))
    x = jnp.tile(jnp.asarray(toy["pm"]), (C, 1))
    z1 = np.asarray(lower(jax.random.split(key1, C), x, z, t0, t1))
    sd1 = np.sqrt(toy["ps"][:S] ** 2 + sigma_fn(t1) ** 2)
    assert np.allclose(z1.std(axis=0), sd1, rtol=0.05)
    assert np.all(np.abs(z1.mean(axis=0) - toy["pm"][:S]) < 0.06 * sd1)


def test_levels_and_mass():
    class SDE:
        sigma_min, sigma_max = 0.1, 100.0

    rho, t = tether_levels(SDE, 2.0, None, 5)
    assert np.isclose(rho[0], 2.0) and np.isclose(rho[-1], 0.1) and t[-1] == 0.0
    assert np.allclose(np.diff(np.log(rho)), np.log(0.1 / 2.0) / 4)
    assert np.allclose(0.1 * (100.0 / 0.1) ** t, rho)
    with pytest.raises(ValueError):
        tether_levels(SDE, 0.05, None, 4)
    # no curvature: the tie alone; a stiff pixel without softening: its curvature; with softening: between rho^2 / 2 and rho^2
    assert np.allclose(tether_scene_inverse_mass([0.0, 1e6], 0.5, 0.0), [0.25, 1e-6], rtol=1e-3)
    assert np.allclose(tether_scene_inverse_mass([1e6], 0.5, 1.0), [0.125], rtol=1e-3)
    assert np.allclose(tether_scene_inverse_mass([0.0], 0.5, 0.0, width=0.2), [0.04])
    # the denoised guide's width: rho at low noise, the prior scale at high noise
    assert np.allclose(tether_tie_width([0.01, 100.0], 1.0, "denoised", 0.8), [0.01, 0.8], rtol=1e-3) and np.isclose(tether_tie_width(0.3, 0.5), 0.15)


def test_prior_second_derivatives_survive_an_extreme_pixel(prior_dir, synthetic, tmp_path):
    """The guided prior step needs a Hessian-vector product of the prior at a noised scene. The scene is stored as
    ln I and the prior reads it directly; through I = exp(ln I) and a log the second derivatives (1 / I^2) overflowed
    in float32 for |ln I| > 44, which froze a chain's prior step at rho = 10."""
    import caskade as ck

    from novamac.hmc import block_indices, make_log_parts

    inputs, _ = synthetic
    nm = NovamacTether(prior=prior_dir, out_dir=tmp_path, name="p", **inputs, **TETHER_FAST)
    model = nm.build_model()
    with ck.ValidContext(model):
        x0, group1 = model.get_values()
    x0 = jnp.asarray(x0, jnp.float32)
    _, log_prior, _ = make_log_parts(model, jnp.asarray(group1, jnp.float32))
    sidx = jnp.asarray(block_indices(model, [model.models.pixelated_batch_model.model.I.logI]))
    z = x0[sidx] + 3.0 * jax.random.normal(jax.random.key(0), (len(sidx),))
    for far in (-60.0, 60.0):
        y = x0.at[sidx].set(z.at[0].set(far))
        g, hv = jax.jvp(lambda u: jax.grad(log_prior)(u, 0.4), (y,), (jnp.ones_like(y),))
        assert np.all(np.isfinite(g)) and np.all(np.isfinite(hv)), far


def test_trim_outliers():
    rng = np.random.default_rng(0)
    v = rng.normal(-1000.0, 5.0, 16)
    assert len(trim_outliers(v, 4.0, rng)[0]) == 0  # a healthy population is left alone
    v[[3, 11]] = [-1400.0, np.nan]  # a stuck chain and a broken one
    bad, src, med, sig = trim_outliers(v, 4.0, rng)
    assert sorted(bad) == [3, 11] and not set(src) & {3, 11} and 2.0 < sig < 10.0 and abs(med + 1000) < 5
    v[3], v[11] = -1000.0 + 3.0 * sig, -1000.0  # a chain far ABOVE the median is never trimmed
    assert len(trim_outliers(v, 4.0, rng)[0]) == 0
    assert len(trim_outliers(v[:3], 0.1, rng)[0]) == 0 and len(trim_outliers(np.full(8, -3.0), 4.0, rng)[0]) == 0  # too few chains; no spread


def test_tether_run_trims_at_the_level_ends(prior_dir, synthetic, tmp_path):
    """A threshold low enough to trim something: the trimmed chain is a copy of its source at the next saved state's
    start, the restarts are in the trace and the run carries on."""
    inputs, _ = synthetic
    nm = NovamacTether(prior=prior_dir, out_dir=tmp_path, name="trim", **inputs,
                       **{**TETHER_FAST, "num_chains": 4, "tether_guide": "denoised", "tether_soften": 0.0, "tether_trim_sigma": 0.3})  # fmt: skip
    trace = nm.sample()
    assert int(trace["steps_done"]) == 3 * 8 + 16 and np.all(np.isfinite(trace["chunk_loglik"]))
    steps, chains, sources = (np.asarray(trace[k]) for k in ("restart_step", "restart_chain", "restart_source"))
    assert len(steps) > 0 and set(steps) <= {8, 16, 24} and np.all(chains != sources)
    assert all(str(r).startswith("trim") for r in trace["restart_reason"])
    nm.plot_progress()


TETHER_FAST = dict(
    num_chains=2, num_integration_steps=2, nuisance_integration_steps=2, tether_prior_steps=2, chunk_steps=8, save_every=8,
    tether_levels=3, tether_cycles=8, tether_rho_start=1.0, hold_steps=16, hold_adapt_chunks=1, hold_settle_chunks=1,
    prior_offset_sigmas=8, prior_widths={"wcs": None}, release_t={"psf": 0.2}, verbose=False,
)  # fmt: skip


def test_tether_run_joint_step_and_own_chunk(prior_dir, synthetic, tmp_path):
    """The joint likelihood step, its own leapfrog counts and a tether chunk shorter than the hold's."""
    inputs, _ = synthetic
    nm = NovamacTether(prior=prior_dir, out_dir=tmp_path, name="joint", **inputs,
                       **{**TETHER_FAST, "tether_joint": True, "tether_chunk_steps": 4, "tether_likelihood_steps": 3, "save_every": 8})  # fmt: skip
    trace = nm.sample()
    assert int(trace["steps_done"]) == 3 * 8 + 16 and len(trace["chunk_step"]) == 6 + 2
    for k in ("logdensity", "loglik", "logprior", "accept_prob"):
        assert np.all(np.isfinite(trace[k])), k
    assert np.all(np.isnan(trace["accept_prob_nuis"][: 3 * 8])) and np.all(np.isfinite(trace["accept_prob_nuis"][3 * 8 :]))
    assert np.all(np.isfinite(trace["cond_mean"]))


def test_tether_run_denoised_guide(prior_dir, synthetic, tmp_path):
    """The guided tether: x tied to the denoised z."""
    inputs, _ = synthetic
    nm = NovamacTether(prior=prior_dir, out_dir=tmp_path, name="guided", **inputs, **{**TETHER_FAST, "tether_guide": "denoised", "tether_soften": 0.0, "tether_cycles": (8, 16, 8), "tether_rho_end": 0.05,
                          "tether_hold_start": "z", "tether_move": "joint", "tether_mean_shift": "excess", "tether_shift_samples": 2, "tether_shift_sigmas": 3})
    trace = nm.sample()  # also: cycles per level, a ladder that stops above sigma_min, and the hold entered from z
    assert str(trace["tether_guide"]) == "denoised" and np.all(trace["tether_tie_width"] < trace["tether_rho"])
    assert int(trace["steps_done"]) == 32 + 16 and list(trace["plateau_step"]) == [0, 8, 24] and nm.phase_of(32) == "tether" and nm.phase_of(33) == "hold"
    assert np.all(np.diff(trace["t"][[0, 8, 24, 32]]) < 0) and trace["t"][31] > 0 and trace["t"][32] == 0
    for k in ("logdensity", "loglik", "logprior", "logtie", "accept_prob", "accept_prob_z"):
        assert np.all(np.isfinite(trace[k][:32])) and np.all(np.isnan(trace["logtie"][32:])), k
    assert np.all(np.isfinite(trace["logdensity"][32:])) and np.all(np.isfinite(trace["chunk_loglik"]))
    assert np.all(np.isfinite(trace["chunk_loglik"]))


def test_tether_run_end_to_end(prior_dir, synthetic, tmp_path):
    inputs, _ = synthetic
    nm = NovamacTether(prior=prior_dir, out_dir=tmp_path, name="tether", **inputs, **TETHER_FAST)
    assert "tether_rho_start" in nm.settings()
    trace = nm.sample()
    total = 3 * 8 + 16
    assert int(trace["steps_done"]) == total and int(trace["draws_from_step"]) == 3 * 8 + 8
    for k in ("logdensity", "loglik", "logprior", "accept_prob"):
        assert np.all(np.isfinite(trace[k])), k
    assert np.all(np.isfinite(trace["accept_prob_z"][: 3 * 8])) and np.all(np.isnan(trace["accept_prob_z"][3 * 8 :]))
    assert np.all(np.isfinite(trace["chunk_loglik"])) and np.all(np.isfinite(trace["cond_mean"]))
    # the PSF block is released at the first level at or below its release time, the rest are free from the start
    names = [str(n) for n in trace["block_names"]]
    assert trace["block_release_step"][names.index("psf")] > 0 and trace["block_release_step"][names.index("alignment")] == 0
    saved = nm.files.load_trace()
    assert len(saved["saved_step"]) == 1 + total // 8
    z = np.load(nm.files.path("tether_z.npz"))["z"]
    assert z.shape == (1 + 3, 2, 16, 16) and np.all(np.isfinite(z))
    assert np.load(nm.files.tweedie)["scene_hat"].shape[0] == len(saved["saved_step"])
    nm.plot_progress()
    assert nm.likelihood_fluxes()["mean"].shape == (1, nm.n_images)
