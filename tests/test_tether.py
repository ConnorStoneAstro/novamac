"""The tether sampler (novamac.tether): its cycle against a Gaussian problem
with a known stationary distribution, and a tiny end-to-end run."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from novamac.tether import (
    LevelPacer,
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


def _pacer_blocks(pacer, series, accept=None):
    """Feed block means (blocks, chains) to a LevelPacer, a chain reading the column of the level it is at:
    series[level][block of its visit] + its offset. Returns every event."""
    events = []
    for _ in range(200):
        if pacer.done.all():
            break
        ll = np.array([series(c, int(pacer.level[c]), len(pacer.hist[c])) for c in range(pacer.n_chains)])
        events += [(len(events), *e) for e in pacer.update(ll, np.full(pacer.n_chains, 0.7) if accept is None else accept(pacer))]
    return events


def test_level_pacer_rules():
    rng = np.random.default_rng(1)
    noise = lambda: rng.normal(0.0, 3.0)  # noqa: E731
    # healthy chains: a rise that dies out in ~6 blocks at the top level, flat below; every chain goes straight down
    healthy = lambda c, k, n: -1000.0 + 10.0 * k - (400.0 * np.exp(-n) if k == 0 else 0.0) + noise()  # noqa: E731
    pacer = LevelPacer(3, 16, max_blocks=(16, 16, 32), window=4, n_sigma=6.0, max_rises=2)
    events = _pacer_blocks(pacer, healthy)
    assert pacer.done.all() and not pacer.flagged.any() and not pacer.rises.any()
    assert all(to == k + 1 or to == 3 for _, _, k, to, _ in events) and len(events) == 16 * 3
    assert pacer.pool_windows.tolist() == [16, 16, 16] and np.all(np.isfinite(pacer.band)) and np.all(pacer.noise > 0)

    # chain 5 sits 100 low at the second level until it has been up once: it goes up, comes back and passes
    def one_low(c, k, n):
        low = c == 5 and k == 1 and pacer.rises[5] == 0
        return healthy(c, k, n) - (100.0 if low else 0.0)

    pacer = LevelPacer(3, 16, max_blocks=(16, 16, 32))
    events = _pacer_blocks(pacer, one_low)
    ups = [e for e in events if e[3] < e[2]]
    assert [(e[1], e[2], e[3]) for e in ups] == [(5, 1, 0)] and "sigma of the band" in ups[0][4]
    assert pacer.done.all() and pacer.rises.tolist() == [0] * 5 + [1] + [0] * 10 and not pacer.flagged.any()

    # a chain that stays low is let through after max_rises rises, and one that is low at the TOP level at once
    always_low = lambda c, k, n: healthy(c, k, n) - (100.0 if (c == 5 and k == 1) or c == 9 else 0.0)  # noqa: E731
    pacer = LevelPacer(3, 16, max_blocks=(16, 16, 32), max_rises=2)
    events = _pacer_blocks(pacer, always_low)
    assert pacer.done.all() and pacer.rises[5] == 2 and pacer.flagged[5] and pacer.flagged[9] and pacer.flagged.sum() == 2
    assert any("LET THROUGH" in e[4] and "top level" in e[4] for e in events if e[1] == 9)
    assert np.sum(pacer.rises) == 2 + pacer.rises[9] and pacer.rises[9] <= 2

    # a frozen chain (no acceptance) goes up without waiting to be judged; at the top level it cannot
    pacer = LevelPacer(3, 16, max_blocks=(16, 16, 32))
    frozen = lambda p: np.where((np.arange(16) == 2) & (p.level == 1) & (p.rises == 0), 0.0, 0.7)  # noqa: E731
    events = _pacer_blocks(pacer, healthy, frozen)
    assert [(e[1], e[2], e[3]) for e in events if e[3] < e[2]] == [(2, 1, 0)] and "frozen" in [e for e in events if e[3] < e[2]][0][4]

    # a chain that never stops rising leaves when its visit is as long as the level allows; the first to settle wait for half the chains
    pacer = LevelPacer(2, 4, max_blocks=(6, 6), window=4)
    climbing = lambda c, k, n: -1000.0 + (50.0 * n if c == 3 else 0.0) + noise()  # noqa: E731
    events = _pacer_blocks(pacer, climbing)
    assert pacer.done.all() and pacer.quorum == 2 and not pacer.flagged.any()
    assert all("after 6 blocks" in e[4] for e in events if e[1] == 3) and all("after 6 blocks" not in e[4] for e in events if e[1] != 3)
    # most chains fail the band at the top level and are let through (5 settle first and set it, the others sit 100 lower): the last
    # ones are judged like the rest, they do not wait for a band that needs more chains inside it than are left
    pacer = LevelPacer(2, 16, max_blocks=(40, 8), window=4)
    late = lambda c: 0 if c < 8 else 6 * (1 + (c - 8) // 3)  # noqa: E731  (chains 8.. stop climbing three at a time, the last two alone)
    split = lambda c, k, n: -1000.0 - (100.0 if c >= 5 and k == 0 else 0.0) + (50.0 * min(n - late(c), 0) if k == 0 else 0.0) + noise()  # noqa: E731
    events = _pacer_blocks(pacer, split)
    assert pacer.done.all() and pacer.flagged[5:].all() and not pacer.flagged[:5].any()
    assert pacer.pool_windows[0] == 5 and pacer.judged.tolist() == [16, 16] and max(e[0] for e in events) < 200
    with pytest.raises(ValueError):
        LevelPacer(2, 4, max_blocks=0)


def test_tether_run_self_paced(prior_dir, synthetic, tmp_path):
    """Self-paced levels end to end: the chains change level one by one, the unused part of the schedule is cut out of
    the trace and the hold follows. With a band no chain can be inside (n_sigma < 0) every chain is sent up and comes
    down again, let through after its rises."""
    inputs, _ = synthetic
    fast = {**TETHER_FAST, "num_chains": 4, "tether_guide": "denoised", "tether_soften": 0.0, "tether_cycles": 48, "tether_pace": True,
            "tether_pace_blocks": 2, "tether_hold_start": "z", "tether_rho_end": 0.05}  # fmt: skip
    for name, extra in (("pace", {}), ("rise", {"tether_pace_sigma": -50.0, "tether_pace_rises": 1}), ("prior", {"tether_start": "prior", "tether_start_steps": 8, "tether_start_mass_every": 16, "max_abs_log_scene": 3.0}),
                        ("soft", {"tether_soften": 1.0}), ("jointshift", {"tether_soften": 1.0, "tether_move": "joint", "tether_mean_shift": "excess", "tether_shift_samples": 2, "tether_shift_sigmas": 3}),
                        ("priorsoft", {"tether_start": "prior", "tether_start_steps": 8, "tether_start_mass_every": 16,
                                                                         "max_abs_log_scene": 3.0, "tether_soften": 1.0})):  # the test prior is untrained: its draws are kept in a small box
        nm = NovamacTether(prior=prior_dir, out_dir=tmp_path, name=name, **inputs, **{**fast, **extra})
        trace = nm.sample()
        tether, total = int(trace["anneal_steps"]), int(trace["steps_done"])
        assert tether % 8 == 0 and 3 * 2 * 8 <= tether <= 3 * 48 and total == tether + 16 and int(trace["draws_from_step"]) == tether + 8
        assert nm.phase_of(tether) == "tether" and nm.phase_of(tether + 1) == "hold"
        n_chunks = tether // 8 + 2
        for k in ("chunk_loglik", "chunk_level", "step_size", "chunk_t", "chunk_step", "cond_mean"):
            assert len(trace[k]) == n_chunks, k
        for k in ("t", "loglik", "logdensity", "accept_prob_z"):
            assert len(trace[k]) == total and np.all(np.isfinite(trace[k][:tether])), k
        assert np.all(trace["t"][tether:] == 0) and np.all(np.isnan(trace["logtie"][tether:])) and np.all(np.isfinite(trace["chunk_loglik"]))
        levels = np.asarray(trace["chunk_level"])
        assert np.all(levels[: tether // 8] >= 0) and np.all(levels[tether // 8 :] == -1) and levels[0].tolist() == [0] * 4
        frm, to, chain = (np.asarray(trace[k]) for k in ("pace_from", "pace_to", "pace_chain"))
        assert np.all(np.abs(np.minimum(to, 3) - frm) <= 2) and set(chain) == {0, 1, 2, 3}
        assert list(trace["plateau_step"]) == sorted(trace["plateau_step"]) and int(np.sum(trace["plateau_steps"])) == tether
        if name == "rise":
            assert np.sum(to < frm) >= 1 and any("LET THROUGH" in r for r in trace["pace_reason"])
        else:
            assert not np.any(to < frm)  # no rises unless asked for
        # the end check: every chain is given its distance below the others; with a band no chain can be inside, all but the best are marked
        assert trace["chain_low_sigma"].shape == (4,) and np.array_equal(trace["chain_clipped"], trace["chain_low_sigma"] < -float(nm.tether_pace_sigma))
        assert trace["pace_let_through"].shape == (4,) and (name != "rise" or trace["pace_let_through"].all())
        if name.startswith("prior"):  # every chain its own scene at the start, and nothing but the scene moves during the first level
            start = np.asarray(np.load(nm.files.path("tether_z.npz"))["z"][0])
            assert np.all(np.isfinite(start)) and np.all(start.reshape(4, -1).std(axis=1) > 0) and not np.allclose(start[0], start[1])
            first_down = int(np.min(np.asarray(trace["pace_step"])[to > frm]))
            rel = np.asarray(trace["block_release_step"])
            assert np.all(rel[rel >= 0] >= first_down) and np.any(rel == first_down)  # -1: a block that is never released
            assert np.all(np.isnan(trace["step_size_nuis"][: first_down // 8]))
        saved = nm.files.load_trace()
        zfile = np.load(nm.files.path("tether_z.npz"))
        assert zfile["saved_level"].shape == (len(zfile["z"]), 4) and np.all(np.isfinite(zfile["z"]))
        assert np.load(nm.files.tweedie)["scene_hat"].shape[0] == len(saved["saved_step"]) and np.all(np.asarray(saved["saved_step"])[1:] % 8 == 0)
        nm.plot_progress()
    with pytest.raises(ValueError, match="tether_start"):
        NovamacTether(prior=prior_dir, out_dir=tmp_path, name="bad", **inputs, **{**TETHER_FAST, "tether_start": "noise"}).sample()
    with pytest.raises(ValueError, match="needs tether_pace"):
        NovamacTether(prior=prior_dir, out_dir=tmp_path, name="bad", **inputs, **{**TETHER_FAST, "tether_start": "prior"}).sample()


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


def test_tether_run_model_variance(prior_dir, synthetic, tmp_path):
    """variance_model "model": data that hold the sky, with a variance plane
    built from the pixel values. The noise model is fitted from the plane
    exactly, the likelihood is the Gaussian with the model's variance and its
    log-variance term, and a run goes through with the linear refresh in its
    Metropolis-Hastings form."""
    import caskade as ck
    from novamac._backend import DTYPE
    from novamac.hmc import make_log_parts

    inputs, truth = synthetic
    N = inputs["data"].shape[0]
    area = abs(np.linalg.det(inputs["CD"][0]))
    sky_sb = np.linspace(400.0, 600.0, N)  # the pipeline's sky estimate, per arcsec^2
    gain = np.linspace(0.8, 1.2, N) * truth["noise"] ** 2 / (2 * sky_sb * area)
    floor = np.full(N, truth["noise"] ** 2 / 2)  # floor + gain x sky is the noise the data were drawn with
    data = inputs["data"] + (sky_sb * area)[:, None, None]
    variance = floor[:, None, None] + gain[:, None, None] * data
    kw = {**{k: v for k, v in inputs.items() if k not in ("data", "weight")}, **TETHER_FAST}
    nm = NovamacTether(prior=prior_dir, out_dir=tmp_path, name="noise", data=data, variance=variance, sky=sky_sb, sky_err=0.01 * sky_sb,
                       variance_model="model", **kw)  # fmt: skip
    model = nm.build_model()
    assert np.allclose(nm.noise_floor, floor, rtol=1e-6) and np.allclose(nm.noise_gain, gain, rtol=1e-6)
    with ck.ValidContext(model):
        x0, group1 = model.get_values()
    log_lik, _, images = make_log_parts(model, jnp.asarray(group1, DTYPE))
    x = jnp.asarray(x0, DTYPE)
    img = np.asarray(images(x), np.float64)
    v = np.repeat(floor, img.size // N) + np.repeat(gain, img.size // N) * np.maximum(img, 0)
    keep = ~inputs["mask"].ravel()
    for extra in (0.0, 3.0):
        expect = -0.5 * np.sum(((data.ravel() - img) ** 2 / (v + extra) + np.log((v + extra) / variance.ravel()))[keep])
        assert float(log_lik(x, jnp.asarray(extra, DTYPE))) == pytest.approx(expect, rel=2e-4, abs=0.05)
    np.testing.assert_allclose(np.asarray(model.pixel_variance_flat()), v, rtol=1e-5)
    assert np.all(np.isfinite(np.asarray(jax.grad(log_lik)(x, jnp.zeros((), DTYPE)))))
    # the plane likelihood is the default and takes no noise model
    with pytest.raises(ValueError):
        NovamacTether(prior=prior_dir, out_dir=tmp_path, name="bad", data=data, variance=variance, noise_floor=floor, noise_gain=gain, **kw).build_model()
    trace = nm.sample()
    for k in ("logdensity", "loglik", "accept_prob", "chunk_loglik", "cond_mean", "gibbs_accept"):
        assert np.all(np.isfinite(trace[k])), k
    assert np.mean(trace["gibbs_accept"][-1]) > 0.5
    assert nm.likelihood_fluxes()["mean"].shape == (1, nm.n_images)
    nm.plot_fit_state()
