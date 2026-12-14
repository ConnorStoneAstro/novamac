"""Parallel tempering of the tether (novamac.tether_pt): the exchange against a
Gaussian problem where every level's distribution is known, and a tiny
end-to-end run."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from novamac.tether import make_tether_runner
from novamac.tether_pt import (
    EXCHANGE_PARTS,
    NovamacTetherPT,
    interp_log,
    make_clean_draw,
    make_exchange,
    make_tie_match,
    make_tie_measure,
    respace_levels,
    sub_grid,
)

S, D = 6, 7  # scene coordinates, all coordinates (one non-scene, which rides along)
SIGMA_MIN, SIGMA_MAX = 0.05, 5.0
sigma_fn = lambda t: SIGMA_MIN * (SIGMA_MAX / SIGMA_MIN) ** t  # noqa: E731


@pytest.mark.parametrize("couple,tie,pin,drift,aim,keep_every,floor,vary,soften", [
    (0.0, 1.0, 1.0, True, "centre", 0, 0.9, 0.0, 0.0), (0.3, 1.0, 1.0, True, "centre", 0, 0.12, 0.0, 0.0), (0.3, 0.7, 3.0, False, "own", 4, 0.04, 0.0, 0.0),
    (0.3, 1.0, 1.0, True, "centre", 0, 0.04, 0.6, 0.0), (0.0, 1.0, 1.0, True, "centre", 0, 0.04, 0.0, 0.3), (0.3, 1.0, 1.0, True, "centre", 0, 0.04, 0.0, 0.3)])  # fmt: skip
def test_exchange_keeps_every_level_stationary(couple, tie, pin, drift, aim, keep_every, floor, vary, soften):
    """A Gaussian prior of one scale s (the reverse steps are then the exact reverse kernel) and a linear Gaussian
    likelihood: at level rho, x is distributed as the likelihood times N(prior mean - shift, s^4 / (s^2 + rho^2) + w).
    Every slot starts as a draw from its level's distribution; HMC cycles with exchange sweeps in between must leave
    every level there, whatever the stand-in. With a diagonal likelihood, tie 1 and the drift the stand-in is exact
    and nearly every exchange is accepted; a likelihood that couples the pixels (the stand-in is then approximate), a
    tie narrower than the closure, a precision wrong by 3, no drift and aim "own" cost acceptance, not validity.
    vary: the tie's variance differs from pixel to pixel (by up to this fraction either way; the measured tie), given
    to the HMC cycle and to the exchange per pixel. soften: the likelihood's variance is raised above the cold level,
    by soften x (rho^2 - rho_cold^2) x jj per datum (each level's exact distribution is then that of its own
    likelihood; the change of the likelihood between two levels costs acceptance, not validity)."""
    rng = np.random.default_rng(5)
    s, K, n_lad, n_sub = 0.9, 4, 128, 3
    A = np.diag(rng.uniform(0.5, 2.0, S)) + couple * rng.normal(size=(S, S))
    ns, pm = rng.uniform(0.2, 0.5, S), rng.normal(size=S)
    y = A @ (pm + s * rng.normal(size=S)) + ns * rng.normal(size=S)
    A_j, ns_j, pm_j, y_j = (jnp.asarray(a, jnp.float32) for a in (A, ns, pm, y))
    log_lik = lambda x, ev=0.0: -0.5 * jnp.sum((y_j - A_j @ x[:S]) ** 2 / (ns_j**2 + ev))  # noqa: E731
    log_prior = lambda x, t: -0.5 * jnp.sum((x[:S] - pm_j) ** 2 / (s**2 + sigma_fn(t) ** 2)) - 0.5 * x[S] ** 2  # noqa: E731
    jj = np.sum(A**2, axis=1)  # diag(A A^T): the variance of a datum from a scene uncertain by 1 per coordinate
    rho_cold = 0.1
    soft_of = lambda rho: soften * np.maximum(np.asarray(rho, dtype=np.float64) ** 2 - rho_cold**2, 0.0)  # noqa: E731
    hess = lambda a: A.T @ np.diag(1 / (ns**2 + a * jj)) @ A  # noqa: E731  the likelihood's curvature at the softening a
    lam_of = lambda rho: pin * (1.0 / (ns**2 + soft_of(rho)[..., None] * jj)) @ A**2  # noqa: E731  pin x diag of the curvature, rho.shape + (S,)

    def tables(rho):  # the closure is the prior's own; a shift that changes with the level
        rho = np.asarray(rho, dtype=np.float64)
        r2 = rho**2 * s**2 / (rho**2 + s**2)
        w = tie**2 * r2 if not vary else tie**2 * r2[..., None] * (1.0 + vary * np.linspace(-1.0, 1.0, S))
        return rho, np.log(rho / SIGMA_MIN) / np.log(SIGMA_MAX / SIGMA_MIN), w, r2, 0.4 * tie**2 * r2

    rho, t, w, _, shift = tables(np.geomspace(1.2, rho_cold, K))
    C = K * n_lad
    level_of = np.tile(np.arange(K), n_lad)
    exact, x0, z0 = [], np.zeros((C, D)), np.zeros((C, S))
    for k in range(K):  # the level's exact distribution of x, and a draw of (x, z) from the level's target
        prior_var = s**4 / (s**2 + rho[k] ** 2) + w[k]
        var_k = ns**2 + soft_of(rho[k]) * jj  # the level's data variance
        cov = np.linalg.inv(hess(soft_of(rho[k])) + np.diag(np.broadcast_to(1.0 / prior_var, S)))
        exact.append((cov @ (A.T @ (y / var_k) + (pm - shift[k]) / prior_var), np.sqrt(np.diag(cov))))
        xk = rng.multivariate_normal(exact[k][0], cov, size=n_lad)
        a = s**2 / (s**2 + rho[k] ** 2)  # D(z) = pm + a (z - pm): z given x is Gaussian
        prec = 1.0 / (s**2 + rho[k] ** 2) + a**2 / w[k]
        z0[level_of == k] = pm + (a * (xk + shift[k] - pm) / w[k]) / prec + rng.normal(size=xk.shape) / np.sqrt(prec)
        x0[level_of == k, :S] = xk
    xhat = exact[-1][0] if couple else y / np.diag(A)  # the stand-in's centre: the cold level's mean, or exactly the likelihood's
    dev = lambda a: jnp.asarray(np.asarray(a), jnp.float32)  # noqa: E731
    run = make_tether_runner(log_prior, lambda xs, xn, ev: log_lik(jnp.concatenate([xs, xn]), ev), sigma_fn, np.arange(S), np.array([S]), 1, 4, 4, 0.0, tie,
                             guide="denoised", prior_scale=s, move="joint", per_chain_level=True, tie_variance=bool(vary), level_extra_var=True)  # fmt: skip
    ex = make_exchange(log_prior, log_lik, np.arange(S), n_sub, drift, aim)
    w_px = np.broadcast_to(w if vary else w[:, None], (K, S))
    inv_x = dev(1.0 / (lam_of(rho)[level_of] / pin + 1.0 / w_px[level_of]))
    extra = dev(soft_of(rho)[level_of, None] * jj[None, :])  # every slot's extra data variance
    inv_z = dev((1.0 / (1.0 / rho[:, None] ** 2 + (s**2 / (s**2 + rho[:, None] ** 2)) ** 2 / w_px))[level_of])
    tie_var = (dev(w_px[level_of]),) if vary else ()
    eps, base = jnp.full(C, 0.45), np.arange(n_lad)[:, None] * K

    key = jax.random.key(11)
    x, z = dev(x0), dev(z0)
    xs, accepted, tried, hmc_acc = [], np.zeros(K - 1), np.zeros(K - 1), []
    for c in range(300):
        key, kh, ke = jax.random.split(key, 3)
        x, z, tr = run(jax.random.split(kh, C), x, z, eps, eps, eps, inv_x, inv_z, jnp.ones(D), dev(t[level_of]), extra, jnp.full(D, jnp.inf), dev(shift[level_of]), *tie_var)
        hi = np.arange(c % 2, K - 1, 2)
        pad = K // 2 - len(hi)
        hi_all, lo_all = np.concatenate([hi, np.zeros(pad, dtype=int)]), np.concatenate([hi + 1, np.full(pad, K - 1)])
        grid = sub_grid(np.tile(rho[lo_all], n_lad), np.tile(rho[hi_all], n_lad), n_sub, tables)
        grid = tuple(dev(g) for g in grid + (soft_of(grid[0]), lam_of(grid[0])))
        valid = jnp.asarray(np.tile(np.arange(K // 2) < len(hi), n_lad))
        keep = bool(keep_every) and (c // 2) % keep_every == keep_every - 1
        x, z, acc, parts = ex.exchange(ke, x, z, jnp.asarray((base + lo_all).ravel()), jnp.asarray((base + hi_all).ravel()), valid, grid, dev(jj), dev(xhat), keep)
        if not keep:
            accepted[hi] += np.asarray(acc).reshape(n_lad, K // 2)[:, : len(hi)].sum(0)
            tried[hi] += n_lad
        hmc_acc.append(float(np.mean(tr["accept_prob"])))
        xs.append(np.asarray(x).reshape(n_lad, K, D))
    assert parts.shape == (n_lad * (K // 2), len(EXCHANGE_PARTS)) and np.all(np.isfinite(np.asarray(x))) and np.all(np.isfinite(np.asarray(z)))
    assert np.mean(hmc_acc) > 0.5
    print(f"exchange accepted per pair (top first): {np.round(accepted / tried, 3)}")
    assert np.all(accepted / tried > floor), accepted / tried  # the exchange does happen at every pair
    xs = np.concatenate(xs)  # (cycles x ladders, K, D)
    for k, (mean, sd) in enumerate(exact):
        assert np.all(np.abs(xs[:, k, :S].mean(axis=0) - mean) < 0.1 * sd), (k, xs[:, k, :S].mean(axis=0), mean)
        assert np.allclose(xs[:, k, :S].std(axis=0), sd, rtol=0.1), (k, xs[:, k, :S].std(axis=0), sd)
    assert np.all(np.asarray(x)[:, S] == 0.0)  # the non-scene coordinate rides along untouched


def test_lower_takes_states_down_and_leaves_the_rest():
    """The downward half on its own (the fanned start): a slot whose level does not change keeps its state, the
    others end at their new level's width."""
    s, n = 1.0, 4096
    log_prior = lambda x, t: -0.5 * jnp.sum(x[:S] ** 2) / (s**2 + sigma_fn(t) ** 2)  # noqa: E731
    ex = make_exchange(log_prior, lambda x, ev: jnp.zeros(()), np.arange(S), 4, True, "centre")
    tables = lambda rho: (rho, np.log(rho / SIGMA_MIN) / np.log(SIGMA_MAX / SIGMA_MIN), rho**2 * s**2 / (rho**2 + s**2), rho**2 * s**2 / (rho**2 + s**2), 0.0 * rho)  # noqa: E731
    old, new = np.full(n, 2.0), np.where(np.arange(n) < n // 2, 2.0, 0.5)
    key = jax.random.key(3)
    z = np.sqrt(s**2 + 2.0**2) * jax.random.normal(key, (n, S))
    x = jnp.concatenate([z, jnp.ones((n, D - S))], axis=1)
    grid = sub_grid(new, old, 4, tables)
    grid = tuple(jnp.asarray(g, jnp.float32) for g in grid + (np.zeros(grid[0].shape), np.zeros(grid[0].shape + (S,))))
    x2, z2 = ex.lower(jax.random.fold_in(key, 1), x, z, grid, jnp.zeros(S), jnp.zeros(S))
    assert np.array_equal(np.asarray(z2[: n // 2]), np.asarray(z[: n // 2])) and np.array_equal(np.asarray(x2[: n // 2]), np.asarray(x[: n // 2]))
    assert np.allclose(np.asarray(z2[n // 2 :]).std(axis=0), np.sqrt(s**2 + 0.5**2), rtol=0.05)


def test_tie_measure_gives_the_variance_of_clean_draws():
    """Gaussian prior of scale s: x given z has variance s^2 rho^2 / (s^2 + rho^2) in every pixel, of which the
    measurement leaves out the part of the last denoising (the same expression at sigma_min). A slot at sigma_min
    measures nothing."""
    s, n, rho = 0.9, 4096, 1.0
    log_prior = lambda x, t: -0.5 * jnp.sum(x[:S] ** 2) / (s**2 + sigma_fn(t) ** 2)  # noqa: E731
    measure = make_tie_measure(log_prior, np.arange(S), SIGMA_MIN, SIGMA_MAX, 64)
    key = jax.random.key(4)
    levels = jnp.where(jnp.arange(n) < n // 2, rho, SIGMA_MIN)
    z = jnp.sqrt(s**2 + levels[:, None] ** 2) * jax.random.normal(key, (n, S))
    x = jnp.concatenate([z, jnp.ones((n, D - S))], axis=1)
    out = np.mean([np.asarray(measure(jax.random.split(jax.random.fold_in(key, i), n), x, z, levels)) for i in range(4)], axis=0)
    r2 = lambda r: s**2 * r**2 / (s**2 + r**2)  # noqa: E731
    assert out.shape == (n, S) and np.all(out[n // 2 :] < 1e-8)
    assert np.allclose(out[: n // 2].mean(axis=0), r2(rho) - r2(SIGMA_MIN), rtol=0.1), out[: n // 2].mean(axis=0)
    tab = np.log(np.array([[1.0, 2.0], [4.0, 8.0]]))  # the table's interpolation: linear in the logs, held at the ends
    assert np.allclose(np.exp(interp_log(np.log([0.5, 1.0, 2.0, 4.0, 9.0]), np.log([1.0, 4.0]), tab)), [[1, 2], [1, 2], [2, 4], [4, 8], [4, 8]])


def test_clean_draw_has_the_spread_of_x_given_z():
    """Gaussian prior of scale s: a clean draw given z scatters about D(z) with variance s^2 rho^2 / (s^2 + rho^2)
    per pixel (the stand-in for the last denoising is within a few percent of the part it replaces); a slot at
    sigma_min gets that stand-in alone. Each reverse step uses the Tweedie mean for the clean scene and so leaves
    out that scene's own spread: the draws are too narrow by about the fractional change of the noise variance per
    step (8% with 64 steps here, 2% with 256)."""
    s, n, rho = 0.9, 4096, 1.0
    log_prior = lambda x, t: -0.5 * jnp.sum(x[:S] ** 2) / (s**2 + sigma_fn(t) ** 2)  # noqa: E731
    draw = make_clean_draw(log_prior, np.arange(S), SIGMA_MIN, SIGMA_MAX, 256)
    key = jax.random.key(6)
    levels = jnp.where(jnp.arange(n) < n // 2, rho, SIGMA_MIN)
    z = jnp.sqrt(s**2 + levels[:, None] ** 2) * jax.random.normal(key, (n, S))
    x = jnp.concatenate([z, jnp.ones((n, D - S))], axis=1)
    d0, clean = (np.asarray(a) for a in draw(jax.random.split(key, n), x, z, levels))
    r2 = lambda r: s**2 * r**2 / (s**2 + r**2)  # noqa: E731
    assert np.allclose(d0, np.asarray(z) * (s**2 / (s**2 + np.asarray(levels)[:, None] ** 2)), atol=1e-4)
    assert np.allclose(np.mean((clean - d0)[: n // 2] ** 2, axis=0), r2(rho), rtol=0.1)
    assert np.allclose(np.mean((clean - d0)[n // 2 :] ** 2, axis=0), r2(SIGMA_MIN), rtol=0.2)
    assert np.all(np.abs(np.mean((clean - d0)[: n // 2], axis=0)) < 4 * np.sqrt(r2(rho) / (n // 2)))


def test_tie_match_finds_the_width_and_shift_the_forward_model_sees():
    """Forward model: sums of exp(scene) over blocks of 32 pixels. Clean draws that scatter independently per pixel
    with variance v: the matched tie is that Gaussian (width v, no shift). Clean draws whose pixels all move
    together: a white tie needs 32 times the variance (exactly: expm1(w) = 32 expm1(v)) and, the scene being a
    logarithm, a mean shift of (w - v) / 2."""
    n, block, v = 256, 32, 0.01
    A = jnp.asarray(np.kron(np.eye(n // block), np.ones(block)), jnp.float32)
    images = jax.jit(lambda x: A @ jnp.exp(x[:n]))
    match = make_tie_match(images, np.ones(n // block), np.arange(n))
    key = jax.random.key(8)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    slots, draws = 2, 512
    x = jnp.concatenate([jnp.zeros((slots, n)), jnp.ones((slots, 1))], axis=1)
    d0 = 0.3 * jax.random.normal(k1, (slots, n))
    u = jax.random.normal(k2, (slots, 256, n))
    white = d0[:, None] + np.sqrt(v) * jax.random.normal(k3, (slots, draws, n))
    w, m, info = match(x, d0, white, u, 0.1, 0.05)
    assert abs(w / v - 1.0) < 0.15 and abs(m) < 0.003, (w, m, info)
    together = d0[:, None] + np.sqrt(v) * jax.random.normal(k4, (slots, draws, 1))
    w, m, info = match(x, d0, together, u, 0.01, 0.0)
    w_exact = np.log1p(block * np.expm1(v))
    assert abs(w / w_exact - 1.0) < 0.25 and abs(m - 0.5 * (w - v)) < 0.02, (w, m, w_exact, info)
    assert abs(np.log(info["tie"] / info["target"])) < 0.05 and info["offset_left"] < info["offset"]


def test_respace_levels_and_sub_grid():
    rho = np.geomspace(2.0, 0.1, 5)
    assert np.allclose(respace_levels(rho, np.full(4, 0.3)), rho)  # equal refusal everywhere: nothing moves
    new = respace_levels(rho, np.array([0.9, 0.9, 0.9, 0.1]))  # the last pair refuses most: the levels crowd towards it
    assert new[0] == rho[0] and new[-1] == rho[-1] and np.all(np.diff(new) < 0) and new[3] < rho[3]
    g = sub_grid(np.array([0.1, 0.5]), np.array([0.4, 1.0]), 4, lambda r: (r, r**2))
    assert g[0].shape == (2, 5) and np.allclose(g[0][:, 0], [0.1, 0.5]) and np.allclose(g[0][:, -1], [0.4, 1.0]) and np.allclose(g[0][0, 2], 0.2)


@pytest.mark.parametrize("pt_tie", ["formula", "measured", "matched"])
def test_tether_pt_run_end_to_end(prior_dir, synthetic, tmp_path, pt_tie):
    inputs, _ = synthetic
    nm = NovamacTetherPT(
        prior=prior_dir, out_dir=tmp_path, name="pt", **inputs, num_chains=4, tether_levels=4, tether_rho_start=1.0, num_integration_steps=2,
        nuisance_integration_steps=2, tether_prior_steps=2, pt_cycles=24, pt_burn=16, pt_period=4, pt_refresh_every=4, pt_fan_step=2, pt_save_every=8,
        pt_respace_rounds=1, pt_substeps=2, tether_shift_samples=2, tether_shift_sigmas=3, prior_offset_sigmas=8, prior_widths={"wcs": None},
        release_t={"psf": 0.2}, verbose=False, pt_tie=pt_tie, pt_tie_draws=2, pt_tie_steps=4, pt_tie_probes=2,
    )  # fmt: skip
    assert "pt_cycles" in nm.settings() and "tether_tie" in nm.settings()
    trace = nm.sample()
    assert np.ptp(trace["start_loglik"]) == 0  # every slot starts at the initial scene
    assert int(trace["cycles_done"]) == 24
    for k in ("loglik", "logtie", "accept_prob", "rho", "step_size"):
        assert np.all(np.isfinite(trace[k])), k
    assert np.all(trace["rho"][0] <= 1.0) and np.all(np.diff(trace["rho"][-1]) < 0) and trace["rho"][-1][0] == np.float32(1.0)
    assert trace["soften"] > 0 and abs(trace["soften_kept_top"] - 0.5) < 0.01  # the softening is set to keep half the curvature at the top
    step = trace["pin"][1:] / trace["pin"][:-1]  # the stand-in's strength is halved, kept or doubled at a refresh of the burn-in, then frozen
    assert trace["pin"][0] == 30.0 and np.all(np.isin(step, [0.5, 1.0, 2.0])) and np.all(step[16:] == 1.0)
    fanned = trace["rho"][int(trace["fan_cycles"]) - 1]  # the fanned start ends at equal steps in rho
    assert np.allclose(fanned, np.linspace(1.0, fanned[-1], 4), rtol=1e-5) and np.isclose(fanned[-1], trace["rho_cold"], rtol=1e-5)
    tested = np.isfinite(trace["exchange_log_ratio"])
    assert tested[0::2, :, 0::2].mean() > 0.5 and tested[1::2, :, 1::2].mean() > 0.5  # even and odd pairs alternate
    assert not tested[0::2, :, 1::2].any() and not tested[1::2, :, 0::2].any()
    assert set(np.unique(trace["replica"])) == {0, 1, 2, 3}
    saved = np.load(nm.files.path("pt_trace.npz"))
    assert list(saved["saved_cycle"]) == [0, 8, 16, 24]
    z = np.load(nm.files.path("pt_z.npz"))["z"]
    assert z.shape == (4, 4, 16, 16) and np.all(np.isfinite(z))
    assert nm.files.chains.exists()
    if pt_tie == "measured":  # the table: per level (top first) and scene pixel, the cold level at the floor
        v = saved["tie_variance"]
        assert v.shape == (4, 16 * 16) and np.all(np.isfinite(v)) and np.all(v > 0) and np.allclose(v[-1], v[-1, 0])
        assert np.all(v[:-1].mean(axis=1) > v[-1, 0])
    if pt_tie == "matched":  # two numbers per level (top first)
        w, m = saved["tie_variance"], saved["tie_shift"]
        assert w.shape == (4,) and m.shape == (4,) and np.all(np.isfinite(w)) and np.all(w > 0) and np.all(np.isfinite(m))


def test_tether_pt_starts_every_slot_at_its_own_prior_draw(prior_dir, synthetic, tmp_path):
    inputs, _ = synthetic
    nm = NovamacTetherPT(
        prior=prior_dir, out_dir=tmp_path, name="pt", **inputs, num_chains=4, tether_levels=4, tether_rho_start=1.0, num_integration_steps=2,
        nuisance_integration_steps=2, tether_prior_steps=2, pt_cycles=16, pt_burn=8, pt_period=4, pt_refresh_every=4, pt_fan_step=2, pt_save_every=8,
        pt_respace_rounds=1, pt_substeps=2, tether_shift_samples=2, tether_shift_sigmas=3, prior_offset_sigmas=8, prior_widths={"wcs": None},
        release_t={"psf": 0.2}, verbose=False, pt_start="prior", pt_start_steps=8,
    )  # fmt: skip
    trace = nm.sample()
    start = trace["start_loglik"]
    assert start.shape == (4,) and np.all(np.isfinite(start)) and len(np.unique(start)) == 4  # four different scenes
    z0 = np.load(nm.files.path("pt_z.npz"))["z"][0]
    assert np.all(np.isfinite(z0)) and np.all(np.isfinite(trace["loglik"]))
    with pytest.raises(ValueError, match="pt_start"):
        NovamacTetherPT(prior=prior_dir, out_dir=tmp_path, name="bad", **inputs, num_chains=4, tether_levels=4, verbose=False, pt_start="noise").sample()


def test_tether_pt_softened_likelihood(prior_dir, synthetic, tmp_path):
    """pt_soften > 0: the levels above the cold one read the data with a raised variance (HMC cycle, linear refresh,
    exchange); the run completes and the softening is recorded."""
    inputs, _ = synthetic
    nm = NovamacTetherPT(
        prior=prior_dir, out_dir=tmp_path, name="pt", **inputs, num_chains=4, tether_levels=4, tether_rho_start=1.0, num_integration_steps=2,
        nuisance_integration_steps=2, tether_prior_steps=2, pt_cycles=16, pt_burn=8, pt_period=4, pt_refresh_every=4, pt_fan_step=2, pt_save_every=8,
        pt_respace_rounds=1, pt_substeps=2, tether_shift_samples=2, tether_shift_sigmas=3, prior_offset_sigmas=8, prior_widths={"wcs": None},
        release_t={"psf": 0.2}, verbose=False, pt_soften=3.0, pt_pin_adapt=False,
    )  # fmt: skip
    trace = nm.sample()
    assert np.all(trace["pin"] == 30.0)  # without the adaptation the stand-in's strength stays at pt_pin
    assert float(trace["soften"]) == 3.0 and 0.0 < trace["soften_kept_top"] < 1.0 and int(trace["cycles_done"]) == 16
    for k in ("loglik", "logtie", "accept_prob", "rho", "step_size"):
        assert np.all(np.isfinite(trace[k])), k
    tested = np.isfinite(trace["exchange_log_ratio"])
    assert tested[0::2, :, 0::2].mean() > 0.5 and tested[1::2, :, 1::2].mean() > 0.5  # the softened test gives finite log ratios
    assert np.all(np.isfinite(np.load(nm.files.path("pt_z.npz"))["z"]))
    with pytest.raises(ValueError, match="pt_soften"):
        NovamacTetherPT(prior=prior_dir, out_dir=tmp_path, name="bad", **inputs, num_chains=4, tether_levels=4, verbose=False, pt_soften=-1.0).sample()
    with pytest.raises(ValueError, match="pt_soften_keep"):
        NovamacTetherPT(prior=prior_dir, out_dir=tmp_path, name="bad", **inputs, num_chains=4, tether_levels=4, verbose=False, pt_soften_keep=0.0).sample()
