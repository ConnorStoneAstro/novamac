"""
The hold kernel, the reverse-diffusion step and the linear refresh on small
problems with known answers (CPU, seconds).

The toy mirrors the real problem minus the nonlinearity: five coordinates,
the first four the "scene" and the last a non-scene coordinate,
    prior     scene: N(mu_p, sd_p^2 + sigma_t^2), non-scene: N(mu_p, sd_p^2)
    data      y = A x + n,  n ~ N(0, diag(sd_n^2))
with sigma_t = sigma_min (sigma_max / sigma_min)^t, the VE schedule. At every
t the prior and the posterior are Gaussian with known moments; the hold
samples the posterior at t = 0. Many independent chains are run and the test
is whether their final states are distributed like the exact posterior.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from novamac.ddsum import as_pair, dd_add
from novamac.hmc import (
    SCORE_FIELDS,
    adapt_step_size,
    fold_into_box,
    hutchinson_jj_diag,
    make_gauss_newton_fn,
    make_hold_runner,
    make_linear_gibbs_fn,
    make_reverse_diffusion_step,
    make_score_fn,
    make_target,
    settled_step_size,
)

D = 5
SIGMA_MIN, SIGMA_MAX = 0.01, 10.0
SCENE_IDX, NUIS_IDX = np.array([0, 1, 2, 3]), np.array([4])
TRACE_KEYS = {"logdensity", "loglik", "logprior", "accept_prob", "log_alpha", "divergent", "accept_prob_nuis", "log_alpha_nuis", "divergent_nuis"}


def sigma_fn(t):
    return SIGMA_MIN * (SIGMA_MAX / SIGMA_MIN) ** t


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    prior_mean = np.array([0.0, 1.0, -1.0, 2.0, 0.5], np.float32)
    prior_sd = np.array([1.0, 3.0, 0.3, 2.0, 1.0], np.float32)
    A = rng.normal(size=(D, D)).astype(np.float32)
    A[0, 1] += 2.0  # a strongly correlated pair
    noise_sd = np.array([0.5, 0.2, 1.0, 0.3, 0.8], np.float32)
    x_true = prior_mean + prior_sd * rng.normal(size=D).astype(np.float32)
    y = A @ x_true + noise_sd * rng.normal(size=D).astype(np.float32)
    scene_mask = np.array([1.0, 1.0, 1.0, 1.0, 0.0], np.float32)
    # the exact posterior at t = 0: the scene's prior is the one at sigma_min
    prior_var = prior_sd.astype(np.float64) ** 2 + SIGMA_MIN**2 * scene_mask
    prec = np.diag(1 / prior_var) + A.T @ np.diag(1 / noise_sd**2) @ A
    post_cov = np.linalg.inv(prec.astype(np.float64))
    post_mean = post_cov @ (A.T @ (y / noise_sd**2) + prior_mean / prior_var)
    A_j, y_j, pm_j, ps_j, ns_j, mask_j = (jnp.asarray(a) for a in (A, y, prior_mean, prior_sd, noise_sd, scene_mask))

    def log_lik(x, extra_var):
        return -0.5 * jnp.sum((y_j - A_j @ x) ** 2 / (ns_j**2 + extra_var))

    def log_prior(x, t):
        return -0.5 * jnp.sum((x - pm_j) ** 2 / (ps_j**2 + sigma_fn(t) ** 2 * mask_j))

    # the non-scene part of log_prior, exactly (the hold's reuse of the prior
    # across the non-scene move assumes it), and the likelihood with the
    # scene / the non-scene coordinate as a separate argument
    nuisance_log_prior = lambda x: -0.5 * (x[4] - pm_j[4]) ** 2 / ps_j[4] ** 2  # noqa: E731
    lik_scene = lambda s, n, ev: log_lik(jnp.concatenate([s, n]), ev)  # noqa: E731
    nuisance_log_lik = lambda n, s, ev: log_lik(jnp.concatenate([s, n]), ev)  # noqa: E731
    images = lambda x: A_j @ x  # noqa: E731
    target = make_target(log_lik, log_prior)
    target_scene = make_target(log_lik, log_prior, lik_scene=lik_scene, scene_idx=SCENE_IDX, nuisance_idx=NUIS_IDX)
    return dict(A=A, y=y, prior_mean=prior_mean, prior_sd=prior_sd, noise_sd=noise_sd, x_true=x_true, post_cov=post_cov,
                post_mean=post_mean, log_lik=log_lik, log_prior=log_prior, images=images, scene_mask=mask_j,
                nuisance_log_prior=nuisance_log_prior, nuisance_log_lik=nuisance_log_lik, target=target, target_scene=target_scene)  # fmt: skip


def hold_runner(toy, leapfrog, chunk, nuisance_steps=3, **kw):
    return make_hold_runner(toy["target_scene"], leapfrog, chunk, toy["scene_mask"], toy["nuisance_log_lik"], toy["nuisance_log_prior"],
                            nuisance_steps, SCENE_IDX, NUIS_IDX, **kw)  # fmt: skip


def test_hutchinson_matches_exact_jacobian_diagonal(toy):
    key = jax.random.key(1)
    x0 = jnp.asarray(toy["prior_mean"])
    jj = hutchinson_jj_diag(toy["images"], x0, np.arange(D), key, num_probes=1024, batch=64)
    exact = np.sum(toy["A"] ** 2, axis=1)
    assert np.allclose(np.asarray(jj), exact, rtol=0.2)


def test_gauss_newton_is_exact_on_decoupled_groups(toy):
    gn = make_gauss_newton_fn(toy["images"], [[i] for i in range(D)])
    w = jnp.asarray(1 / toy["noise_sd"] ** 2)
    curv = np.asarray(gn(jnp.asarray(toy["prior_mean"]), w))
    exact = np.diag(toy["A"].T @ np.diag(1 / toy["noise_sd"] ** 2) @ toy["A"])
    assert np.allclose(curv, exact, rtol=1e-4)


def test_adapt_step_size():
    eps = np.array([1.0, 1.0, 1.0])
    out = adapt_step_size(eps, np.array([0.2, 0.65, 0.95]), target=0.65, tol=0.05, down=0.5, up=2.0)
    assert np.allclose(out, [0.5, 1.0, 2.0])


def test_settled_step_size_is_the_median_of_the_steps_that_worked():
    # windows x chains; chain 0 alternates across a stability edge and ends on the raise,
    # chain 1 never reached the target, chain 2 reached it at two step sizes
    steps = np.array([[1.0, 4.0, 1.0], [1.4, 2.0, 0.5], [1.0, 1.0, 3.0], [1.4, 0.5, 1.5]])
    acc = np.array([[0.7, 0.1, 0.9], [0.0, 0.2, 0.1], [0.62, 0.3, 0.6], [0.01, 0.4, 0.2]])
    out = settled_step_size(steps, acc, current=np.array([1.96, 0.25, 0.75]), target=0.65, tol=0.05)
    assert np.allclose(out, [1.0, 0.25, 2.0])
    assert np.allclose(settled_step_size(steps[:1], acc[:1], [9.0, 9.0, 9.0], 0.65, 0.05), [1.0, 9.0, 1.0])


def test_fold_into_box_is_an_involution_with_momentum_parity():
    bound = 1.0
    mask = jnp.array([1.0, 1.0, 1.0, 1.0, 0.0])
    x = jnp.array([0.2, 1.5, -2.2, 4.2, 7.0])  # inside; one wall; one wall the other way; two walls; not a scene coordinate
    folded, flip = fold_into_box(x, bound, mask)
    assert np.allclose(np.asarray(folded), [0.2, 0.5, 0.2, 0.2, 7.0])
    assert np.asarray(flip).tolist() == [False, True, True, False, False]
    # reversibility: the folded point with the flipped momentum retraces the move
    x0, drift = 0.2, 4.0
    y, flip_y = fold_into_box(jnp.array([x0 + drift]), bound, jnp.ones(1))
    back, _ = fold_into_box(y - (-1.0 if flip_y[0] else 1.0) * drift, bound, jnp.ones(1))
    assert np.isclose(float(back[0]), x0)
    y, flip_y = fold_into_box(jnp.array([x0 + 1.3]), bound, jnp.ones(1))  # one wall: momentum flips
    back, _ = fold_into_box(y - (-1.0 if flip_y[0] else 1.0) * 1.3, bound, jnp.ones(1))
    assert np.isclose(float(back[0]), x0)
    # an infinite bound is a no-op
    same, flip_inf = fold_into_box(x, jnp.inf, mask)
    assert np.allclose(np.asarray(same), np.asarray(x)) and not np.any(np.asarray(flip_inf))


def test_reverse_diffusion_step_takes_the_prior_between_noise_levels(toy):
    """Samples of the toy's prior at sigma_a, taken to sigma_b by Heun steps
    of the reverse SDE, are samples of the prior at sigma_b on the scene
    coordinates, N(pm, ps^2 + sigma_b^2); the non-scene coordinate does not
    move, a step that does not lower sigma changes nothing, and a finite
    bound keeps the scene inside the box."""
    pm, ps, mask = toy["prior_mean"], toy["prior_sd"], toy["scene_mask"]
    prior_grad = jax.grad(toy["log_prior"])
    step = make_reverse_diffusion_step(prior_grad, sigma_fn, jnp.asarray(jnp.inf))
    C, n, t_a, t_b = 4000, 32, 0.6, 0.2
    sa, sb = float(sigma_fn(t_a)), float(sigma_fn(t_b))
    rng = np.random.default_rng(3)
    x0 = jnp.asarray(pm + np.sqrt(ps**2 + sa**2) * rng.normal(size=(C, D)), jnp.float32)
    ts = jnp.linspace(t_a, t_b, n + 1)

    def lower(key, x):
        body = lambda y, inp: (step(inp[0], y, inp[1], inp[2], mask), None)  # noqa: E731
        return jax.lax.scan(body, x, (jax.random.split(key, n), ts[:-1], ts[1:]))[0]

    x = np.asarray(jax.jit(jax.vmap(lower))(jax.random.split(jax.random.key(7), C), x0), np.float64)
    sd_b = np.sqrt(ps[:4].astype(np.float64) ** 2 + sb**2)
    assert np.all(np.abs(x[:, :4].mean(0) - pm[:4]) < 5 * sd_b / np.sqrt(C)), x[:, :4].mean(0)
    assert np.all(np.abs(x[:, :4].std(0) / sd_b - 1) < 0.05), x[:, :4].std(0) / sd_b
    assert np.array_equal(x[:, 4], np.asarray(x0, np.float64)[:, 4]), "the non-scene coordinate moved"
    key = jax.random.key(0)
    for t_prev, t in ((0.3, 0.3), (0.2, 0.5)):
        assert np.array_equal(np.asarray(step(key, x0[0], t_prev, t, mask)), np.asarray(x0[0])), "a step that does not lower sigma moved the state"
    boxed = make_reverse_diffusion_step(prior_grad, sigma_fn, jnp.asarray(1.5))
    y = jax.vmap(lambda k, x: boxed(k, x, t_a, t_b, mask))(jax.random.split(key, C), x0)
    assert np.all(np.abs(np.asarray(y)[:, :4]) <= 1.5 + 1e-5)


def full(pair):
    """A double-float total (hi, lo) as one float64 number."""
    return float(pair[0]) + float(pair[1])


def test_target_is_the_plain_posterior(toy):
    """log L(x) + log p_t(x) with the likelihood at no extra variance, and its
    gradient; the values come as double-float pairs."""
    x = jnp.asarray(toy["prior_mean"]) + 0.3
    for t in (0.0, 0.4):
        (val, (ll, lp, score)), force = toy["target"].value_and_grad(x, t)
        exact = jax.value_and_grad(lambda z: toy["log_lik"](z, 0.0) + toy["log_prior"](z, t))(x)
        assert full(val) == pytest.approx(float(exact[0]), rel=1e-5)
        assert full(ll) == pytest.approx(float(toy["log_lik"](x, 0.0)), rel=1e-5) and full(lp) == pytest.approx(float(toy["log_prior"](x, t)), rel=1e-5)
        np.testing.assert_allclose(np.asarray(force), np.asarray(exact[1]), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(np.asarray(score), np.asarray(jax.grad(toy["log_prior"])(x, t)), rtol=1e-5, atol=1e-6)
        ll_p, lp_p, g_ll, score_p = toy["target"].parts(x, t)
        np.testing.assert_allclose(np.asarray(g_ll + score_p), np.asarray(force), rtol=1e-6)
        assert float(ll_p) == float(ll[0]) and float(lp_p) == float(lp[0])  # parts gives the float32 values


def test_scene_only_force_matches_the_masked_gradient(toy):
    """A Target with lik_scene returns the same density and the same force on
    the scene coordinates as the full one, and only the prior's on the others."""
    x = jnp.asarray(toy["prior_mean"]) + 0.6
    (v_full, aux_full), g_full = toy["target"].value_and_grad(x, 0.3)
    (v_s, aux_s), g_s = toy["target_scene"].value_and_grad(x, 0.3)
    assert full(v_s) == pytest.approx(full(v_full), rel=1e-6)
    assert full(aux_s[0]) == pytest.approx(full(aux_full[0]), rel=1e-6)
    # the force = likelihood gradient (scene only in the scene target) + prior score (both)
    expected = (g_full - aux_full[2]) * toy["scene_mask"] + aux_full[2]
    np.testing.assert_allclose(np.asarray(g_s), np.asarray(expected), rtol=1e-5, atol=1e-6)


def test_cached_prior_reproduces_the_fresh_evaluation(toy):
    """The target evaluated with the prior's value and score handed in equals
    the fresh evaluation; and after a move of the non-scene coordinate, the
    old prior value with its non-scene part swapped and the old score on the
    scene still give the fresh density and the fresh force on the scene,
    which is how the hold reuses the prior across the non-scene transition."""
    target = toy["target_scene"]
    x = jnp.asarray(toy["prior_mean"]) + 0.6
    t0 = jnp.zeros(())
    fresh = target.value_and_grad(x, t0)
    lp, score = target.prior_vg(x, t0)
    cached = target.value_and_grad_cached(x, lp, score)
    for a, b in zip(jax.tree.leaves(fresh), jax.tree.leaves(cached)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-9)
    x_moved = x.at[4].add(0.7)
    lp_moved = dd_add(lp, as_pair(toy["nuisance_log_prior"](x_moved) - toy["nuisance_log_prior"](x)))
    (v_f, (ll_f, lp_f, _)), g_f = target.value_and_grad(x_moved, t0)
    (v_c, (ll_c, lp_c, _)), g_c = target.value_and_grad_cached(x_moved, lp_moved, score)
    assert full(v_c) == pytest.approx(full(v_f), rel=1e-5) and full(lp_c) == pytest.approx(full(lp_f), rel=1e-5)
    np.testing.assert_allclose(np.asarray(g_c)[:4], np.asarray(g_f)[:4], rtol=1e-5, atol=1e-6)


def test_hold_samples_the_exact_posterior(toy):
    """The hold kernel as Novamac.sample drives it: a Gauss-Newton mass, the
    step sizes adapted between chunks and then settled, every chain started
    at the prior mean. The final states follow the exact Gaussian posterior."""
    C, chunk, adapt_chunks, chunks = 384, 64, 4, 7
    run = hold_runner(toy, 5, chunk)
    gn = make_gauss_newton_fn(toy["images"], [[i] for i in range(D)])
    curv = np.asarray(gn(jnp.asarray(toy["prior_mean"]), jnp.asarray(1 / toy["noise_sd"] ** 2))) + 1 / toy["prior_sd"] ** 2
    inv_mass = jnp.asarray(1.0 / curv, jnp.float32)
    x = jnp.tile(jnp.asarray(toy["prior_mean"]), (C, 1))
    eps = {k: np.full(C, 0.5) for k in ("accept_prob", "accept_prob_nuis")}
    history = {k: ([], []) for k in eps}
    key = jax.random.key(0)
    for c in range(chunks):
        key, sub = jax.random.split(key)
        x, tr = run(jax.random.split(sub, C), x, jnp.asarray(eps["accept_prob"], jnp.float32), jnp.asarray(eps["accept_prob_nuis"], jnp.float32),
                    inv_mass, jnp.ones(D))  # fmt: skip
        assert set(tr) == TRACE_KEYS and all(np.asarray(v).shape == (C, chunk) for v in tr.values())
        assert np.all(np.isfinite(np.asarray(tr["logdensity"]))) and not np.any(np.asarray(tr["divergent"]))
        for k in eps:
            acc = np.asarray(tr[k]).mean(axis=1)
            if c < adapt_chunks:
                history[k][0].append(eps[k])
                history[k][1].append(acc)
                eps[k] = adapt_step_size(eps[k], acc, 0.65, 0.05, 0.5, 1.5)
            if c == adapt_chunks - 1:
                eps[k] = settled_step_size(history[k][0], history[k][1], eps[k], 0.65, 0.05)
    assert np.asarray(tr["accept_prob"]).mean() > 0.4 and np.asarray(tr["accept_prob_nuis"]).mean() > 0.4
    X = np.asarray(x, np.float64)
    L = np.linalg.cholesky(toy["post_cov"])
    Z = np.linalg.solve(L, (X - toy["post_mean"]).T).T  # whitened: should be N(0, I)
    assert np.all(np.abs(Z.mean(0)) < 5 / np.sqrt(C)), Z.mean(0)
    assert np.all(np.abs(Z.std(0) - 1) < 0.2), Z.std(0)
    r2 = np.sum(Z**2, axis=1)
    assert abs(np.mean(r2 < 5.0) - 0.584) < 0.1  # chi2_5 cdf at 5 ~ 0.584


def test_hold_trace_describes_the_returned_state(toy):
    """The logged density, likelihood and prior are those of the state a step
    returns, after the non-scene move and with the prior carried from step
    to step rather than re-evaluated; a frozen coordinate does not move."""
    C, n = 16, 8
    run = hold_runner(toy, 3, n)
    pm = toy["prior_mean"]
    x0 = jnp.tile(jnp.asarray(pm) + 0.5, (C, 1))
    active = jnp.array([1.0, 1.0, 0.0, 1.0, 1.0])
    x, tr = run(jax.random.split(jax.random.key(3), C), x0, jnp.full(C, 0.05), jnp.full(C, 0.3), jnp.full(D, 0.05), active)
    assert set(tr) == TRACE_KEYS
    assert np.asarray(tr["accept_prob"]).mean() > 0.2 and np.asarray(tr["accept_prob_nuis"]).mean() > 0.2
    assert (~np.isclose(np.asarray(x[:, 4]), float(pm[4] + 0.5))).any(), "no non-scene move was accepted"
    assert (~np.isclose(np.asarray(x[:, 0]), float(pm[0] + 0.5))).any(), "no scene move was accepted"
    assert np.array_equal(np.asarray(x[:, 2]), np.asarray(x0[:, 2])), "a frozen coordinate moved"
    ll_true = np.array([float(toy["log_lik"](x[c], 0.0)) for c in range(C)])
    lpr_true = np.array([float(toy["log_prior"](x[c], 0.0)) for c in range(C)])
    np.testing.assert_allclose(np.asarray(tr["loglik"])[:, -1], ll_true, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(np.asarray(tr["logprior"])[:, -1], lpr_true, rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(np.asarray(tr["logdensity"])[:, -1], ll_true + lpr_true, rtol=1e-4, atol=1e-3)


def test_walled_coordinate_samples_the_truncated_conditional(toy):
    """A reflecting wall on a non-scene coordinate: the chain never leaves the
    range and its draws are the conditional truncated to it."""
    from scipy import stats

    scene_mask = toy["scene_mask"]
    pm, ps, A, ns = toy["prior_mean"], toy["prior_sd"], toy["A"], toy["noise_sd"]
    # the conditional of x4 with the others held at the prior mean (the scene is frozen below)
    prec = np.sum(A[:, 4] ** 2 / ns**2) + 1 / ps[4] ** 2
    rest = np.array(pm, np.float64)
    rest[4] = 0.0
    mean = (np.sum(A[:, 4] * (toy["y"] - A @ rest) / ns**2) + pm[4] / ps[4] ** 2) / prec
    sd = prec**-0.5
    center, half = mean + 0.8 * sd, 1.0 * sd  # the range cuts both tails, the upper one harder
    n, C = 32, 64
    run = hold_runner(toy, 3, n, wall_idx=np.array([4]), wall_center=np.array([center], np.float32), wall_half=np.array([half], np.float32))
    x = jnp.tile(jnp.asarray(pm).at[4].set(center), (C, 1))
    active = 1.0 - scene_mask  # only the walled coordinate moves
    draws, key = [], jax.random.key(5)
    for _ in range(10):
        key, sub = jax.random.split(key)
        x, tr = run(jax.random.split(sub, C), x, jnp.full(C, 0.05), jnp.full(C, 1.2 * sd), jnp.ones(D), active)
        draws.append(np.asarray(x[:, 4], np.float64))
    assert np.allclose(np.asarray(x[:, :4]), pm[:4]), "the frozen coordinates stay put"
    draws = np.concatenate(draws[2:])
    assert np.all(np.abs(draws - center) <= half * (1 + 1e-5)), "never outside the walls"
    assert np.asarray(tr["accept_prob_nuis"]).mean() > 0.5, "reflection, not rejection, at the walls"
    ref = stats.truncnorm((center - half - mean) / sd, (center + half - mean) / sd, loc=mean, scale=sd)
    assert abs(draws.mean() - ref.mean()) < 5 * ref.std() / np.sqrt(len(draws))
    assert abs(draws.std() / ref.std() - 1) < 0.1
    assert stats.kstest(draws, ref.cdf).pvalue > 1e-3


def test_score_fn_reports_the_two_gradients(toy):
    C = 3
    x = jnp.asarray(np.tile(toy["prior_mean"] + 0.4, (C, 1)) + 0.1 * np.arange(C)[:, None], jnp.float32)
    inv_mass = jnp.asarray([0.5, 2.0, 1.0, 0.1, 3.0])
    scores, logdensity = make_score_fn(toy["target"], SCENE_IDX)(x, inv_mass)
    assert scores.shape == (C, len(SCORE_FIELDS)) and logdensity.shape == (C,)
    f = dict(zip(SCORE_FIELDS, np.asarray(scores).T))
    for c in range(C):
        gl = np.asarray(jax.grad(toy["log_lik"])(x[c], 0.0), np.float64)
        gp = np.asarray(jax.grad(toy["log_prior"])(x[c], 0.0), np.float64)
        m = np.asarray(inv_mass, np.float64)[:4]
        expected = {
            "lik_norm": np.linalg.norm(gl), "prior_norm": np.linalg.norm(gp), "lik_norm_scene": np.linalg.norm(gl[:4]),
            "prior_norm_scene": np.linalg.norm(gp[:4]), "lik_mnorm_scene": np.sqrt(np.sum(m * gl[:4] ** 2)),
            "prior_mnorm_scene": np.sqrt(np.sum(m * gp[:4] ** 2)), "cos_scene": gl[:4] @ gp[:4] / np.linalg.norm(gl[:4]) / np.linalg.norm(gp[:4]),
        }  # fmt: skip
        for k, v in expected.items():
            assert f[k][c] == pytest.approx(v, rel=1e-4, abs=1e-5), k
        assert float(logdensity[c]) == pytest.approx(float(toy["log_lik"](x[c], 0.0) + toy["log_prior"](x[c], 0.0)), rel=1e-5)


def test_linear_gibbs_draws_from_the_conditional():
    """A diagonal linear model: each 'image' pixel depends on one coordinate,
    so the linear refresh is an exact draw of the Gaussian conditional of the
    likelihood times the coordinates' (conjugate) Gaussian prior: every
    proposal is accepted, the draws match the exact posterior after one
    refresh, and the mean and covariance it reports are the posterior's. The
    extra variance of a chain adds to the noise variance of its pixels."""
    K = 4
    a = jnp.asarray([2.0, 0.5, 1.0, 3.0])
    y = jnp.asarray([1.0, -2.0, 0.5, 3.0])
    noise_sd = 0.3
    prior_mean = np.array([0.0, 1.0, -0.5, 2.0])
    prior_prec = np.array([0.05, 5.0, 0.0, 400.0])  # weak, comparable to the data, none, tighter than the data
    images = lambda x: a * x  # noqa: E731
    lin = {
        "idx": np.arange(K), "group": np.arange(K), "image": np.arange(K), "is_log": np.zeros(K, bool),
        "prior_mean": prior_mean, "prior_prec": prior_prec, "source": np.full(K, -1), "pix_image": np.arange(K), "n_images": K,
    }  # fmt: skip
    gibbs = make_linear_gibbs_fn(images, y, jnp.full(K, 1 / noise_sd**2), lin)
    C = 4000
    key = jax.random.key(0)
    x = jnp.zeros((C, K), jnp.float32)
    # the second half of the chains reads the data with a larger variance
    extra = np.zeros((C, K), np.float32)
    extra[C // 2 :] = [0.0, 0.2, 0.5, 0.01]
    x_new, frac, c_mean, c_cov = gibbs(jax.random.split(key, C), x, jnp.asarray(extra), jnp.ones(K))
    assert float(np.mean(np.asarray(frac))) > 0.99
    for half in (slice(0, C // 2), slice(C // 2, C)):
        like_prec = np.asarray(a) ** 2 / (noise_sd**2 + extra[half][0])
        like_mean = np.asarray(y) / np.asarray(a)
        post_prec = like_prec + prior_prec
        post_mean = (like_prec * like_mean + prior_prec * prior_mean) / post_prec
        assert np.allclose(np.asarray(c_mean)[half][0], post_mean, rtol=1e-3)
        assert np.allclose(np.diag(np.asarray(c_cov)[half][0]), 1 / post_prec, rtol=1e-3)
        draws = np.asarray(x_new, np.float64)[half]
        assert np.allclose(draws.mean(0), post_mean, atol=4 / np.sqrt(C / 2 * post_prec) + 0.02)
        assert np.allclose(draws.var(0), 1 / post_prec, rtol=0.15)


def test_linear_gibbs_noise_model_samples_the_conditional():
    """With a noise model the variance follows the image, floor + gain x
    image, so the conditional of a linear coordinate is not Gaussian and the
    refresh is a Metropolis-Hastings move with a state-dependent proposal.
    Two images of six pixels: a sky level (identity coordinate, Gaussian
    prior) and a flux on a profile over a base (log coordinate, flat-in-flux
    prior). After a few sweeps the chains follow the exact conditionals,
    worked out on a grid, and the moments the refresh reports are those of
    the conditional (the flux's on the whole real line: before the
    positivity constraint), from whatever state the chain is in, not those
    of its Gaussian proposal."""
    M = 6
    profile = jnp.asarray([0.05, 0.2, 0.4, 0.2, 0.1, 0.05])
    base = 8.0
    floor, gain = 2.0, 1.5
    d_sky = np.array([24.1, 13.2, 19.5, 30.3, 15.8, 21.0])
    d_src = np.array([9.5, 14.0, 22.5, 11.0, 13.5, 6.0])
    data = jnp.asarray(np.concatenate([d_sky, d_src]), jnp.float32)
    images = lambda x: jnp.concatenate([x[0] * jnp.ones(M), base + jnp.exp(x[1]) * profile])  # noqa: E731
    prior_mean, prior_prec = 20.0, 0.02
    lin = {
        "idx": np.arange(2), "group": np.arange(2), "image": np.arange(2), "is_log": np.array([False, True]),
        "prior_mean": np.array([prior_mean, 0.0]), "prior_prec": np.array([prior_prec, 0.0]), "prior_slope": np.array([0.0, 1.0]),
        "source": np.array([-1, 0]), "pix_image": np.repeat(np.arange(2), M), "n_images": 2,
    }  # fmt: skip
    noise = {"floor": np.full(2 * M, floor), "gain": np.full(2 * M, gain), "vmin": np.full(2 * M, 1e-3)}
    gibbs = make_linear_gibbs_fn(images, data, jnp.ones(2 * M), lin, noise=noise)
    C, sweeps = 4000, 12
    x = jnp.tile(jnp.asarray([15.0, np.log(10.0)], jnp.float32), (C, 1))
    key = jax.random.key(5)
    fracs = []
    for _ in range(sweeps):
        key, k = jax.random.split(key)
        x, frac, c_mean, c_cov = gibbs(jax.random.split(k, C), x, jnp.zeros((C, 2 * M)), jnp.ones(2))
        fracs.append(float(np.mean(np.asarray(frac))))
    assert 0.6 < fracs[-1] < 1.0, fracs  # a good proposal, but not the conditional itself

    def moments(grid, d, img):
        v = floor + gain * np.maximum(img(grid), 0.0)  # (grid, pixels)
        logp = -0.5 * np.sum((d - img(grid)) ** 2 / v + np.log(v), axis=1)
        return grid, logp

    g, logp = moments(np.linspace(5.0, 40.0, 20001), d_sky, lambda c: c[:, None] * np.ones(M))
    logp = logp - 0.5 * prior_prec * (g - prior_mean) ** 2
    p = np.exp(logp - logp.max()); p /= p.sum()  # noqa: E702
    sky_mean, sky_var = np.sum(p * g), np.sum(p * g**2) - np.sum(p * g) ** 2
    g, logp = moments(np.linspace(1e-3, 80.0, 40001), d_src, lambda c: base + c[:, None] * np.asarray(profile))
    p = np.exp(logp - logp.max()); p /= p.sum()  # noqa: E702
    flux_mean, flux_var = np.sum(p * g), np.sum(p * g**2) - np.sum(p * g) ** 2
    draws = np.asarray(x, np.float64)
    sky, flux = draws[:, 0], np.exp(draws[:, 1])
    assert abs(sky.mean() - sky_mean) < 5 * np.sqrt(sky_var / C) and abs(sky.var() / sky_var - 1) < 0.1, (sky.mean(), sky_mean, sky.var(), sky_var)
    assert abs(flux.mean() - flux_mean) < 5 * np.sqrt(flux_var / C) and abs(flux.var() / flux_var - 1) < 0.1, (flux.mean(), flux_mean, flux.var(), flux_var)
    # the reported moments: the conditional's, for every chain (the weighted least squares of a chain's current
    # weights is off by up to a tenth of the width here)
    g, logp = moments(np.linspace(-35.0, 120.0, 160001), d_src, lambda c: base + c[:, None] * np.asarray(profile))
    p = np.exp(logp - logp.max()); p /= p.sum()  # noqa: E702
    free_mean, free_var = np.sum(p * g), np.sum(p * g**2) - np.sum(p * g) ** 2
    c_mean, c_cov = np.asarray(c_mean, np.float64), np.asarray(c_cov, np.float64)
    assert np.all(np.abs(c_mean[:, 0] - sky_mean) < 0.01 * np.sqrt(sky_var)) and np.allclose(c_cov[:, 0, 0], sky_var, rtol=0.02)
    assert np.all(np.abs(c_mean[:, 1] - free_mean) < 0.01 * np.sqrt(free_var)) and np.allclose(c_cov[:, 1, 1], free_var, rtol=0.03)
    assert np.all(c_cov[:, 0, 1] == 0)  # the two coordinates are of different images


def test_linear_gibbs_ridge_is_per_coordinate():
    """Precisions 1e-5 and 1e6 on the free coordinates beside a frozen one
    (placeholder 1 on the diagonal): the ridge is 1e-6 x each coordinate's
    own precision, so the reported conditional is the likelihood's for both
    (a ridge of 1e-6 x the mean diagonal would pull the weak one to zero),
    the frozen coordinate stays put and every refresh is accepted."""
    K = 3
    a = jnp.asarray([1000.0, 1.0, 1.0])
    y = jnp.asarray([500.0, 0.7, 2.0])
    w = jnp.asarray([1.0, 1e-5, 1.0])
    lin = {
        "idx": np.arange(K), "group": np.arange(K), "image": np.arange(K), "is_log": np.zeros(K, bool),
        "prior_mean": np.zeros(K), "prior_prec": np.zeros(K), "source": np.full(K, -1), "pix_image": np.arange(K), "n_images": K,
    }  # fmt: skip
    gibbs = make_linear_gibbs_fn(lambda x: a * x, y, w, lin, extra_jitter=1e-6)
    C = 4000
    active = jnp.asarray([1.0, 1.0, 0.0])
    x0 = jnp.zeros((C, K), jnp.float32).at[:, 2].set(5.0)
    x, frac, c_mean, c_cov = gibbs(jax.random.split(jax.random.key(1), C), x0, jnp.zeros((C, K)), active)
    assert np.allclose(np.asarray(c_mean)[0, :2], [0.5, 0.7], rtol=1e-4)
    assert np.allclose(np.diag(np.asarray(c_cov)[0])[:2], [1e-6, 1e5], rtol=1e-4)
    draws = np.asarray(x, np.float64)
    assert np.all(draws[:, 2] == 5.0)
    assert float(np.mean(np.asarray(frac))) > 0.99
    assert abs(draws[:, 1].mean() - 0.7) < 4 * np.sqrt(1e5 / C) and abs(draws[:, 1].var() / 1e5 - 1.0) < 0.1


def test_linear_gibbs_flat_flux_prior_draws_the_truncated_conditional():
    """A log coordinate with prior_slope 1 (flat in the physical value): the
    prior ratio cancels the Jacobian, so every positive proposal is accepted
    and the draws are the likelihood conditional N(y, 1) truncated at zero,
    wherever the chain started (here far down the low-flux tail)."""
    from scipy.stats import truncnorm

    y = jnp.asarray([0.3, 1.5, 6.0])
    K = 3
    lin = {
        "idx": np.arange(K), "group": np.arange(K), "image": np.arange(K), "is_log": np.ones(K, bool),
        "prior_mean": np.zeros(K), "prior_prec": np.zeros(K), "prior_slope": np.ones(K), "source": np.zeros(K, int),
        "pix_image": np.arange(K), "n_images": K,
    }  # fmt: skip
    gibbs = make_linear_gibbs_fn(lambda x: jnp.exp(x), y, jnp.ones(K), lin)
    C = 20000
    x = jnp.full((C, K), -12.0, jnp.float32)
    x, frac, c_mean, _ = gibbs(jax.random.split(jax.random.key(2), C), x, jnp.zeros((C, K)), jnp.ones(K))
    assert np.allclose(np.asarray(c_mean)[0], np.asarray(y), rtol=1e-4)
    moved = np.asarray(x) > -11.0
    p_pos = 1 - truncnorm.cdf(0, -np.inf, np.inf, loc=np.asarray(y))
    assert np.allclose(moved.mean(0), p_pos, atol=0.015), "one refresh accepts exactly the positive proposals"
    flux = np.exp(np.asarray(x, np.float64))
    for k in range(K):
        t = truncnorm(-float(y[k]), np.inf, loc=float(y[k]))
        f = flux[moved[:, k], k]
        assert abs(f.mean() - t.mean()) < 5 * t.std() / np.sqrt(len(f))
        assert abs(f.std() / t.std() - 1) < 0.05
