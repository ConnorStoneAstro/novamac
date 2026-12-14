"""
The annealing machinery on small problems with known answers (CPU, seconds).

The toy anneal mirrors the real problem minus the nonlinearity:
    prior     x ~ N(mu_p, diag(sd_p^2)),  annealed: N(mu_p, diag(sd_p^2 + sigma_t^2))
    data      y = A x + n,  n ~ N(0, diag(sd_n^2))
    annealed likelihood: N(y; A x, diag(sd_n^2 + sigma_t^2 * diag(A A^T)))
with sigma_t = sigma_min (sigma_max / sigma_min)^t, the VE schedule. At t = 0
the posterior is Gaussian with known mean and covariance. Many independent
chains are run and only their final states are kept; the test is whether
those final states are distributed like the exact posterior.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from novamac.hmc import (
    adapt_step_size,
    fold_into_box,
    hutchinson_jj_diag,
    make_broadening_fn,
    make_chunk_runner,
    make_gauss_newton_fn,
    make_linear_gibbs_fn,
    make_predictor_runner,
    make_target,
    release_inverse_mass,
    settled_step_size,
    strided_pixel_groups,
)

D = 5
SIGMA_MIN, SIGMA_MAX = 0.01, 10.0


def sigma_fn(t):
    return SIGMA_MIN * (SIGMA_MAX / SIGMA_MIN) ** t


def broaden_fn(t):
    return sigma_fn(t) ** 2  # linear model: the delta method is exact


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
    prec = np.diag(1 / prior_sd**2) + A.T @ np.diag(1 / noise_sd**2) @ A
    post_cov = np.linalg.inv(prec.astype(np.float64))
    post_mean = post_cov @ (A.T @ (y / noise_sd**2) + prior_mean / prior_sd**2)
    A_j, y_j, pm_j, ps_j, ns_j = (jnp.asarray(a) for a in (A, y, prior_mean, prior_sd, noise_sd))

    def log_lik(x, extra_var):
        return -0.5 * jnp.sum((y_j - A_j @ x) ** 2 / (ns_j**2 + extra_var))

    def log_prior(x, t):
        return -0.5 * jnp.sum((x - pm_j) ** 2 / (ps_j**2 + sigma_fn(t) ** 2))

    images = lambda x: A_j @ x  # noqa: E731
    return dict(A=A, y=y, prior_mean=prior_mean, prior_sd=prior_sd, noise_sd=noise_sd, x_true=x_true, post_cov=post_cov,
                post_mean=post_mean, log_lik=log_lik, log_prior=log_prior, images=images)  # fmt: skip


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


def test_adapt_step_size_and_release_mass():
    eps = np.array([1.0, 1.0, 1.0])
    out = adapt_step_size(eps, np.array([0.2, 0.65, 0.95]), target=0.65, tol=0.05, down=0.5, up=2.0)
    assert np.allclose(out, [0.5, 1.0, 2.0])
    assert np.allclose(release_inverse_mass(np.array([4.0, 0.0, -1.0]), np.array([9.0, 9.0, 9.0])), [0.25, 9.0, 9.0])


def test_settled_step_size_is_the_median_of_the_steps_that_worked():
    # windows x chains; chain 0 alternates across a stability edge and ends on the raise,
    # chain 1 never reached the target, chain 2 reached it at two step sizes
    steps = np.array([[1.0, 4.0, 1.0], [1.4, 2.0, 0.5], [1.0, 1.0, 3.0], [1.4, 0.5, 1.5]])
    acc = np.array([[0.7, 0.1, 0.9], [0.0, 0.2, 0.1], [0.62, 0.3, 0.6], [0.01, 0.4, 0.2]])
    out = settled_step_size(steps, acc, current=np.array([1.96, 0.25, 0.75]), target=0.65, tol=0.05)
    assert np.allclose(out, [1.0, 0.25, 2.0])
    assert np.allclose(settled_step_size(steps[:1], acc[:1], [9.0, 9.0, 9.0], 0.65, 0.05), [1.0, 9.0, 1.0])


def test_walled_coordinate_samples_the_truncated_conditional(toy):
    """A reflecting wall on a non-scene coordinate: the chain never leaves the
    range and its draws are the conditional truncated to it."""
    from scipy import stats

    scene_mask = jnp.array([1.0, 1.0, 1.0, 1.0, 0.0])
    pm, ps, A, ns = toy["prior_mean"], toy["prior_sd"], toy["A"], toy["noise_sd"]
    target = make_target(toy["log_lik"], toy["log_prior"], sigma_fn, scene_mask, tweedie=False)
    nuisance_log_prior = lambda x: -0.5 * (x[4] - pm[4]) ** 2 / ps[4] ** 2  # noqa: E731
    # the conditional of x4 with the others held at the prior mean (the scene is never released below)
    jj = np.sum(A**2, axis=1)
    var = ns**2 + broaden_fn(0.0) * jj
    prec = np.sum(A[:, 4] ** 2 / var) + 1 / ps[4] ** 2
    rest = np.array(pm, np.float64)
    rest[4] = 0.0
    mean = (np.sum(A[:, 4] * (toy["y"] - A @ rest) / var) + pm[4] / ps[4] ** 2) / prec
    sd = prec**-0.5
    center, half = mean + 0.8 * sd, 1.0 * sd  # the range cuts both tails, the upper one harder
    n, C = 32, 64
    runner = make_chunk_runner(target, broaden_fn, sigma_fn, 3, n, 0.0, 0.0, nuisance_log_prior=nuisance_log_prior, nuisance_steps=3,
                               wall_idx=np.array([4]), wall_center=np.array([center], np.float32), wall_half=np.array([half], np.float32))  # fmt: skip
    x = jnp.tile(jnp.asarray(pm).at[4].set(center), (C, 1))
    t_release = jnp.where(scene_mask > 0, -jnp.inf, jnp.inf)  # only the walled coordinate moves
    zeros, draws, key = jnp.zeros(n, jnp.float32), [], jax.random.key(5)
    for _ in range(10):
        key, sub = jax.random.split(key)
        x, tr = runner(jax.random.split(sub, C), x, jnp.full(C, 0.05), jnp.full(C, 1.2 * sd), jnp.ones(D), zeros, zeros, jnp.asarray(jj, jnp.float32),
                       t_release, scene_mask)  # fmt: skip
        draws.append(np.asarray(x[:, 4], np.float64))
    assert np.allclose(np.asarray(x[:, :4]), pm[:4]), "the unreleased coordinates stay put"
    draws = np.concatenate(draws[2:])
    assert np.all(np.abs(draws - center) <= half * (1 + 1e-5)), "never outside the walls"
    assert np.asarray(tr["accept_prob_nuis"]).mean() > 0.5, "reflection, not rejection, at the walls"
    ref = stats.truncnorm((center - half - mean) / sd, (center + half - mean) / sd, loc=mean, scale=sd)
    assert abs(draws.mean() - ref.mean()) < 5 * ref.std() / np.sqrt(len(draws))
    assert abs(draws.std() / ref.std() - 1) < 0.1
    assert stats.kstest(draws, ref.cdf).pvalue > 1e-3


def test_strided_pixel_groups_partition():
    idx = np.arange(100, 164)  # an 8x8 grid of flat indices
    groups = strided_pixel_groups(idx, (8, 8), 4)
    assert len(groups) == 16
    assert sorted(np.concatenate(groups).tolist()) == idx.tolist()
    rows, cols = np.divmod(groups[0] - 100, 8)
    assert np.all(rows % 4 == 0) and np.all(cols % 4 == 0)


def test_target_tweedie_shift_vanishes_at_t0(toy):
    target = make_target(toy["log_lik"], toy["log_prior"], sigma_fn, jnp.ones(D, jnp.float32), tweedie=True)
    x = jnp.asarray(toy["prior_mean"]) + 0.3
    assert np.allclose(np.asarray(target.denoise(x, 0.0)), np.asarray(x))
    (val, (ll, lp, score)), force = target.value_and_grad(x, 0.0, broaden_fn(0.0))
    exact = jax.value_and_grad(lambda z: toy["log_lik"](z, broaden_fn(0.0)) + toy["log_prior"](z, 0.0))(x)
    assert np.isclose(float(val), float(exact[0]), rtol=1e-5)
    assert np.allclose(np.asarray(force), np.asarray(exact[1]), rtol=1e-4, atol=1e-5)
    # at t > 0 the Tweedie map on a Gaussian prior is the linear shrinkage toward the prior mean
    t = 0.5
    s2 = sigma_fn(t) ** 2
    expected = x + s2 * (-(x - toy["prior_mean"]) / (toy["prior_sd"] ** 2 + s2))
    assert np.allclose(np.asarray(target.denoise(x, t)), expected, rtol=1e-4)


def _run_anneal(toy, chains, warmup, anneal, chunk, leapfrog, seed=0, t_freeze=0.3, predictor=True):
    """The schedule, chunked runner, step-size search and adaptation as Novamac.sample uses them."""
    t_start = float(np.log(2.0 / SIGMA_MIN) / np.log(SIGMA_MAX / SIGMA_MIN))
    ts = np.concatenate([np.full(warmup, t_start), t_start * (1 - np.arange(1, anneal + 1) / anneal), np.zeros(1)]).astype(np.float32)
    ts_prev = np.concatenate([[ts[0]], ts[:-1]])
    total = len(ts)
    bounds = [(s, min(s + chunk, total)) for s in range(0, total, chunk)]
    t_release = np.full(D, np.inf, np.float32)
    t_release[4] = t_freeze
    scene_mask = np.ones(D, np.float32)
    scene_mask[4] = 0.0  # a non-diffused ("nuisance") coordinate: the predictor leaves it, HMC moves it once released
    target = make_target(toy["log_lik"], toy["log_prior"], sigma_fn, scene_mask, tweedie=True)
    gn = make_gauss_newton_fn(toy["images"], [[i] for i in range(D)])
    curv = np.asarray(gn(jnp.asarray(toy["prior_mean"]), jnp.asarray(1 / toy["noise_sd"] ** 2))) + 1 / toy["prior_sd"] ** 2
    inv_mass0 = 1.0 / curv
    jj = jnp.asarray(np.sum(toy["A"] ** 2, axis=1), jnp.float32)
    x0 = jnp.asarray(toy["prior_mean"]).at[4].set(float(toy["x_true"][4]))
    positions = jnp.tile(x0, (chains, 1))
    runners = {n: make_chunk_runner(target, broaden_fn, sigma_fn, leapfrog, n, 0.5, 0.0, predictor=predictor) for n in {b - a for a, b in bounds} | {1}}
    dev = lambda a: jnp.asarray(a, jnp.float32)  # noqa: E731
    run = lambda n, keys, x, eps, t_arr, tp_arr: runners[n](keys, x, dev(eps), dev(eps), dev(inv_mass0), dev(t_arr), dev(tp_arr), jj, dev(t_release), dev(scene_mask))  # noqa: E731
    key = jax.random.key(seed)
    step_size = np.full(chains, 0.1)
    direction = np.zeros(chains)
    done = np.zeros(chains, bool)
    for _ in range(30):
        key, k = jax.random.split(key)
        _, tr = run(1, jax.random.split(k, chains), positions, step_size, [t_start], [t_start])
        acc = np.asarray(tr["accept_prob"])[:, 0]
        new_dir = np.where(acc > 0.5, 1.0, -1.0)
        done |= (direction != 0) & (new_dir != direction)
        direction = np.where(done, direction, new_dir)
        step_size = np.where(done, step_size, step_size * np.where(direction > 0, 2.0, 0.5))
        if done.all():
            break
    frozen_moved = False
    for s0, s1 in bounds:
        key, k = jax.random.split(key)
        before = np.asarray(positions[:, 4])
        positions, tr = run(s1 - s0, jax.random.split(k, chains), positions, step_size, ts[s0:s1], ts_prev[s0:s1])
        moved = not np.allclose(np.asarray(positions[:, 4]), before)
        if ts[s1 - 1] > t_freeze:
            assert not moved, "a frozen coordinate moved"
        frozen_moved |= moved
        assert np.all(np.isfinite(np.asarray(tr["logdensity"])))
        acceptance = np.asarray(tr["accept_prob"]).mean(axis=1)
        step_size = adapt_step_size(step_size, acceptance, 0.65, 0.05, 0.5 if s1 <= warmup else 0.7, 1.5 if s1 <= warmup else 1.1)
    assert frozen_moved, "the released coordinate never moved"
    return np.asarray(positions, np.float64)


def test_annealed_final_states_match_exact_posterior(toy):
    C = 384
    X = _run_anneal(toy, chains=C, warmup=64, anneal=256, chunk=64, leapfrog=5)
    L = np.linalg.cholesky(toy["post_cov"])
    Z = np.linalg.solve(L, (X - toy["post_mean"]).T).T  # whitened: should be N(0, I)
    assert np.all(np.abs(Z.mean(0)) < 5 / np.sqrt(C)), Z.mean(0)
    assert np.all(np.abs(Z.std(0) - 1) < 0.2), Z.std(0)
    r2 = np.sum(Z**2, axis=1)
    assert abs(np.mean(r2 < 5.0) - 0.584) < 0.1  # chi2_5 cdf at 5 ~ 0.584


def test_linear_gibbs_draws_from_the_conditional():
    """A diagonal linear model: each 'image' pixel depends on one coordinate,
    so the Gibbs refresh is an exact draw of the Gaussian conditional of the
    likelihood times the coordinates' (conjugate) Gaussian prior: every
    proposal is accepted, the draws match the exact posterior after one
    refresh, and the mean and covariance it reports are the posterior's."""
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
    gibbs = make_linear_gibbs_fn(images, y, jnp.full(K, 1 / noise_sd**2), lambda t: 0.0 * t, lin)
    C = 4000
    key = jax.random.key(0)
    x = jnp.zeros((C, K), jnp.float32)
    x_new, frac, c_mean, c_cov = gibbs(jax.random.split(key, C), x, 0.0, jnp.zeros(K), jnp.ones(K))
    like_prec = np.asarray(a) ** 2 / noise_sd**2
    like_mean = np.asarray(y) / np.asarray(a)
    post_prec = like_prec + prior_prec
    post_mean = (like_prec * like_mean + prior_prec * prior_mean) / post_prec
    assert np.allclose(np.asarray(c_mean)[0], post_mean, rtol=1e-3)
    assert np.allclose(np.diag(np.asarray(c_cov)[0]), 1 / post_prec, rtol=1e-3)
    assert float(np.mean(np.asarray(frac))) > 0.99
    draws = np.asarray(x_new, np.float64)
    assert np.allclose(draws.mean(0), post_mean, atol=4 / np.sqrt(C * post_prec) + 0.02)
    assert np.allclose(draws.var(0), 1 / post_prec, rtol=0.15)


def test_linear_gibbs_noise_model_samples_the_conditional():
    """With a noise model the variance follows the image, floor + gain x
    image, so the conditional of a linear coordinate is not Gaussian and the
    refresh is a Metropolis-Hastings move with a state-dependent proposal.
    Two images of six pixels: a sky level (identity coordinate, Gaussian
    prior) and a flux on a profile over a base (log coordinate, flat-in-flux
    prior). After a few sweeps the chains follow the exact conditionals,
    worked out on a grid; the Gaussian of fixed weights alone would not (its
    mean is off by more than the tolerance)."""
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
    gibbs = make_linear_gibbs_fn(images, data, jnp.ones(2 * M), lambda t: 0.0 * t, lin, noise=noise)
    C, sweeps = 4000, 12
    x = jnp.tile(jnp.asarray([15.0, np.log(10.0)], jnp.float32), (C, 1))
    key = jax.random.key(5)
    fracs = []
    for _ in range(sweeps):
        key, k = jax.random.split(key)
        x, frac, c_mean, _ = gibbs(jax.random.split(k, C), x, 0.0, jnp.zeros(2 * M), jnp.ones(2))
        fracs.append(float(np.mean(np.asarray(frac))))
    assert 0.6 < fracs[-1] < 1.0, fracs  # a good proposal, but not the conditional itself

    def moments(grid, d, img):
        v = floor + gain * img(grid)  # (grid, pixels)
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
    # the proposal's own mean (the weighted least squares of the current weights) is not the conditional's
    assert abs(float(np.mean(np.asarray(c_mean)[:, 0])) - sky_mean) > 5 * np.sqrt(sky_var / C)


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


def test_broadening_is_zero_at_t0():
    class SDE:
        sigma_min, sigma_max = 0.01, 10.0

    broaden = make_broadening_fn(SDE(), data_std=1.0)
    assert float(broaden(0.0)) == 0.0
    assert float(broaden(0.3)) > 0.0


def test_linear_gibbs_ridge_is_per_coordinate():
    """Precisions 1e-5 and 1e6 on the free coordinates beside a frozen one
    (placeholder 1 on the diagonal): the ridge is 1e-6 x each coordinate's
    own precision, so the reported conditional is the likelihood's for both
    (a ridge of 1e-6 x the mean diagonal pulled the weak one to zero), the
    frozen coordinate stays put and every refresh is accepted."""
    K = 3
    a = jnp.asarray([1000.0, 1.0, 1.0])
    y = jnp.asarray([500.0, 0.7, 2.0])
    w = jnp.asarray([1.0, 1e-5, 1.0])
    lin = {
        "idx": np.arange(K), "group": np.arange(K), "image": np.arange(K), "is_log": np.zeros(K, bool),
        "prior_mean": np.zeros(K), "prior_prec": np.zeros(K), "source": np.full(K, -1), "pix_image": np.arange(K), "n_images": K,
    }  # fmt: skip
    gibbs = make_linear_gibbs_fn(lambda x: a * x, y, w, lambda t: 0.0 * t, lin, extra_jitter=1e-6)
    C = 4000
    active = jnp.asarray([1.0, 1.0, 0.0])
    x0 = jnp.zeros((C, K), jnp.float32).at[:, 2].set(5.0)
    x, frac, c_mean, c_cov = gibbs(jax.random.split(jax.random.key(1), C), x0, 0.0, jnp.zeros(K), active)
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
    gibbs = make_linear_gibbs_fn(lambda x: jnp.exp(x), y, jnp.ones(K), lambda t: 0.0 * t, lin)
    C = 20000
    x = jnp.full((C, K), -12.0, jnp.float32)
    x, frac, c_mean, _ = gibbs(jax.random.split(jax.random.key(2), C), x, 0.0, jnp.zeros(K), jnp.ones(K))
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


def test_nuisance_step_trace_describes_the_returned_state(toy):
    """With the non-scene sub-step on, the logged density must be that of the
    state the step returns, after an accepted nuisance move."""
    scene_mask = jnp.array([1.0, 1.0, 1.0, 1.0, 0.0])
    pm, ps = toy["prior_mean"], toy["prior_sd"]
    target = make_target(toy["log_lik"], toy["log_prior"], sigma_fn, scene_mask, tweedie=False)
    nuisance_log_prior = lambda x: -0.5 * (x[4] - pm[4]) ** 2 / ps[4] ** 2  # the t = 0 prior of the nuisance coordinate  # noqa: E731
    runner = make_chunk_runner(target, broaden_fn, sigma_fn, 3, 8, 0.0, 0.0, nuisance_log_prior=nuisance_log_prior, nuisance_steps=3)
    C = 16
    x0 = jnp.tile(jnp.asarray(pm) + 0.5, (C, 1))
    jj = jnp.asarray(np.sum(toy["A"] ** 2, axis=1), jnp.float32)
    zeros = jnp.zeros(8, jnp.float32)
    x, tr = runner(jax.random.split(jax.random.key(3), C), x0, jnp.full(C, 0.05), jnp.full(C, 0.3), jnp.full(D, 0.05), zeros, zeros, jj,
                   jnp.full(D, jnp.inf), scene_mask)  # fmt: skip
    assert np.asarray(tr["accept_prob_nuis"]).mean() > 0.2
    moved = ~np.isclose(np.asarray(x[:, 4]), float(pm[4] + 0.5))
    assert moved.any(), "no nuisance move was accepted"
    ev = broaden_fn(0.0) * jj  # the toy's own broadening (sigma_min^2 at t = 0), as the runner used it
    lp_true = np.array([float(toy["log_lik"](x[c], ev) + toy["log_prior"](x[c], 0.0)) for c in range(C)])
    assert np.allclose(np.asarray(tr["logdensity"])[:, -1], lp_true, rtol=1e-4, atol=1e-3)
    assert np.allclose(np.asarray(tr["loglik"])[:, -1], [float(toy["log_lik"](x[c], ev)) for c in range(C)], rtol=1e-4, atol=1e-3)


def test_renoise_move_keeps_a_gaussian_target_invariant():
    """A Gaussian prior on x_t: clean pixels ~ N(0, 1), so x_t ~ N(0, 1 + sigma^2),
    the Tweedie estimate is x / (1 + sigma^2) and the clean scene scatters by
    sigma^2 / (1 + sigma^2) about it (the residual variance with s = 1). With
    that residual the re-noise proposal is the exact Gibbs move and is always
    accepted; many moves on many chains must leave the N(0, 1 + sigma^2)
    marginal in place and relax a cold start to it. Without the residual the
    proposal contracts onto the Tweedie estimate and is mostly rejected."""
    from novamac.hmc import Target, make_renoise_fn

    sigma = 0.8
    dim, n_scene, chains, moves = 6, 4, 2000, 20
    scene_mask = jnp.asarray([1.0] * n_scene + [0.0] * (dim - n_scene))
    sigma_fn = lambda t: sigma  # noqa: E731
    var_t = 1.0 + sigma**2
    log_prior = lambda x, t: -0.5 * jnp.sum(scene_mask * x**2) / var_t  # noqa: E731
    log_lik = lambda x, ev: 0.0 * jnp.sum(x)  # noqa: E731
    target = Target(log_lik, log_prior, sigma_fn, scene_mask, tweedie=True)
    residual = lambda t: sigma**2 / var_t  # noqa: E731  (var(clean | x_t) for s = 1)
    renoise = make_renoise_fn(target, lambda t: 0.0, sigma_fn, scene_mask, residual)
    key = jax.random.key(3)
    # start far from the target: every scene pixel at +4
    x0 = jnp.concatenate([jnp.full((chains, n_scene), 4.0), jnp.ones((chains, dim - n_scene))], axis=1)
    x, accepted = x0, []
    for _ in range(moves):
        key, k = jax.random.split(key)
        x, acc, log_alpha, _, parts = renoise(jax.random.split(k, chains), x, 0.5, jnp.zeros(1))
        assert bool(jnp.all(jnp.isfinite(log_alpha))) and parts.shape == (chains, 3)
        assert np.allclose(np.asarray(parts).sum(axis=1), np.asarray(log_alpha), atol=1e-3)
        accepted.append(float(acc.mean()))
    scene = np.asarray(x[:, :n_scene])
    assert min(accepted) > 0.95, "the Gibbs proposal is (numerically) always accepted"
    assert abs(scene.mean()) < 0.05, "relaxed from the cold start"
    assert abs(scene.var() / var_t - 1.0) < 0.05, "the marginal of x_t is N(0, 1 + sigma^2)"
    assert np.allclose(np.asarray(x[:, n_scene:]), 1.0), "non-scene coordinates untouched"
    # the bare re-noise (no residual scatter) is a valid but poor proposal
    bare = make_renoise_fn(target, lambda t: 0.0, sigma_fn, scene_mask)
    key, k = jax.random.split(key)
    _, acc, _, _, _ = bare(jax.random.split(k, chains), x, 0.5, jnp.zeros(1))
    assert float(acc.mean()) < 0.8


def test_scalar_jacobian_is_exact_for_an_isotropic_gaussian_prior(toy):
    """For a Gaussian prior of scale s_a the denoiser's Jacobian is
    s_a^2 / (sigma_t^2 + s_a^2) I, so the "scalar" force equals the "exact"
    one (and differs from the "identity" one where sigma_t is large)."""
    s_a = 1.5
    mu = jnp.asarray(toy["prior_mean"])

    def log_prior(x, t):
        return -0.5 * jnp.sum((x - mu) ** 2 / (s_a**2 + sigma_fn(t) ** 2))

    mask = jnp.ones(D)
    targets = {
        j: make_target(toy["log_lik"], log_prior, sigma_fn, mask, True, j, None, s_a if j == "scalar" else None)
        for j in ("identity", "scalar", "exact")
    }
    x = jnp.asarray(toy["x_true"]) + 0.3
    for t in (1.0, 0.7, 0.4, 0.1):
        parts = {j: targets[j].parts(x, t, broaden_fn(t)) for j in targets}
        for j in ("scalar", "exact"):  # same density whatever the force
            assert np.allclose(parts[j][0], parts["identity"][0]) and np.allclose(parts[j][1], parts["identity"][1])
        g_scalar, g_exact, g_id = (np.asarray(parts[j][2]) for j in ("scalar", "exact", "identity"))
        assert np.allclose(g_scalar, g_exact, rtol=1e-4, atol=1e-5), (t, g_scalar, g_exact)
        factor = s_a**2 / (sigma_fn(t) ** 2 + s_a**2)
        assert np.allclose(g_scalar, factor * g_id, rtol=1e-5)
        assert float(targets["scalar"].jacobian_factor(t)) == pytest.approx(factor, rel=1e-5)
    with pytest.raises(ValueError):
        make_target(toy["log_lik"], log_prior, sigma_fn, mask, True, "scalar")
    with pytest.raises(ValueError):
        make_target(toy["log_lik"], log_prior, sigma_fn, mask, True, "bogus")


def test_tabulated_variance_reproduces_the_formula_it_was_tabulated_from(toy):
    """A (sigma, v) table of the Gaussian-prior residual variance gives the
    formula's broadening, mean correction and scalar Jacobian back; the
    Jacobian factor that goes with a table is v / sigma^2, at most 1."""
    from novamac.hmc import make_jacobian_factor_fn, make_log_variance_fn

    class SDE:
        sigma_min, sigma_max = 0.01, 10.0

    s_a = 1.5
    sig = np.geomspace(0.01, 10.0, 200)
    table = (sig, sig**2 * s_a**2 / (sig**2 + s_a**2))
    formula, tabulated = make_log_variance_fn(SDE(), s_a), make_log_variance_fn(SDE(), s_a, table)
    b_formula, b_table = make_broadening_fn(SDE(), s_a), make_broadening_fn(SDE(), s_a, table)
    factor = make_jacobian_factor_fn(SDE(), table)
    sde_sigma = lambda t: 0.01 * (10.0 / 0.01) ** t  # noqa: E731
    for t in (1.0, 0.63, 0.3, 0.05):
        assert float(tabulated(t)) == pytest.approx(float(formula(t)), rel=1e-3)
        assert float(b_table(t)) == pytest.approx(float(b_formula(t)), rel=2e-3)
        assert float(factor(t)) == pytest.approx(s_a**2 / (sde_sigma(t) ** 2 + s_a**2), rel=1e-3)
    assert float(b_table(0.0)) == 0.0
    # a variance above sigma^2 cannot raise the Jacobian above the identity
    assert float(make_jacobian_factor_fn(SDE(), (sig, 4.0 * sig**2))(0.5)) == 1.0
    # in the target: the scalar force is the identity force times the tabulated factor
    mu = jnp.asarray(toy["prior_mean"])
    log_prior = lambda x, t: -0.5 * jnp.sum((x - mu) ** 2 / (s_a**2 + sigma_fn(t) ** 2))  # noqa: E731
    half = (sig, 0.5 * table[1])
    fn = make_jacobian_factor_fn(type("S", (), {"sigma_min": float(sigma_fn(0.0)), "sigma_max": float(sigma_fn(1.0))})(), half)
    mask = jnp.ones(D)
    scalar = make_target(toy["log_lik"], log_prior, sigma_fn, mask, True, "scalar", jacobian_fn=fn)
    identity = make_target(toy["log_lik"], log_prior, sigma_fn, mask, True, "identity")
    x = jnp.asarray(toy["x_true"]) + 0.3
    for t in (0.9, 0.4):
        assert np.allclose(np.asarray(scalar.parts(x, t, broaden_fn(t))[2]), float(fn(t)) * np.asarray(identity.parts(x, t, broaden_fn(t))[2]), rtol=1e-5)
        assert float(scalar.jacobian_factor(t)) == pytest.approx(float(fn(t)))


def test_predictor_runner_is_the_prior_flow_and_leaves_the_rest_alone(toy):
    """With eta = 0 the predictor-only runner integrates the probability-flow
    ODE of the toy's Gaussian prior N(pm, ps^2 + sigma_t^2), whose exact flow
    from sigma_a to sigma_b scales x - pm by sqrt((ps^2 + sigma_b^2) /
    (ps^2 + sigma_a^2)) on the scene coordinates; the non-scene coordinate
    must not move, the likelihood is never evaluated, and the trace reports
    log p_t at the returned state with nan log density and acceptance."""
    scene_mask = jnp.array([1.0, 1.0, 1.0, 1.0, 0.0])
    pm, ps = toy["prior_mean"], toy["prior_sd"]
    target = make_target(toy["log_lik"], toy["log_prior"], sigma_fn, scene_mask, tweedie=False)
    n = 64
    ts = np.linspace(0.9, 0.3, n + 1)
    runner = make_predictor_runner(target, broaden_fn, sigma_fn, n, predictor_noise=0.0)
    C = 3
    x0 = jnp.asarray(np.tile(pm + 2.0 * ps, (C, 1)) + np.arange(C)[:, None] * 0.1, jnp.float32)
    jj = jnp.asarray(np.sum(toy["A"] ** 2, axis=1), jnp.float32)
    dev = lambda a: jnp.asarray(a, jnp.float32)  # noqa: E731
    x, tr = runner(jax.random.split(jax.random.key(5), C), x0, jnp.full(C, 0.1), jnp.full(C, 0.1), jnp.ones(D), dev(ts[1:]), dev(ts[:-1]), jj,
                   jnp.full(D, jnp.inf), scene_mask)  # fmt: skip
    sa, sb = float(sigma_fn(ts[0])), float(sigma_fn(ts[-1]))
    scale = np.sqrt((ps**2 + sb**2) / (ps**2 + sa**2))
    expected = pm + (np.asarray(x0) - pm) * scale
    x = np.asarray(x)
    assert np.allclose(x[:, :4], expected[:, :4], rtol=2e-2, atol=1e-3), "scene coordinates do not follow the prior flow"
    assert np.array_equal(x[:, 4], np.asarray(x0)[:, 4]), "the non-scene coordinate moved"
    assert set(tr) == {"logdensity", "loglik", "logprior", "accept_prob", "log_alpha", "divergent", "predictor_rms",
                       "accept_prob_nuis", "log_alpha_nuis", "divergent_nuis"}  # fmt: skip
    assert np.all(np.isnan(np.asarray(tr["accept_prob"]))) and np.all(np.asarray(tr["predictor_rms"]) > 0)
    assert np.all(np.isnan(np.asarray(tr["logdensity"]))) and np.all(np.isnan(np.asarray(tr["loglik"])))
    lpr_true = np.array([float(toy["log_prior"](x[c], ts[-1])) for c in range(C)])
    assert np.allclose(np.asarray(tr["logprior"])[:, -1], lpr_true, rtol=1e-4, atol=1e-3)


def _nuisance_setup(toy, tweedie=True):
    """The toy with coordinate 4 as the non-scene block: target, its scene-only
    variant, the nuisance prior and a starting state for 16 chains."""
    scene_mask = jnp.array([1.0, 1.0, 1.0, 1.0, 0.0])
    scene_idx, nuis_idx = np.array([0, 1, 2, 3]), np.array([4])
    pm, ps = toy["prior_mean"], toy["prior_sd"]
    pm_j, ps_j = jnp.asarray(pm), jnp.asarray(ps)
    # the prior: the scene coordinates broadened by sigma(t), the non-scene
    # coordinate at its fixed width, and nuisance_log_prior exactly that
    # non-scene part (as novamac's model has it; the reuse of the prior across
    # the non-scene move assumes it)
    log_prior = lambda x, t: -0.5 * jnp.sum((x - pm_j) ** 2 / (ps_j**2 + sigma_fn(t) ** 2 * scene_mask))  # noqa: E731
    nuisance_log_prior = lambda x: -0.5 * (x[4] - pm[4]) ** 2 / ps[4] ** 2  # noqa: E731
    lik_scene = lambda s, n, ev: toy["log_lik"](jnp.concatenate([s, n]), ev)  # noqa: E731
    target = make_target(toy["log_lik"], log_prior, sigma_fn, scene_mask, tweedie=tweedie)
    target_scene = make_target(toy["log_lik"], log_prior, sigma_fn, scene_mask, tweedie=tweedie,
                               lik_scene=lik_scene, scene_idx=scene_idx, nuisance_idx=nuis_idx)  # fmt: skip
    C = 16
    x0 = jnp.tile(jnp.asarray(pm) + 0.5, (C, 1))
    jj = jnp.asarray(np.sum(toy["A"] ** 2, axis=1), jnp.float32)
    return dict(scene_mask=scene_mask, target=target, target_scene=target_scene, nuisance_log_prior=nuisance_log_prior, C=C, x0=x0, jj=jj)


def test_scene_only_force_matches_the_masked_gradient(toy):
    """A Target with lik_scene returns the same density and the same force on
    the scene coordinates as the full one, and zero force on the others."""
    su = _nuisance_setup(toy)
    x = su["x0"][0] + 0.1
    ev = broaden_fn(0.3) * su["jj"]
    (v_full, aux_full), g_full = su["target"].value_and_grad(x, 0.3, ev)
    (v_s, aux_s), g_s = su["target_scene"].value_and_grad(x, 0.3, ev)
    assert float(v_s) == pytest.approx(float(v_full), rel=1e-6)
    assert float(aux_s[0]) == pytest.approx(float(aux_full[0]), rel=1e-6)
    # the force = likelihood gradient (scene only in the scene target) + prior score (both)
    expected = (g_full - aux_full[2]) * su["scene_mask"] + aux_full[2]
    np.testing.assert_allclose(np.asarray(g_s), np.asarray(expected), rtol=1e-5, atol=1e-6)


def _run(su, target, ts, ts_prev, **kw):
    runner = make_chunk_runner(target, broaden_fn, sigma_fn, 3, len(ts), 0.5, 1.0, nuisance_log_prior=su["nuisance_log_prior"],
                               nuisance_steps=3, **kw)  # fmt: skip
    C, D_ = su["C"], su["x0"].shape[1]
    return runner(jax.random.split(jax.random.key(5), C), su["x0"], jnp.full(C, 0.05), jnp.full(C, 0.3), jnp.full(D_, 0.05),
                  jnp.asarray(ts, jnp.float32), jnp.asarray(ts_prev, jnp.float32), su["jj"], jnp.full(D_, jnp.inf), su["scene_mask"])  # fmt: skip


def test_reuse_prior_reproduces_the_fresh_evaluation(toy):
    """At constant t the corrector's initial evaluation with the carried prior
    value and score (reuse_prior) gives the same chains and trace as
    evaluating the prior afresh, with the non-scene sub-step moving between
    steps."""
    su = _nuisance_setup(toy)
    ts = np.full(6, 0.2)
    x_a, tr_a = _run(su, su["target_scene"], ts, ts, predictor=False, reuse_prior=False, carry_score=False)
    x_b, tr_b = _run(su, su["target_scene"], ts, ts, predictor=False, reuse_prior=True)
    assert np.asarray(tr_b["accept_prob_nuis"]).mean() > 0.2 and np.asarray(tr_b["accept_prob"]).mean() > 0.2
    np.testing.assert_allclose(np.asarray(x_b), np.asarray(x_a), rtol=1e-4, atol=1e-4)
    for k in ("logdensity", "loglik", "logprior", "accept_prob", "accept_prob_nuis"):
        np.testing.assert_allclose(np.asarray(tr_b[k]), np.asarray(tr_a[k]), rtol=1e-4, atol=1e-4, err_msg=k)


def test_carried_score_reproduces_the_predictor(toy):
    """In a ramp the predictor's first Heun stage with the score carried from
    the corrector gives the same chains and trace as evaluating it afresh."""
    su = _nuisance_setup(toy)
    ts = np.linspace(0.5, 0.1, 6)
    ts_prev = np.concatenate([[0.6], ts[:-1]])
    x_a, tr_a = _run(su, su["target_scene"], ts, ts_prev, predictor=True, carry_score=False)
    x_b, tr_b = _run(su, su["target_scene"], ts, ts_prev, predictor=True, carry_score=True)
    assert np.asarray(tr_b["predictor_rms"]).mean() > 0
    np.testing.assert_allclose(np.asarray(x_b), np.asarray(x_a), rtol=1e-4, atol=1e-4)
    for k in ("logdensity", "predictor_rms", "accept_prob"):
        np.testing.assert_allclose(np.asarray(tr_b[k]), np.asarray(tr_a[k]), rtol=1e-4, atol=1e-4, err_msg=k)
