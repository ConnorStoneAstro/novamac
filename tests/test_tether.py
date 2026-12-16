"""The annealed tether (novamac.tether, novamac.pace, Novamac.sample): its cycle
against a Gaussian problem with a known stationary distribution, the lowering
of z, the ladder, the pacing rules, and tiny end-to-end runs."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from novamac import Novamac
from novamac.pace import LevelPacer
from novamac.tether import (
    hmc_transition,
    make_lower_fn,
    make_tether_runner,
    tether_levels,
    tether_scene_inverse_mass,
    tether_tie_width,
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


@pytest.mark.parametrize("soften", [0.0, 1.0])
def test_tether_cycle_stationary_distribution(toy, soften):
    """With a Gaussian prior the cycle's stationary distribution is known: x is
    distributed as the (softened) likelihood times a Gaussian whose variance
    per scene coordinate is that of the denoised z plus the tie's,
    ps^4 / (ps^2 + rho^2) + r^2, centred on the prior mean less the mean
    shift; the non-scene coordinate is under its own prior. The prior scale
    the tie is told (0.9) is not the toy's (0.5 to 1.5 per coordinate), so
    the tie is only approximately the true conditional, as with a real prior."""
    shift = 0.3
    t = 0.45
    rho = sigma_fn(t)
    jj = np.sum(toy["A"][:, :S] ** 2, axis=1).astype(np.float32)
    extra = soften * rho**2 * jj
    var = toy["ns"] ** 2 + extra
    s = 0.9
    scene_var = toy["ps"][:S] ** 4 / (toy["ps"][:S] ** 2 + rho**2) + float(tether_tie_width(rho, s)) ** 2
    prior_var = np.concatenate([scene_var, toy["ps"][S:] ** 2])
    cov = np.linalg.inv(toy["A"].T @ np.diag(1 / var) @ toy["A"] + np.diag(1 / prior_var))
    prior_mean = toy["pm"] - np.concatenate([np.full(S, shift), np.zeros(D - S)])
    mean = cov @ (toy["A"].T @ (toy["y"] / var) + prior_mean / prior_var)

    n, C = 32, 256
    run = make_tether_runner(toy["log_prior"], toy["lik_scene"], sigma_fn, np.arange(S), np.array([S]), n, s,
                             toy["nuisance_log_lik"], toy["nuisance_log_prior"], 4, 4)  # fmt: skip
    key = jax.random.key(7)
    x = jnp.tile(jnp.asarray(toy["pm"]), (C, 1))
    z = x[:, :S] + rho * jax.random.normal(key, (C, S))
    eps = jnp.full(C, 0.5)
    inv_mass = jnp.asarray(np.concatenate([np.ones(S), np.diag(cov)[S:]]), jnp.float32)
    inv_mass_x = jnp.tile(jnp.asarray(np.diag(cov)[:S], jnp.float32), (C, 1))
    per_chain = lambda v: jnp.full(C, v, jnp.float32)  # noqa: E731
    xs, acc = [], []
    for i in range(24):
        key, k = jax.random.split(key)
        x, z, tr = run(jax.random.split(k, C), x, z, eps, eps, inv_mass_x, per_chain(0.5 * rho**2), inv_mass, per_chain(t),
                       jnp.tile(jnp.asarray(extra, jnp.float32), (C, 1)), jnp.full(D, jnp.inf), per_chain(shift))  # fmt: skip
        if i >= 8:
            xs.append(np.asarray(x))
        acc.append([float(np.mean(tr[k_])) for k_ in ("accept_prob", "accept_prob_nuis")])
    assert np.all(np.isfinite(np.asarray(tr["logdensity"]))) and np.all(np.isfinite(np.asarray(z)))
    assert np.min(acc) > 0.5
    xs = np.concatenate(xs)  # 16 chunk ends x 256 chains
    sd = np.sqrt(np.diag(cov))
    assert np.all(np.abs(xs.mean(axis=0) - mean) < 0.08 * sd), (xs.mean(axis=0), mean)
    assert np.allclose(xs.std(axis=0), sd, rtol=0.08), (xs.std(axis=0), sd)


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
    z1 = np.asarray(lower(jax.random.split(key1, C), x, z, jnp.full(C, t0), jnp.full(C, t1)))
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
    rho, t = tether_levels(SDE, 2.0, 0.4, 3)  # a ladder that stops above the smallest noise level
    assert np.isclose(rho[-1], 0.4) and t[-1] > 0
    with pytest.raises(ValueError):
        tether_levels(SDE, 0.05, None, 4)
    # the tie's width: rho at low noise, the prior scale at high noise
    assert np.allclose(tether_tie_width([0.01, 100.0], 0.8), [0.01, 0.8], rtol=1e-3)
    # no curvature: the tie alone; a stiff pixel: its softened curvature 1 / rho^2 plus the tie
    assert np.allclose(tether_scene_inverse_mass([0.0], 0.5, 0.2), [0.04])
    assert np.allclose(tether_scene_inverse_mass([1e6], 0.5, 0.5), [0.125], rtol=1e-3)


FAST = dict(
    num_chains=4, num_integration_steps=2, nuisance_integration_steps=2, chunk_steps=8, save_every=8,
    tether_levels=3, tether_cycles=48, tether_rho_start=1.0, tether_rho_end=0.05, tether_pace_blocks=2, tether_lower_steps=2,
    tether_shift_samples=2, tether_shift_sigmas=3, hold_steps=16, hold_adapt_chunks=1, hold_settle_chunks=1,
    prior_offset_sigmas=8, prior_widths={"wcs": None}, release_t={"psf": 0.2}, verbose=False,
)  # fmt: skip


def test_prior_second_derivatives_survive_an_extreme_pixel(prior_dir, synthetic, tmp_path):
    """The joint move needs a Hessian-vector product of the prior at a noised
    scene. The scene is stored as ln I and the prior reads it directly, so the
    second derivatives stay finite for a pixel far out (through I = exp(ln I)
    and a log they would overflow in float32 beyond |ln I| = 44)."""
    import caskade as ck

    from novamac.hmc import block_indices, make_log_parts

    inputs, _ = synthetic
    nm = Novamac(prior=prior_dir, out_dir=tmp_path, name="p", **inputs, **FAST)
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


def _pacer_blocks(pacer, series):
    """Feed block values to a LevelPacer until every chain is done, a chain
    reading series(chain, its level, the block of its visit). Returns every
    event with the block it happened in: (block, chain, from, to, reason)."""
    events = []
    for block in range(200):
        if pacer.done.all():
            break
        ll = np.array([series(c, int(pacer.level[c]), len(pacer.hist[c])) for c in range(pacer.n_chains)])
        events += [(block, *e) for e in pacer.update(ll)]
    return events


def test_level_pacer_rules():
    rng = np.random.default_rng(1)
    noise = lambda: rng.normal(0.0, 3.0)  # noqa: E731
    # healthy chains: a rise that dies out in ~6 blocks at the top level, flat below; every chain goes straight down
    healthy = lambda c, k, n: -1000.0 + 10.0 * k - (400.0 * np.exp(-n) if k == 0 else 0.0) + noise()  # noqa: E731
    pacer = LevelPacer(3, 16, max_blocks=(16, 16, 32), window=4, n_sigma=6.0)
    events = _pacer_blocks(pacer, healthy)
    assert pacer.done.all() and not pacer.flagged.any()
    assert all(to == k + 1 for _, _, k, to, _ in events) and len(events) == 16 * 3
    assert [len(p) for p in pacer.pool] == [16 * 4] * 3 and np.all(np.isfinite(pacer.band)) and np.all(pacer.noise > 0)

    # a chain that settles far below the others is let through and marked, at whatever level (its window stays out of the pool)
    low = lambda c, k, n: healthy(c, k, n) - (100.0 if (c == 5 and k == 1) or c == 9 else 0.0)  # noqa: E731
    pacer = LevelPacer(3, 16, max_blocks=(16, 16, 32))
    events = _pacer_blocks(pacer, low)
    assert pacer.done.all() and pacer.flagged.tolist() == [c in (5, 9) for c in range(16)]
    assert all(to == k + 1 for _, _, k, to, _ in events) and len(events) == 16 * 3
    assert {(e[1], e[2]) for e in events if "LET THROUGH" in e[4]} == {(5, 1), (9, 0), (9, 1), (9, 2)}
    assert len(pacer.pool[1]) == 14 * 4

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
    assert len(pacer.pool[0]) == 5 * 4 and pacer.judged.tolist() == [16, 16] and max(e[0] for e in events) < 200
    with pytest.raises(ValueError):
        LevelPacer(2, 4, max_blocks=0)


def test_run_end_to_end(prior_dir, synthetic, tmp_path):
    """A tiny run with the fixed variance plane: the chains change level one by
    one, the unused part of the schedule is cut out of the trace, the hold
    follows, and the products are complete."""
    inputs, _ = synthetic
    nm = Novamac(prior=prior_dir, out_dir=tmp_path, name="run", variance_model="plane", **inputs, **FAST)
    assert "tether_rho_start" in nm.settings() and nm.phase_of(3 * 48) == "tether" and nm.phase_of(3 * 48 + 1) == "hold"
    trace = nm.sample()
    tether, total = int(trace["anneal_steps"]), int(trace["steps_done"])
    assert tether % 8 == 0 and 3 * 2 * 8 <= tether <= 3 * 48 and total == tether + 16 and int(trace["draws_from_step"]) == tether + 8
    assert nm.phase_of(tether) == "tether" and nm.phase_of(tether + 1) == "hold"
    n_chunks = tether // 8 + 2
    for k in ("chunk_loglik", "chunk_level", "step_size", "chunk_t", "chunk_step", "cond_mean"):
        assert len(trace[k]) == n_chunks, k
    for k in ("t", "loglik", "logdensity", "logprior", "accept_prob"):
        assert len(trace[k]) == total and np.all(np.isfinite(trace[k])), k
    assert np.all(trace["t"][tether:] == 0) and np.all(np.isfinite(trace["logtie"][:tether])) and np.all(np.isnan(trace["logtie"][tether:]))
    assert np.all(np.isfinite(trace["chunk_loglik"])) and np.all(np.isfinite(trace["cond_mean"]))
    levels = np.asarray(trace["chunk_level"])
    assert np.all(levels[: tether // 8] >= 0) and np.all(levels[tether // 8 :] == -1) and levels[0].tolist() == [0] * 4
    frm, to, chain = (np.asarray(trace[k]) for k in ("pace_from", "pace_to", "pace_chain"))
    assert np.all(to > frm) and set(chain) == {0, 1, 2, 3}
    assert list(trace["plateau_step"]) == sorted(trace["plateau_step"]) and int(np.sum(trace["plateau_steps"])) == tether
    # the end check: every chain is given its distance below the others
    assert trace["chain_low_sigma"].shape == (4,) and np.array_equal(trace["chain_clipped"], trace["chain_low_sigma"] < -float(nm.tether_pace_sigma))
    assert trace["pace_let_through"].shape == (4,)
    # the PSF block is released when the first chain reaches a level at or below its release time, the rest are free from the start
    names = [str(n) for n in trace["block_names"]]
    assert trace["block_release_step"][names.index("psf")] > 0 and trace["block_release_step"][names.index("alignment")] == 0
    saved = nm.files.load_trace()
    assert len(saved["saved_step"]) == 1 + total // 8 and np.all(np.asarray(saved["saved_step"])[1:] % 8 == 0)
    zfile = np.load(nm.files.path("tether_z.npz"))
    assert zfile["z"].shape == (1 + tether // 8, 4, 16, 16) and zfile["saved_level"].shape == (len(zfile["z"]), 4) and np.all(np.isfinite(zfile["z"]))
    assert np.load(nm.files.tweedie)["scene_hat"].shape[0] == len(saved["saved_step"])
    nm.plot_progress()
    assert nm.likelihood_fluxes()["mean"].shape == (1, nm.n_images)


def test_fit_noise_model_line_and_parabola():
    """The straight line of a plane built from the pixel values is recovered
    exactly with no second-order term; per-pixel scatter of the plane does not
    bias it; and a plane that curves with the data gives its second-order term
    as the change of the variance across the data's range over the median
    variance."""
    from novamac.utils import fit_noise_model

    rng = np.random.default_rng(0)
    data = 500.0 + rng.normal(0, 30.0, (3, 27, 27))
    data[:, 10:17, 10:17] += 400.0 * rng.uniform(0, 1, (3, 7, 7))  # a source, so the data span a range
    line = 200.0 + 0.7 * data
    floor, gain, scatter, curvature = fit_noise_model(data, line)
    assert np.allclose(floor, 200.0) and np.allclose(gain, 0.7) and scatter.max() < 1e-10 and np.abs(curvature).max() < 1e-8
    noisy = line * (1 + 0.005 * rng.normal(size=line.shape))  # per-pixel calibrations: half a percent about the line
    floor, gain, scatter, curvature = fit_noise_model(data, noisy)
    assert np.allclose(gain, 0.7, rtol=0.02) and np.allclose(scatter, 0.005, rtol=0.2) and abs(np.median(curvature)) < 0.01
    c = 2e-4
    curved = noisy + c * (data - 500.0) ** 2
    _, _, _, curvature = fit_noise_model(data, curved)
    expect = c * np.ptp(data, axis=(1, 2)) ** 2 / np.median(curved, axis=(1, 2))
    assert np.allclose(curvature, expect, rtol=0.1) and np.median(curvature) > 0.01


def test_run_model_variance(prior_dir, synthetic, tmp_path):
    """The default variance, from the model: data that hold the sky, with a
    variance plane built from the pixel values. The noise model is fitted from
    the plane exactly, the likelihood is the Gaussian with the model's variance
    and its log-variance term, and a run goes through with the linear refresh
    in its Metropolis-Hastings form."""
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
    kw = {**{k: v for k, v in inputs.items() if k not in ("data", "weight")}, **FAST}
    nm = Novamac(prior=prior_dir, out_dir=tmp_path, name="noise", data=data, variance=variance, sky=sky_sb, sky_err=0.01 * sky_sb, **kw)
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
    # the fixed plane takes no noise model
    with pytest.raises(ValueError):
        Novamac(prior=prior_dir, out_dir=tmp_path, name="bad", data=data, variance=variance, noise_floor=floor, noise_gain=gain,
                variance_model="plane", **kw).build_model()  # fmt: skip
    # a plane that does not rise with the data (the sky-subtracted synthetic inputs' own) gives a constant variance per image
    flat = Novamac(prior=prior_dir, out_dir=tmp_path, name="flat", **inputs, **FAST).prepare()
    assert np.all(flat.noise_gain == 0) and np.allclose(flat.noise_floor, np.median(1.0 / inputs["weight"], axis=(1, 2)))
    trace = nm.sample()
    for k in ("logdensity", "loglik", "accept_prob", "chunk_loglik", "cond_mean", "gibbs_accept"):
        assert np.all(np.isfinite(trace[k])), k
    assert np.mean(trace["gibbs_accept"][-1]) > 0.5
    assert nm.likelihood_fluxes()["mean"].shape == (1, nm.n_images)
    nm.plot_fit_state()
