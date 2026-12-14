"""Double-float sums (novamac.ddsum) and their use in the Metropolis test of
an HMC transition: a total that float32 cannot hold, and an acceptance that
does not depend on how large the totals are."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import novamac  # noqa: F401  (pins the backend / precision)
from novamac.build_prior import host_log_prob_pair
from novamac.ddsum import as_pair, dd_add, dd_diff, dd_scale, dd_sum, two_sum, value_and_grad_dd
from novamac.host_prior import load_prior
from novamac.tether import hmc_transition


def exact_sum(x):
    return math.fsum(float(v) for v in np.asarray(x).ravel())


def test_two_sum_is_exact():
    a, b = jnp.float32(1.0e4), jnp.float32(1.2345678e-3)
    s, e = jax.jit(two_sum)(a, b)
    assert float(s) == float(np.float32(1.0e4) + np.float32(1.2345678e-3)) and float(e) != 0.0
    assert float(s) + float(e) == float(a) + float(b)  # exact in float64


def test_dd_sum_holds_the_total_whatever_the_order():
    rng = np.random.default_rng(0)
    x = (0.5 * rng.standard_normal(51000) ** 2).astype(np.float32)  # a log likelihood's terms: total ~ 25500
    exact = exact_sum(x)
    total = jax.jit(dd_sum)
    hi, lo = total(jnp.asarray(x))
    assert float(hi) == float(np.float32(exact))  # hi is the float32 nearest to the sum
    assert abs(float(hi) + float(lo) - exact) < 1e-7  # and the pair holds it nine digits past the float32 spacing (2e-3)
    for _ in range(3):
        hi_p, lo_p = total(jnp.asarray(rng.permutation(x)))
        assert abs((float(hi_p) + float(lo_p)) - exact) < 1e-7
    # an empty sum, a non-power-of-two length, more than one axis
    assert [float(v) for v in dd_sum(jnp.zeros((0,), jnp.float32))] == [0.0, 0.0]
    y = jnp.asarray(rng.standard_normal((7, 9)), jnp.float32)
    assert abs(sum(float(v) for v in dd_sum(y)) - exact_sum(y)) < 1e-9


def test_dd_sum_has_the_gradient_of_the_plain_sum():
    w = jnp.arange(1.0, 6.0)
    f = lambda y: dd_sum(-0.5 * w * y**2)  # noqa: E731
    y = jnp.asarray([0.3, -1.2, 2.0, 0.7, -0.4], jnp.float32)
    (hi, lo), g = jax.jit(value_and_grad_dd(f))(y)
    np.testing.assert_allclose(np.asarray(g), -np.asarray(w) * np.asarray(y), rtol=1e-6)
    assert float(hi) == pytest.approx(float(jnp.sum(-0.5 * w * y**2)), rel=1e-6)
    # a plain number is a pair with lo = 0; second derivatives and vmap go through
    (hi_s, lo_s), g_s = value_and_grad_dd(lambda y: jnp.sum(-0.5 * w * y**2))(y)
    assert float(lo_s) == 0.0 and np.allclose(np.asarray(g_s), np.asarray(g))
    hess = jax.jit(jax.jacfwd(lambda y: value_and_grad_dd(f)(y)[1]))(y)
    np.testing.assert_allclose(np.asarray(hess), -np.diag(np.asarray(w)), atol=1e-6)
    assert jax.vmap(value_and_grad_dd(f))(jnp.stack([y, 2 * y]))[1].shape == (2, 5)


def test_pairs_add_scale_and_difference_without_cancellation():
    rng = np.random.default_rng(1)
    a = (25.0 + 5 * rng.standard_normal(8000)).astype(np.float32)  # two totals near 2e5 that differ by a few thousandths
    b = (a + 1e-4 * rng.standard_normal(8000)).astype(np.float32)
    c = rng.standard_normal(300).astype(np.float32)
    exact = exact_sum(a) - exact_sum(b)
    pa, pb, pc = (jax.jit(dd_sum)(jnp.asarray(v)) for v in (a, b, c))
    assert abs(float(dd_diff(pa, pb)) - exact) < 1e-6 * max(abs(exact), 1.0)
    assert abs(sum(float(v) for v in dd_add(pa, pc, as_pair(jnp.float32(0.125)))) - (exact_sum(a) + exact_sum(c) + 0.125)) < 1e-6
    assert [float(v) for v in dd_scale(pa, 4.0)] == [4.0 * float(pa[0]), 4.0 * float(pa[1])]
    # the gradient of a sum of pairs is the sum of the gradients
    g = jax.grad(lambda y: dd_add(dd_sum(y**2), dd_sum(3.0 * y), as_pair(jnp.sum(y)))[0])(jnp.asarray([1.0, 2.0], jnp.float32))
    np.testing.assert_allclose(np.asarray(g), [6.0, 8.0], rtol=1e-6)


def test_acceptance_does_not_depend_on_the_size_of_the_totals():
    """The same Gaussian target with a constant in its log density (as many
    constant terms as it has coordinates, so the terms that depend on the
    state are the same numbers either way): the trajectory is the same, so
    the log Metropolis ratio must be. With double-float totals it is, to
    1e-5; with plain float32 sums a total of 2e5 quantises it to 1/64."""
    n = 8192
    scale = jnp.asarray(np.random.default_rng(2).uniform(0.5, 2.0, n), jnp.float32)
    terms = lambda q, offset: jnp.concatenate([-0.5 * (q / scale) ** 2, jnp.full(n, offset, jnp.float32)])  # noqa: E731

    def run(offset, pairs, key):
        def vg(q):
            if pairs:
                (hi, lo), g = value_and_grad_dd(lambda u: dd_sum(terms(u, offset)))(q)
                return ((hi, lo), ()), g
            val, g = jax.value_and_grad(lambda u: jnp.sum(terms(u, offset)))(q)
            return (val, ()), g

        q0 = scale * jax.random.normal(jax.random.key(0), (n,))
        return hmc_transition(key, q0, 0.15, scale**2, 1.0, 4, vg)[4]

    keys = jax.random.split(jax.random.key(3), 8)
    log_alpha = lambda offset, pairs: np.asarray(jax.jit(jax.vmap(lambda k: run(offset, pairs, k)))(keys), np.float64)  # noqa: E731
    small, large = log_alpha(0.0, True), log_alpha(25.0, True)
    assert np.all(np.isfinite(small)) and np.ptp(small) > 0.01  # real, different transitions
    assert np.max(np.abs(large - small)) < 1e-5, (large, small)
    assert np.max(np.abs(log_alpha(25.0, False) - small)) > 2e-3  # what the plain sums make of the same transitions


def test_host_prior_pair_is_its_log_prob(prior_dir):
    """The host prior's double-float total: the same number as its log_prob
    (to float32 rounding of the plain sum) and the same gradient."""
    prior = load_prior(prior_dir)
    x = jnp.asarray(np.random.default_rng(4).normal(0.0, 1.0, (16, 16)), jnp.float32)
    both = jax.jit(lambda y: (value_and_grad_dd(lambda u: host_log_prob_pair(prior, u, 0.5, 0.3))(y), jax.value_and_grad(lambda u: prior.log_prob(u, 0.5, 0.3))(y)))
    ((hi, lo), g_pair), (plain, g_plain) = both(x)
    assert float(hi) == pytest.approx(float(plain), rel=1e-5, abs=1e-3) and abs(float(lo)) <= abs(float(hi)) * 1e-6
    np.testing.assert_allclose(np.asarray(g_pair), np.asarray(g_plain), rtol=1e-4, atol=1e-5 * float(np.max(np.abs(np.asarray(g_plain)))))
