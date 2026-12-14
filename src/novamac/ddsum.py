"""
Double-float sums in float32, for the totals a Metropolis test compares.

An HMC transition is accepted on the change of (log density - kinetic
energy) between its two ends: a number of order one that is the difference
of totals of order 1e4 to 1e5, each the sum of as many terms (one per data
pixel, scene pixel or momentum). A float32 total of that size is known to
1e-3 to 1e-2, and the rounding made while adding its terms depends on the
order they are added in, which differs between a CPU and a GPU and between
compiler versions: up to a tenth of a unit for 5e4 terms added one after the
other. So the same chain accepts on one machine and rejects on another, and
the acceptance carries that much noise everywhere.

Here a total is kept as a pair (hi, lo) of float32 numbers whose exact sum
is the total: hi is the float32 nearest to it and lo what float32 could not
hold. Every addition is a TwoSum (Knuth), which returns the rounded sum and
its rounding error exactly, so the pair does not depend on the order of the
additions to within about 1e-7 of the last float32 digit of hi. The
difference of two totals is then taken as (hi1 - hi0) + (lo1 - lo0): hi1 -
hi0 is exact when the totals are close (Sterbenz), so nothing is lost.
Everything stays float32, on any device.

TwoSum's error term is zero in exact arithmetic, so a compiler allowed to
reorder floating-point operations would remove it:
jax.lax.optimization_barrier keeps it from seeing through the sum.

Gradients: hi has the gradient of the plain sum and lo has none, and
neither differentiates through the TwoSums.

Suggested, with a first implementation, in
https://github.com/ConnorStoneAstro/novamac/issues/2 (dan-distributive).
"""

import jax
import jax.numpy as jnp


def two_sum(a, b):
    """(s, e) with s the float32 sum of a and b and s + e = a + b exactly."""
    s = jax.lax.optimization_barrier(a + b)
    bb = jax.lax.optimization_barrier(s - a)
    return s, (a - (s - bb)) + (b - bb)


def _carry_gradient(value, plain):
    """`value` with the gradient of `plain` (value itself has none): the
    difference added is exactly zero."""
    return value + jax.lax.optimization_barrier(plain - jax.lax.stop_gradient(plain))


def as_pair(v):
    """A total as a pair: a pair as it is, a plain number with lo = 0."""
    return v if isinstance(v, tuple) else (v, jnp.zeros_like(v))


def dd_sum(x):
    """The sum of every element of x as a pair (hi, lo), by a balanced tree
    of TwoSums."""
    x = jnp.ravel(x)
    plain = jnp.sum(x)
    hi = jax.lax.stop_gradient(x)
    n = hi.shape[0]
    if n == 0:
        return plain, jnp.zeros_like(plain)
    hi = jnp.pad(hi, (0, (1 << (n - 1).bit_length()) - n))
    lo = jnp.zeros_like(hi)
    while hi.shape[0] > 1:
        hi, e = two_sum(hi[0::2], hi[1::2])
        lo = lo[0::2] + lo[1::2] + e
    hi, lo = two_sum(hi[0], lo[0])
    return _carry_gradient(hi, plain), lo


def dd_add(*pairs):
    """The sum of pairs, as a pair."""
    plain = sum(p[0] for p in pairs)
    hi, lo = (jax.lax.stop_gradient(v) for v in pairs[0])
    for b_hi, b_lo in pairs[1:]:
        hi, e = two_sum(hi, jax.lax.stop_gradient(b_hi))
        lo = lo + jax.lax.stop_gradient(b_lo) + e
    hi, lo = two_sum(hi, lo)
    return _carry_gradient(hi, plain), lo


def dd_scale(a, factor):
    """A pair times a plain number. Exact for a power of two; otherwise each
    part is rounded on its own."""
    return a[0] * factor, a[1] * factor


def dd_diff(a, b):
    """The float32 value of pair a minus pair b."""
    return (a[0] - b[0]) + (a[1] - b[1])


def value_and_grad_dd(f):
    """jax.value_and_grad for a log density that returns a pair or a plain
    number: vg(x, *args) -> ((hi, lo), gradient with respect to x)."""

    def split(*args):
        return as_pair(f(*args))  # (hi, lo): the value, and lo as the auxiliary output

    return jax.value_and_grad(split, has_aux=True)
