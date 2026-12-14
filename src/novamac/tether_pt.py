"""
Parallel tempering of the tether sampler over its noise level (replica
exchange): the scheme developed in the toy (pnp_toy/pt_modes.py, "carry + pin
+ drift"). Nothing else depends on this file.

The chains are grouped into ladders of K levels of rho, from a top level where
the prior side moves freely down to the cold level (the prior's sigma_min).
Every chain slot holds the tether's state (x, z, non-scene parameters) at its
level and samples the tether's target there (tether.py, guided tie, joint
move):

    pi_rho(x, z, n) = L(y | x, n) N(x; D(z) - shift, w) p_rho(z) p(n)

The prior side is tempered through rho; the likelihood is softened above the
cold level too (pt_soften, see below; 0 leaves it at full strength at every
level). One cycle is one HMC cycle of the tether per slot, then an exchange
attempt between neighbouring levels, even and odd pairs alternating. The cold
slots' states are the samples.

The exchange between a lower level l and a higher level h
--------------------------------------------------------
Slot A is at l and its state goes up, slot B is at h and its state comes
down. The change of level is made in n sub-steps of rho (geometric).

  z of A   noised up, sub-step by sub-step. Where the data pin a pixel, z sits
           about x + shift(level), so each sub-step also adds the change of
           the shift there (drift).
  z of B   n Gaussian reverse-diffusion steps. Where the data pin a pixel the
           denoised estimate is replaced by a blend of D(z) and the pixel's
           value under the data, and the step's variance shrinks to match.
  x        moved by a per-pixel linear map: with m(z), V the mean and variance
           of x given z under a per-pixel Gaussian stand-in for the likelihood
           (centre xhat, precision lam),
               x' = m'(z') + sqrt(V' / V) (x - m(z)).
           Where the data say nothing x is carried with its tie; where they
           dominate x stays put.
  test     one accept / reject for the pair, on the sum of: the change of the
           log likelihood of both x; the change of both tie terms; the log of
           (unguided / guided) step densities along B's path and of (guided /
           unguided) along A's path taken in reverse; the drift's correction.

The prior's density is never evaluated: with the unguided Gaussian step as the
prior's reverse kernel, p_h(z') q_down(z | z') = p_l(z) q_up(z' | z), so it
cancels. That step is a stand-in for the exact reverse kernel (exact for a
Gaussian prior), better the more sub-steps are taken. The constants of the two
halves (the tie's normalisation, the Jacobian of the move of x) are opposite
for the two states of a pair and are left out.

The stand-in for the likelihood (xhat, lam per scene pixel) shapes the
proposal only: lam is the analytic diagonal Gauss-Newton curvature of the
scene (jacobian.SceneJacobian.curvature) times a strength, xhat the per-pixel
median of the chains' scenes. Both are refreshed during the burn-in and frozen
after it. The strength starts at pt_pin and (pt_pin_adapt) is halved, kept or
doubled at each refresh, whichever gives the exchanges the highest mean log
acceptance probability when they are tried on the current states without
moving them: the diagonal curvature understates how firmly the data hold the
pixels together by a factor that depends on the target. Likewise the closure variance tau of the reverse steps (the tie's
own, or the measured per-pixel Tweedie residual).

The softened likelihood (pt_soften_keep < 1, or pt_soften > 0)
--------------------------------------------------------------
With the likelihood at full strength an exchange is refused more the more
noise it adds (the log ratio falls in proportion to rho_h^2 - rho_l^2): the
carried x changes with D(z), and the data notice. So the level rho reads the
data with the variance

    data variance + pt_soften (rho^2 - rho_cold^2) diag(J J^T)

per datum: diag(J J^T) is the variance the model image takes from a scene
that is uncertain by 1 per pixel in log I (the annealed sampler's
broadening), so at pt_soften = 1 the data are read as if the scene under them
were known to rho per pixel, independently. The extra variance is zero at the
cold level, so the samples' target does not change; above it every kernel
uses its level's likelihood (the HMC cycle, the refresh of the sky levels and
fluxes, the exchange's test: the likelihood terms are each state's new
level's likelihood at its new x less its old level's at its old x; the
normalisations cancel within a pair). diag(J J^T) is taken at the initial
scene and never changed. The stand-in's precision and the scene masses use
the scene curvature under the softened variance (tabulated once over rho,
jacobian.SceneJacobian.softened).

pt_soften is not given a value by default: diag(J J^T) grows as the square of
the scene's brightness, so the number that suits one target stops the
exchanges on a brighter one. It is set at start-up to the value at which the
top level keeps pt_soften_keep (0.5) of the scene curvature, as a
curvature-weighted mean over the scene pixels.

The measured tie (pt_tie = "measured")
--------------------------------------
The tie's variance is then not the formula's rho^2 s^2 / (rho^2 + s^2) but
what the prior itself says about x given z, per level and per scene pixel:
from each slot's z a few clean scenes are drawn by the prior's reverse
diffusion down to sigma_min and denoised there, and the variance is their mean
square distance from D(z) (the mean is known, so no mean is fitted), plus the
residual of that last denoising (the prior-average Tweedie residual at
sigma_min, one number). With the tie's first two moments those of the prior's
x given z, a scene drawn from the tie has the prior's mean flux: there is no
mean shift and no drift, and the closure variance of the reverse steps is the
tie's. The table (levels x pixels) is first measured from the initial scene
noised to every level, then, from the end of the fanned start, refreshed from
the slots' own z as a running average during the burn-in, and frozen after
it; between levels it is interpolated in log rho.

The matched tie (pt_tie = "matched")
------------------------------------
The tie stays one Gaussian of one width for every scene pixel, centred on
D(z) - shift, but its two numbers per level are measured rather than taken
from the formula: they are those that make a scene drawn from the tie look,
to the forward model, like a clean scene drawn from the prior given z. From
each slot's z a few clean scenes are drawn (the reverse diffusion down to
sigma_min, the Tweedie mean there, plus a stand-in for the residual of that
last denoising: the Tweedie residual of the denoised scene noised again at
sigma_min) and rendered with the slot's own non-scene parameters; so are
scenes D(z) - shift + sqrt(w) u with white noise u. The variance w is the one
at which the two sets of model images have the same mean square distance from
the images of D(z), in the likelihood's metric (inverse data variance); the
shift is the one at which their mean images agree (least squares, same
metric). Only the forward model, called on scenes, is used. The table (two
numbers per level) is measured and refreshed as the measured tie's is and
interpolated in log rho; drift and closure are as for the formula.

The run
-------
Fanned start: every slot begins at the top level; the levels then spread down
to their places in small steps over the first half of the burn-in, each state
taken down with its level by the downward half of the exchange, with the
exchanges running throughout. Their places are equal steps in rho from the top
to the cold level: in the full-scale runs (tops 1.5, 2 and 6, with and without
softening) the re-spaced ladders ended within about half a step of that for
tops up to 2, and one to two steps of a geometric ladder too low. Burn-in: the
step sizes adapt, and after each of pt_respace_rounds rounds the levels are
re-spaced so that every pair refuses equally often. Then the step sizes are
frozen (one per level) and the cold slots are harvested. There is no hold.

Products: the chain file ({name}_chains.h5: every slot at every saved cycle;
slot c is ladder c // K at level c % K, level 0 the top), {name}_pt_trace.npz
(per cycle: the exchange's acceptance, log ratio and its parts per pair, the
HMC acceptance, log likelihood and tie term per slot, the levels, which
replica sits in which slot) and {name}_pt_z.npz. The standard trace and plots
of Novamac are NOT written.
"""

import json
from types import SimpleNamespace

import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np

from . import _backend
from ._backend import DTYPE
from .hmc import (
    adapt_step_size,
    block_indices,
    make_linear_gibbs_fn,
    make_log_parts,
    make_nuisance_log_lik,
    make_nuisance_log_prior,
    make_scene_log_lik,
    make_sigma_fn,
    sampler_sde,
    settled_step_size,
)
from .jacobian import SceneJacobian
from .sampler import (
    calibrate_prior_offset,
    calibrate_tweedie_variance,
    flat_data_weight,
    linear_coordinates,
    parameter_blocks,
    save_chain_states,
    setup_inverse_mass,
    write_trace,
)
from .tether import NovamacTether, make_tether_runner, tether_scene_inverse_mass, tether_tie_width
from .utils import Timer, log, save_json

# the parts of an exchange's log ratio, in the order they are returned
EXCHANGE_PARTS = ("dloglik_up", "dtie_up", "path_up", "dloglik_down", "dtie_down", "path_down")


def make_exchange(log_prior, log_lik, scene_idx, n_sub=4, drift=True, aim="centre"):
    """
    The exchange of two states between neighbouring levels (see the module
    docstring) and its downward half on its own. Returns a namespace of jitted
    functions:

      exchange(key, x, z, lo, hi, valid, grid, jj, xhat, keep)
          -> (x, z, accepted, parts)
        x (slots, dim) and z (slots, n_scene) are every slot's state; lo and
        hi (pairs,) the slot indices of each pair's lower and higher level.
        The state of lo goes up and that of hi comes down where the pair is
        accepted. parts (pairs, 6) are the terms of the log ratio
        (EXCHANGE_PARTS); their sum is tested, a non-finite sum is refused.
        A pair with valid False is never accepted (padding, so that even and
        odd sweeps share one compiled shape).
      lower(key, x, z, grid, jj, xhat) -> (x, z)
        every state taken down its own grid by the downward half, untested
        (the fanned start).

    grid = (rho, t, w, tau, shift, soft, lam), each (pairs, n_sub + 1): the
    sub-levels from the lower level (index 0) to the higher (index n_sub) with
    their diffusion time, tie variance, closure variance, mean shift, the
    likelihood's softening and the stand-in's precision; w, tau and shift may
    carry a trailing axis over the scene pixels (a variance per pixel; the
    table must not depend on the state), lam always does (pairs, n_sub + 1,
    n_scene). The likelihood of a level is log_lik(x, soft * jj), jj (data,)
    the per-datum variance that soft multiplies (soft = 0: the plain
    likelihood); only the two end levels' values are read. Its normalisation
    depends on the level alone and is opposite for the two states of a pair,
    so it is left out. lam and xhat (n_scene,) are the stand-in for the
    likelihood: precision (at each sub-level's softening) and centre per scene
    pixel (lam = 0 where the data say nothing). keep (a traced bool): x is
    kept and only z moves.

    log_prior(x, t) is the model's log prior of the full parameter vector, its
    scene entries read at the noise level sigma(t); log_lik(x, extra_var) the
    log likelihood with extra_var added to the data variance. drift: z follows the change of the mean shift where a pixel is
    pinned. aim: what the guided steps pull the pinned pixels of z towards,
    "centre" (xhat) or "own" (the state's own x at the upper end of its move;
    valid because the downward kernel may depend on the x it starts from, and
    going up that x is known once z has been moved).
    """
    if aim not in ("centre", "own"):
        raise ValueError(f"aim must be 'centre' or 'own', got {aim!r}")
    sidx = jnp.asarray(scene_idx)
    score = jax.grad(log_prior)
    col = lambda a: a if a.ndim == 2 else a[:, None]  # noqa: E731  (n_sub + 1,) or (n_sub + 1, n_scene) -> a trailing pixel axis

    def unpack(grid):
        rho, t, w, tau, sh, soft, lam = grid
        return rho, t, col(w), col(tau), col(sh), soft, lam

    def den(x, z, rho, t):  # the Tweedie mean of z at its level (the non-scene entries of x ride along)
        return z + rho**2 * score(x.at[sidx].set(z), t)[sidx]

    def cond(d, w, sh, lam, xhat):  # x given z under the stand-in: mean and variance per pixel
        g = lam * w / (1.0 + lam * w)
        return (1.0 - g) * (d - sh) + g * xhat, w * (1.0 - g)

    def gains(grid):  # guidance gain and drift per pixel of every sub-step (n_sub, n_scene); sub-step i joins grid points i and i + 1
        _, _, w, tau, sh, _, lam = unpack(grid)
        g = lam[1:] * tau[1:] / (1.0 + lam[1:] * w[1:])
        return g, (g * (sh[1:] - sh[:-1]) if drift else jnp.zeros_like(g))

    def rstep(zh, d, r_lo, r_hi, tau_hi, sh_hi, g, dl, xc):
        """One Gaussian reverse step from the sub-level r_hi (zh, its Tweedie mean d) to r_lo: mean and
        variance, unguided and guided towards xc where the pixel is pinned."""
        f = r_lo**2 / r_hi**2
        v0, spread = r_lo**2 * (1.0 - f), (1.0 - f) ** 2 * tau_hi
        mt = (1.0 - g) * d + g * (xc + sh_hi)
        return d + f * (zh - d), v0 + spread, mt + f * (zh - mt) - dl, v0 + spread * (1.0 - g)

    def gauss_diff(zz, m1, v1, m2, v2):  # log N(zz; m1, v1) - log N(zz; m2, v2), differenced per pixel before the sum
        return -0.5 * jnp.sum((zz - m1) ** 2 / v1 - (zz - m2) ** 2 / v2 + jnp.log(v1 / v2))

    def tie_diff(x2, d2, w2, sh2, x1, d1, w1, sh1):  # tie term of state 2 minus that of state 1
        return -0.5 * jnp.sum((x2 - d2 + sh2) ** 2 / w2 - (x1 - d1 + sh1) ** 2 / w1)

    def up(key, x, z, grid, jj, xhat, keep):
        rho, t, w, tau, sh, soft, lam = unpack(grid)
        xs = x[sidx]
        d_lo = den(x, z, rho[0], t[0])
        g, dl = gains(grid)

        def noise(zc, inp):  # the forward noising of one sub-step, with the drift; with it the log of (plain / drifted) densities
            k, var, dl_i, r, tt = inp
            e = jnp.sqrt(var) * jax.random.normal(k, zc.shape, zc.dtype)
            zn = zc + e + dl_i
            return zn, (zn, den(x, zn, r, tt), -0.5 * jnp.sum((e + dl_i) ** 2 - e**2) / var)

        _, (zs, ds, fwd) = jax.lax.scan(noise, z, (jax.random.split(key, n_sub), rho[1:] ** 2 - rho[:-1] ** 2, dl, rho[1:], t[1:]))
        ml, vl = cond(d_lo, w[0], sh[0], lam[0], xhat)
        mh, vh = cond(ds[-1], w[-1], sh[-1], lam[-1], xhat)
        xs2 = jnp.where(keep, xs, mh + jnp.sqrt(vh / vl) * (xs - ml))
        xc = xs2 if aim == "own" else xhat
        below = jnp.concatenate([z[None], zs[:-1]])  # the state each sub-step started from
        m, v, mt, vt = jax.vmap(rstep, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None))(zs, ds, rho[:-1], rho[1:], tau[1:], sh[1:], g, dl, xc)
        back = jax.vmap(gauss_diff)(below, mt, vt, m, v)  # log of (guided / unguided) step densities of the path taken in reverse
        x2 = x.at[sidx].set(xs2)
        dtie = tie_diff(xs2, ds[-1], w[-1], sh[-1], xs, d_lo, w[0], sh[0])
        return x2, zs[-1], jnp.stack([log_lik(x2, soft[-1] * jj) - log_lik(x, soft[0] * jj), dtie, jnp.sum(fwd) + jnp.sum(back)])

    def down(key, x, z, grid, jj, xhat, keep):
        rho, t, w, tau, sh, soft, lam = unpack(grid)
        xs = x[sidx]
        d_hi = den(x, z, rho[-1], t[-1])
        xc = xs if aim == "own" else xhat
        g, dl = gains(grid)

        def step(carry, inp):  # one guided reverse step; with it the log of (unguided / guided) densities
            zc, dc = carry
            k, r_lo, r_hi, t_lo, tau_hi, sh_hi, g_i, dl_i = inp
            m, v, mt, vt = rstep(zc, dc, r_lo, r_hi, tau_hi, sh_hi, g_i, dl_i, xc)
            zn = mt + jnp.sqrt(vt) * jax.random.normal(k, zc.shape, zc.dtype)
            p = gauss_diff(zn, m, v, mt, vt)
            if drift:  # the reverse of this step is an upward step WITH the drift, not the plain noising
                p = p - 0.5 * jnp.sum((zc - zn - dl_i) ** 2 - (zc - zn) ** 2) / (r_hi**2 - r_lo**2)
            return (zn, den(x, zn, r_lo, t_lo)), p

        (zc, dc), ps = jax.lax.scan(step, (z, d_hi), (jax.random.split(key, n_sub), rho[:-1], rho[1:], t[:-1], tau[1:], sh[1:], g, dl), reverse=True)
        mh, vh = cond(d_hi, w[-1], sh[-1], lam[-1], xhat)
        ml, vl = cond(dc, w[0], sh[0], lam[0], xhat)
        xs2 = jnp.where(keep, xs, ml + jnp.sqrt(vl / vh) * (xs - mh))
        x2 = x.at[sidx].set(xs2)
        dtie = tie_diff(xs2, dc, w[0], sh[0], xs, d_hi, w[-1], sh[-1])
        return x2, zc, jnp.stack([log_lik(x2, soft[0] * jj) - log_lik(x, soft[-1] * jj), dtie, jnp.sum(ps)])

    def pair(key, xa, za, xb, zb, grid, jj, xhat, keep):
        k1, k2 = jax.random.split(key)
        xa2, za2, pa = up(k1, xa, za, grid, jj, xhat, keep)
        xb2, zb2, pb = down(k2, xb, zb, grid, jj, xhat, keep)
        return xa2, za2, xb2, zb2, jnp.concatenate([pa, pb])

    vpair = jax.vmap(pair, in_axes=(0, 0, 0, 0, 0, 0, None, None, None))
    vdown = jax.vmap(down, in_axes=(0, 0, 0, 0, None, None, None))

    @jax.jit
    def exchange(key, x, z, lo, hi, valid, grid, jj, xhat, keep):
        k1, k2 = jax.random.split(key)
        xa, za, xb, zb = x[lo], z[lo], x[hi], z[hi]
        xa2, za2, xb2, zb2, parts = vpair(jax.random.split(k1, lo.shape[0]), xa, za, xb, zb, grid, jj, xhat, keep)
        la = jnp.sum(parts, axis=-1)
        la = jnp.where(jnp.isfinite(la), la, -jnp.inf)
        acc = (jnp.log(jax.random.uniform(k2, la.shape, dtype=x.dtype)) < la) & valid
        pick = lambda new, old: jnp.where(acc[:, None], new, old)  # noqa: E731
        x = x.at[hi].set(pick(xa2, xb)).at[lo].set(pick(xb2, xa))
        z = z.at[hi].set(pick(za2, zb)).at[lo].set(pick(zb2, za))
        return x, z, acc, parts

    @jax.jit
    def lower(key, x, z, grid, jj, xhat):
        x2, z2, _ = vdown(jax.random.split(key, x.shape[0]), x, z, grid, jj, xhat, False)
        moved = (grid[0][:, 0] < grid[0][:, -1])[:, None] & jnp.all(jnp.isfinite(x2), axis=1, keepdims=True) & jnp.all(jnp.isfinite(z2), axis=1, keepdims=True)
        return jnp.where(moved, x2, x), jnp.where(moved, z2, z)

    return SimpleNamespace(exchange=exchange, lower=lower)


def make_tie_measure(log_prior, scene_idx, sigma_min, sigma_max, n_steps=24):
    """
    Jitted measure(keys, x, z, rho) -> (slots, n_scene): for every slot ONE clean scene drawn given its z (at its
    level rho) and the squared distance, per scene pixel, of that scene from D(z). The draw is `n_steps` ancestral
    steps of the prior's reverse diffusion, geometric in the noise level from rho down to sigma_min (each step the
    Gaussian of the lower level given the upper one and its Tweedie mean), then the Tweedie mean at sigma_min: the
    residual of that last denoising is not in the result. A slot already at sigma_min returns zeros. The non-scene
    entries of x ride along. The mean over draws (and over slots at one level) is the tie's measured variance less
    that residual.
    """
    sidx = jnp.asarray(scene_idx)
    score = jax.grad(log_prior)
    span = float(np.log(sigma_max / sigma_min))

    def den(x, z, rho):
        return z + rho**2 * score(x.at[sidx].set(z), jnp.clip(jnp.log(rho / sigma_min) / span, 0.0, 1.0))[sidx]

    def one(key, x, z, rho):
        r = jnp.maximum(rho * (sigma_min / rho) ** (jnp.arange(n_steps + 1, dtype=z.dtype) / n_steps), sigma_min)
        d0 = den(x, z, r[0])

        def step(carry, inp):
            zc, dc = carry
            k, r_hi, r_lo = inp
            f = jnp.minimum(r_lo**2 / r_hi**2, 1.0)
            zn = dc + f * (zc - dc) + r_lo * jnp.sqrt(1.0 - f) * jax.random.normal(k, zc.shape, zc.dtype)
            return (zn, den(x, zn, r_lo)), None

        (_, dc), _ = jax.lax.scan(step, (z, d0), (jax.random.split(key, n_steps), r[:-1], r[1:]))
        return (dc - d0) ** 2

    return jax.jit(jax.vmap(one))


def interp_log(log_rho, log_rho_tab, log_v_tab):
    """log_v_tab (levels, pixels), given at the ascending log_rho_tab, interpolated linearly to log_rho (any shape);
    held at the ends. Returns log_rho.shape + (pixels,)."""
    lr = np.asarray(log_rho, dtype=np.float64)
    i = np.clip(np.searchsorted(log_rho_tab, lr) - 1, 0, len(log_rho_tab) - 2)
    f = np.clip((lr - log_rho_tab[i]) / np.maximum(log_rho_tab[i + 1] - log_rho_tab[i], 1e-12), 0.0, 1.0)[..., None]
    return (1.0 - f) * log_v_tab[i] + f * log_v_tab[i + 1]


def make_clean_draw(log_prior, scene_idx, sigma_min, sigma_max, n_steps=24):
    """
    Jitted draw(keys, x, z, rho) -> (D(z), clean), each (slots, n_scene): for every slot the Tweedie mean of its z at
    its level rho and ONE clean scene drawn given that z. The draw is the recursion of make_tie_measure (`n_steps`
    ancestral steps down to sigma_min, then the Tweedie mean there) plus a stand-in for the residual of that last
    denoising: with d the denoised scene and n white noise, d - D(d + sigma_min n). A slot at sigma_min gets
    D(z) plus that stand-in alone. The non-scene entries of x ride along.
    """
    sidx = jnp.asarray(scene_idx)
    score = jax.grad(log_prior)
    span = float(np.log(sigma_max / sigma_min))

    def den(x, z, rho):
        return z + rho**2 * score(x.at[sidx].set(z), jnp.clip(jnp.log(rho / sigma_min) / span, 0.0, 1.0))[sidx]

    def one(key, x, z, rho):
        k_steps, k_last = jax.random.split(key)
        r = jnp.maximum(rho * (sigma_min / rho) ** (jnp.arange(n_steps + 1, dtype=z.dtype) / n_steps), sigma_min)
        d0 = den(x, z, r[0])

        def step(carry, inp):
            zc, dc = carry
            k, r_hi, r_lo = inp
            f = jnp.minimum(r_lo**2 / r_hi**2, 1.0)
            zn = dc + f * (zc - dc) + r_lo * jnp.sqrt(1.0 - f) * jax.random.normal(k, zc.shape, zc.dtype)
            return (zn, den(x, zn, r_lo)), None

        (_, dc), _ = jax.lax.scan(step, (z, d0), (jax.random.split(k_steps, n_steps), r[:-1], r[1:]))
        last = dc - den(x, dc + sigma_min * jax.random.normal(k_last, dc.shape, dc.dtype), jnp.asarray(sigma_min, z.dtype))
        return d0, dc + last

    return jax.jit(jax.vmap(one))


def make_tie_match(images, weight, scene_idx, n_iter=8, m_step=0.02):
    """
    match(x, d0, clean, u, w0, m0) -> (w, m, info): the variance w and mean shift m of a white Gaussian tie about
    d0 - m that the forward model cannot tell from the clean draws, for the slots of ONE level.

    x (S, dim) the slots' full parameter vectors, d0 (S, n_scene) their D(z), clean (S, n_draw, n_scene) clean scenes
    drawn given their z, u (S, n_probe, n_scene) white noise, w0 / m0 the starting guesses. images(x) is the
    flattened model images of a parameter vector, weight (n_data,) the inverse data variance. With F(scene) the
    images of a slot's vector with its scene replaced:

      w   the mean over draws of sum(weight (F(scene) - F(d0))^2) is the same for the clean draws and for the scenes
          d0 - m + sqrt(w) u (secant iteration in log w);
      m   the mean images of the two sets agree in least squares under `weight` (Gauss-Newton with a finite
          difference of size m_step, redone at every w).

    info: the two mean squares at the end ("target", "tie"), the rms mean image offset of the clean draws and what
    is left of it against the tie's ("offset", "offset_left", both in data sigma per pixel), "iterations".
    """
    sidx = jnp.asarray(scene_idx)
    wt = jnp.asarray(weight, DTYPE)
    render = jax.vmap(lambda x, s: images(x.at[sidx].set(s)))  # (S, dim), (S, n_scene) -> (S, n_data)
    over_draws = lambda x, f0, scenes: jax.vmap(lambda s: render(x, s), in_axes=1, out_axes=1)(scenes) - f0[:, None]  # noqa: E731
    stats = lambda diff: (jnp.mean(diff, axis=1), jnp.mean(jnp.sum(wt * diff**2, axis=-1)))  # noqa: E731

    @jax.jit
    def target(x, d0, clean):
        f0 = render(x, d0)
        return (f0,) + stats(over_draws(x, f0, clean))

    @jax.jit
    def probe(x, d0, f0, u, m, w):
        return stats(over_draws(x, f0, d0[:, None] - m + jnp.sqrt(w) * u))

    wt_np = np.asarray(weight, dtype=np.float64)

    def match(x, d0, clean, u, w0, m0):
        f0, mean_t, ms_t = target(x, d0, clean)
        mean_t, ms_t = np.asarray(mean_t, dtype=np.float64), float(ms_t)
        if not np.isfinite(ms_t) or ms_t <= 0.0:
            return float(w0), float(m0), {"target": ms_t, "tie": np.nan, "offset": np.nan, "offset_left": np.nan, "iterations": 0}
        call = lambda m, w: tuple(np.asarray(a, dtype=np.float64) for a in probe(x, d0, f0, u, jnp.asarray(m, DTYPE), jnp.asarray(w, DTYPE)))  # noqa: E731

        def fit(lw, m):  # the shift at this width, then the log ratio of the two mean squares
            w = float(np.exp(lw))
            for _ in range(2):
                mean_q, _ = call(m, w)
                slope = (call(m + m_step, w)[0] - mean_q) / m_step
                den = np.sum(wt_np * slope**2)
                if not np.isfinite(den) or den <= 0.0:
                    break
                m = float(np.clip(m - np.sum(wt_np * (mean_q - mean_t) * slope) / den, -5.0, 5.0))
            mean_q, ms_q = call(m, w)
            return float(np.log(max(float(ms_q), 1e-300) / ms_t)), m, mean_q, float(ms_q)

        lw_a = float(np.log(w0))
        r_a, m, mean_q, ms_q = fit(lw_a, float(m0))
        lw_b, done = lw_a - float(np.clip(r_a, -2.0, 2.0)), 1  # where the mean square is linear in w this is exact
        best = (abs(r_a), lw_a, m, mean_q, ms_q)
        for done in range(2, n_iter + 1):
            r_b, m, mean_q, ms_q = fit(lw_b, m)
            if not np.isfinite(r_b):
                break
            if abs(r_b) < best[0]:
                best = (abs(r_b), lw_b, m, mean_q, ms_q)
            if abs(r_b) < 0.01 or r_b == r_a:
                break
            step = float(np.clip(-r_b * (lw_b - lw_a) / (r_b - r_a), -2.0, 2.0))
            lw_a, r_a, lw_b = lw_b, r_b, float(np.clip(lw_b + step, np.log(1e-8), np.log(50.0)))
        _, lw, m, mean_q, ms_q = best
        rms = lambda a: float(np.sqrt(np.mean(wt_np * a**2)))  # noqa: E731
        return float(np.exp(lw)), m, {"target": ms_t, "tie": ms_q, "offset": rms(mean_t), "offset_left": rms(mean_q - mean_t), "iterations": done}

    return match


def sub_grid(rho_lo, rho_hi, n_sub, tables):
    """The exchange's grid between levels rho_lo and rho_hi (arrays (pairs,)): tables(rho) of the
    n_sub + 1 sub-levels spaced geometrically from rho_lo to rho_hi, each (pairs, n_sub + 1)."""
    frac = np.arange(n_sub + 1) / n_sub
    rho = np.asarray(rho_lo, dtype=np.float64)[:, None] ** (1.0 - frac) * np.asarray(rho_hi, dtype=np.float64)[:, None] ** frac
    return tables(rho)


def respace_levels(rho, acceptance):
    """Levels (top first) re-spaced so that every neighbouring pair refuses equally often, judged from each pair's
    measured acceptance: equal steps in the cumulated refusal rate, interpolated in log rho. The ends stay."""
    lam = np.concatenate([[0.0], np.cumsum(np.maximum(1.0 - np.asarray(acceptance, dtype=np.float64), 1e-3))])
    new = np.exp(np.interp(np.linspace(0.0, lam[-1], len(rho)), lam, np.log(rho)))
    new[0], new[-1] = rho[0], rho[-1]
    return new


class NovamacTetherPT(NovamacTether):
    """Novamac with the tether sampler run as parallel tempering over rho (see the module docstring): the same
    inputs, model, initial scene and non-scene blocks as NovamacTether; its own sample() and products. The ladder
    is tether_levels levels from tether_rho_start (the top) to tether_rho_end (the cold level; None: sigma_min),
    num_chains must be a multiple of tether_levels. The tether's schedule settings (tether_cycles, tether_lower_*,
    tether_hold_start, tether_trim_sigma, hold_*) are not used."""

    tether_guide = "denoised"
    tether_soften = 0.0
    tether_move = "joint"
    tether_mean_shift = "excess"
    # The defaults are the working configuration of the full-scale runs (pt7 on the Rubin-like mock: 2 ladders of 8
    # levels to rho 2, softened likelihood, 4096 cycles).
    tether_levels = 8
    tether_rho_start = 2.0
    pt_cycles = 4096  # cycles per slot in all
    pt_burn = 1536  # of which burn-in: the fanned start (first half), then step size adaptation and level re-spacing
    pt_respace_rounds = 5  # rounds of the burn-in after which the levels are re-spaced (one more round follows them)
    pt_substeps = 4  # sub-steps of rho in an exchange
    pt_pin = 30.0  # the stand-in's precision per scene pixel = this x the analytic diagonal curvature; 0: no pinning
    # the diagonal curvature understates how firmly the data hold the scene pixels together, by an amount that differs
    # from one target to the next (30 was found by hand on one mock and refused every exchange on a brighter host). With
    # pt_pin_adapt, pt_pin is only the starting value: at every refresh of the stand-in in the burn-in the exchanges of
    # both parities are tried on the current states, without moving them, at half, the same and twice the strength, and
    # the one with the highest mean log acceptance probability is taken. Frozen with the stand-in at the end of the burn-in
    pt_pin_adapt = True
    pt_drift = True  # z follows the change of the mean shift in pinned pixels
    pt_aim = "centre"  # what the guided steps pull pinned pixels of z towards: "centre" (the stand-in's) or "own" (the state's x)
    pt_closure = "measured"  # closure variance of the reverse steps: "measured" (per-pixel Tweedie residual) or "tie" (the tie's)
    # the tie's variance: "formula" (rho^2 s^2 / (rho^2 + s^2), with tether_mean_shift) or "measured" (per level and scene
    # pixel from clean draws given the slots' z, see the module docstring; no mean shift, no drift, closure = the tie's)
    # "matched" (one variance and one mean shift per level, those at which the forward model cannot tell a scene drawn
    # from the tie from a clean draw given z; drift and closure as for the formula; tether_mean_shift is not used)
    pt_tie = "formula"
    pt_tie_draws = 8  # measured / matched tie: clean draws per slot in one measurement
    # measured / matched tie: reverse-diffusion steps of a clean draw. Each step uses the Tweedie mean as the clean scene,
    # so the draws are too narrow, most on the scales the noise still hides, by up to the fractional change of the noise
    # variance per step: ~20% with 24 steps from 1.5 to 0.087, ~6% with 96
    pt_tie_steps = 24
    pt_tie_update = 0.3  # measured / matched tie: weight of a new measurement in the running average of the burn-in
    pt_tie_probes = 8  # matched tie: white-noise scenes per slot the tie is rendered with
    pt_keep_every = 0  # every this-many-th pair of sweeps keeps x and tests the tie terms (0: never)
    pt_period = 32  # cycles between step size adaptations, Gibbs refreshes and log lines
    pt_refresh_every = 64  # burn-in: the stand-in and the scene masses are recomputed from the chains every this many cycles
    pt_fan_step = 8  # cycles between two steps of the fanned start
    pt_save_every = 64  # cycles between saved states
    # where the slots start: "initial" (every slot at the initial scene) or "prior" (every slot at its OWN scene drawn
    # from the prior, by pt_start_steps reverse-diffusion steps from sigma_max down: starts that are independent of each
    # other and of the data; the likelihood has to pull each one in, which takes burn-in). z is the start's scene noised
    # to the top level either way; the non-scene parameters start at their initial values
    pt_start = "initial"
    pt_start_steps = 256
    # the likelihood's softening above the cold level: the variance per datum at the level rho is the data's plus
    # pt_soften x (rho^2 - rho_cold^2) x diag(J J^T), the variance the model image takes from a scene uncertain by rho
    # per pixel (see the module docstring). Zero at the cold level whatever the value, so the samples' target is the
    # same. 0: the likelihood at full strength at every level. diag(J J^T) takes the scene's uncertainty as independent
    # between the scene pixels under a data pixel, so it averages away: on the Rubin-like mock (9 scene pixels per data
    # pixel, 44 epochs) 1 leaves 80% of the scene curvature at rho 6 and ~1000 (about the scene pixels under a PSF: the
    # uncertainty taken as common to them) is what lets a ladder reach rho 6; the start-up log lists what is kept per level.
    # At 1000 with the top at rho 2 (half the scene curvature kept there) the fluxes are those of the unsoftened ladder and
    # the common sky / scene level direction mixes, which without softening stays with its replica.
    # diag(J J^T) grows as the square of the scene's brightness (the scene is log I), so one number does not carry from
    # one target to the next: on a host 17 times brighter the same 1000 left 0.3% of the curvature at the top and the
    # exchanges stopped. None (the default) therefore sets it at start-up to the value at which the top level keeps
    # pt_soften_keep of the scene curvature (curvature-weighted mean over the scene pixels); a number sets it directly
    pt_soften = None
    pt_soften_keep = 0.5

    @classmethod
    def setting_names(cls):
        own = [k for k, v in vars(NovamacTetherPT).items()
               if not k.startswith("_") and not callable(v) and not isinstance(v, (property, classmethod, staticmethod))]  # fmt: skip
        return sorted(set(super().setting_names()) | set(own))

    def phase_of(self, step):
        return "burn-in" if step <= int(self.pt_burn) else "harvest"

    def sample(self, seed=None):
        """Run the parallel tempering and write its products. Returns the trace dict (also kept as self.trace)."""
        K, C, n_sub = int(self.tether_levels), int(self.num_chains), int(self.pt_substeps)
        cycles, burn, period = int(self.pt_cycles), int(self.pt_burn), int(self.pt_period)
        if C % K != 0 or K < 2:
            raise ValueError(f"num_chains ({C}) must be a multiple of tether_levels ({K} >= 2): whole ladders")
        if cycles % period or burn % period or not 0 < burn < cycles:
            raise ValueError("pt_cycles and pt_burn must be multiples of pt_period, with 0 < pt_burn < pt_cycles")
        if str(self.pt_start) not in ("initial", "prior"):
            raise ValueError(f"pt_start must be 'initial' or 'prior', not {self.pt_start!r}")
        if self.pt_soften is not None and not float(self.pt_soften) >= 0.0:
            raise ValueError(f"pt_soften must be None or >= 0, not {self.pt_soften!r}")
        if not 0.0 < float(self.pt_soften_keep) <= 1.0:
            raise ValueError(f"pt_soften_keep must be in (0, 1], not {self.pt_soften_keep!r}")
        if (str(self.tether_guide), str(self.tether_move), float(self.tether_soften)) != ("denoised", "joint", 0.0):
            raise ValueError("the parallel tempering needs tether_guide='denoised', tether_move='joint' and tether_soften=0")
        shift_mode, closure = str(self.tether_mean_shift), str(self.pt_closure)
        if shift_mode not in ("none", "excess", "full") or closure not in ("measured", "tie"):
            raise ValueError("tether_mean_shift must be 'none', 'excess' or 'full' and pt_closure 'measured' or 'tie'")
        if str(self.pt_tie) not in ("formula", "measured", "matched"):
            raise ValueError(f"pt_tie must be 'formula', 'measured' or 'matched', got {self.pt_tie!r}")
        measured, matched = str(self.pt_tie) == "measured", str(self.pt_tie) == "matched"
        tabled = measured or matched  # the tie's variance comes from a table measured during the run
        if measured:  # the tie carries the prior's own variance: nothing to shift, the closure is the tie's
            shift_mode, closure = "none", "tie"
        if matched:  # the shift is measured with the variance
            shift_mode = "matched"
        n_lad = C // K
        level_of = np.tile(np.arange(K), n_lad)  # slot c is ladder c // K at level c % K, level 0 the top
        n_leap_x = int(self.tether_likelihood_steps or self.num_integration_steps)
        n_leap_n = int(self.tether_nuisance_steps or self.nuisance_integration_steps)
        timings = {}
        seed = int(self.seed if seed is None else seed)
        rng = jax.random.key(seed)
        files = self.files
        files.mkdir()
        if self.matmul_precision != _backend.MATMUL_PRECISION:
            _backend.configure(self.matmul_precision)
        log(f"TETHER sampler, PARALLEL TEMPERING; matmul precision {_backend.MATMUL_PRECISION}, backend {jax.default_backend()}")

        with Timer("build model", timings):
            model = self.build_model()
        log(f"{self.name}: {self.n_images} cutouts ({int(self.is_template.sum())} templates), {self.n_sources} point source(s)")
        for line in self.geometry_report():
            log(line)
        with ck.ValidContext(model):
            x0, group1 = model.get_values()
        x0, group1 = jnp.asarray(x0, dtype=DTYPE), jnp.asarray(group1, dtype=DTYPE)
        as_dev = lambda a: jnp.asarray(np.asarray(a), dtype=DTYPE)  # noqa: E731
        dim = x0.shape[0]
        log_lik, log_prior, images = make_log_parts(model, group1)
        log_prior_nuisance = make_nuisance_log_prior(model, group1)
        sde = sampler_sde(model)
        sigma_fn = make_sigma_fn(sde)
        sigma_min, sigma_max = float(sde.sigma_min), float(sde.sigma_max)
        pix = model.models.pixelated_batch_model.model
        scene_idx = block_indices(model, [pix.I.logI])
        scene_dev_idx = jnp.asarray(scene_idx)
        nuisance_idx = np.setdiff1d(np.arange(dim), scene_idx)
        n_scene = len(scene_idx)
        log_lik_nuisance = make_nuisance_log_lik(model, group1, pix.I.logI)
        log_lik_scene = make_scene_log_lik(model, group1, pix.I.logI)
        scene_mask = np.zeros(dim)
        scene_mask[scene_idx] = 1.0
        tie = float(self.tether_tie)
        prior_scale = self.prior.config["sde"].get("data_std")
        if prior_scale is None:
            raise ValueError("the denoised guide needs the prior's data_std (sde.data_std in its config.json)")
        prior_scale = float(prior_scale)
        rho_cold = sigma_min if self.tether_rho_end is None else float(self.tether_rho_end)
        rho_top = float(self.tether_rho_start)
        if not sigma_min <= rho_cold < rho_top <= sigma_max:
            raise ValueError(f"need sigma_min ({sigma_min:g}) <= tether_rho_end ({rho_cold:g}) < tether_rho_start ({rho_top:g}) <= sigma_max ({sigma_max:g})")
        rho_end = np.linspace(rho_top, rho_cold, K)  # the levels' places after the fanned start, top first: equal steps in rho

        if self.prior_energy_offset:  # as the other samplers (it must precede the first trace of log_prior); the exchange never reads the prior's density
            rng, key_off = jax.random.split(rng)
            with Timer("prior energy offset calibration", timings):
                calibrate_prior_offset(model, np.asarray(x0)[scene_idx].reshape(pix.I.shape), key_off, self.prior_offset_sigmas)
        with Timer("Jacobian diagonals: geometry (analytic, includes compile)", timings):
            jac = SceneJacobian(
                self.crpix, self.crtan, self.CD, self.ps_center[0], self.scene_pixel_scale, pix.I.shape, self.data.shape[1:],
                self.weight, self.mask, self.psf_n, self.psf_Rd, self.psf_q, self.psf_PA, self.psf_shape, sub=self.psf_upsample,
            )  # fmt: skip
        for line in self.init_info["report"]:
            log(line)

        # What depends on the level: diffusion time, tie variance, closure variance, mean shift
        cal = None
        if shift_mode == "excess" or closure == "measured" or tabled:
            rng, key_var = jax.random.split(rng)
            sig_cal = np.geomspace(sigma_min, max(rho_top, 2.0 * sigma_min), int(self.tether_shift_sigmas))
            with Timer("Tweedie residual variance calibration (includes compile)", timings):
                cal = calibrate_tweedie_variance(model, images, x0, scene_idx, sig_cal, key_var, None, 1.0, None, int(self.tether_shift_samples))

        tie_tab = None  # the measured / matched tie: (log rho ascending (K,), log variance (K, n_scene) / (K, 1))
        shift_tab = None  # the matched tie: (log rho ascending (K,), mean shift (K,))
        cal_pixel = lambda rho: np.exp(np.interp(np.log(rho), np.log(cal["sigma"]), np.log(cal["pixel"])))  # noqa: E731

        def tables(rho):
            """Per level: rho, t, tie variance, closure variance, mean shift; the last three with a trailing axis over
            the scene pixels (length 1 unless the tie is measured)."""
            rho = np.asarray(rho, dtype=np.float64)
            t = np.clip(np.log(rho / sigma_min) / np.log(sigma_max / sigma_min), 0.0, 1.0)
            if measured:
                w = np.exp(interp_log(np.log(rho), *tie_tab))
                return rho, t, w, w, np.zeros(rho.shape + (1,))
            if matched:
                w = np.exp(interp_log(np.log(rho), *tie_tab))
                tau = np.minimum(cal_pixel(rho)[..., None], w) if closure == "measured" else w
                return rho, t, w, tau, np.interp(np.log(rho), *shift_tab)[..., None]
            w = tether_tie_width(rho, tie, "denoised", prior_scale) ** 2
            v = w if cal is None else np.minimum(np.exp(np.interp(np.log(rho), np.log(cal["sigma"]), np.log(cal["pixel"]))), w)
            shift = {"none": np.zeros_like(w), "full": 0.5 * w, "excess": 0.5 * (w - v)}[shift_mode]
            return rho, t, w[..., None], (v if closure == "measured" else w)[..., None], shift[..., None]

        log(f"{n_lad} ladder(s) of {K} levels, rho = {rho_top:.3g} ... {rho_cold:.3g} in log I (sigma range [{sigma_min:.3g}, {sigma_max:.3g}], "
            f"prior scale {prior_scale:.3g}); {cycles} cycles per slot, {burn} of them burn-in; exchange in {n_sub} sub-steps, "
            f"stand-in precision = {float(self.pt_pin):g} x diagonal curvature{' at the start (adapted in the burn-in)' if self.pt_pin_adapt else ''}, drift {bool(self.pt_drift)}, aim '{self.pt_aim}', "
            f"closure variance '{closure}', mean shift '{shift_mode}', tie variance '{self.pt_tie}', likelihood softening {f'to keep {float(self.pt_soften_keep):g} of the scene curvature at the top' if self.pt_soften is None else f'{float(self.pt_soften):g}'}")  # fmt: skip
        if not tabled:
            log("level tables at the final places; rho: t | tie variance | closure variance | shift")
            for r, t_, w_, tau_, sh_ in zip(*tables(rho_end)):
                log(f"  {r:8.4g}: {t_:.4f} | {w_[0]:9.4g} | {tau_[0]:9.4g} | {sh_[0]:.4g}")

        # Blocks: a chain moves a block while its level's t is at or below the block's release time
        blocks = parameter_blocks(model, self.release_t, {})
        t_release = np.full(dim, np.inf)
        for b in blocks:
            if (b.name == "scene_scale" and self.freeze_scene_scale) or b.name in self.frozen_blocks:
                b.freeze()
            t_release[b.idx] = b.t_earliest
        scale0 = float(pix.scale.npvalue)
        curvature = lambda xs: jac.curvature(np.median(np.exp(2.0 * xs), axis=0).reshape(pix.I.shape), scale0).ravel()  # noqa: E731
        with Timer("Jacobian diagonals (analytic, includes compile)", timings):
            x0_scene = np.asarray(x0, dtype=np.float64)[scene_idx]
            curv_now = curvature(x0_scene[None])
            jj_dev = as_dev(jac.jj_diag(np.exp(2.0 * x0_scene).reshape(pix.I.shape), scale0))
        # The likelihood's softening per level: extra variance = soft_of(rho) x jj, and the scene curvature it leaves
        jj_np, cw = np.asarray(jj_dev, dtype=np.float64), np.maximum(curv_now, 0.0)
        kept_top = lambda k: float(np.sum(cw * jac.softened(k * (rho_top**2 - rho_cold**2) * jj_np).ravel()) / max(np.sum(cw), 1e-300))  # noqa: E731
        if self.pt_soften is not None:
            soften = float(self.pt_soften)
        elif float(self.pt_soften_keep) >= 1.0:
            soften = 0.0
        else:  # the softening at which the top level keeps pt_soften_keep of the scene curvature: bisection in its logarithm
            lo, hi = -9.0, 12.0  # kept_top falls from 1 to 0 as the softening grows
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if kept_top(10.0**mid) > float(self.pt_soften_keep) else (lo, mid)
            soften = 10.0 ** (0.5 * (lo + hi))
            log(f"likelihood softening set to {soften:.4g}: the top level keeps {kept_top(soften):.3f} of the scene curvature (pt_soften_keep {float(self.pt_soften_keep):g})")
        soft_of = lambda r: soften * np.maximum(np.asarray(r, dtype=np.float64) ** 2 - rho_cold**2, 0.0)  # noqa: E731
        soft_tab = None  # (log rho ascending (33,), fraction of the scene curvature kept at that level's softening (33, n_scene))
        if soften > 0:
            with Timer("softened curvature table (includes compile)", timings):
                soft_rho = np.geomspace(rho_cold, rho_top, 33)
                soft_tab = (np.log(soft_rho), np.stack([jac.softened(soft_of(r) * jj_np).ravel() for r in soft_rho]))
            log(f"likelihood softened above the cold level: variance per datum + {soften:g} x (rho^2 - {rho_cold:.3g}^2) x diag(J J^T); the log L of "
                "the cycle lines is each level's own. rho: scene curvature kept (curvature-weighted mean | per-pixel median) | data weight kept (mean)")  # fmt: skip
            wt = np.asarray(jac.weights, dtype=np.float64).ravel()
            for r in rho_end:
                k_ = interp_log(np.log(r), *soft_tab)
                log(f"  {r:8.4g}: {np.sum(cw * k_) / max(np.sum(cw), 1e-300):.4f} | {np.median(k_):.4f} | {np.sum(wt / (1.0 + soft_of(r) * jj_np * wt)) / np.sum(wt):.4f}")
        # the fraction of the curvature kept at the levels rho: rho.shape + (n_scene,), or + (1,) without softening
        kept = lambda r: interp_log(np.log(r), *soft_tab) if soft_tab is not None else np.ones(np.shape(r) + (1,))  # noqa: E731
        with Timer("Gauss-Newton mass matrix (includes compile)", timings):
            inv_mass0, _, flat, _, _ = setup_inverse_mass(model, images, x0, scene_idx, blocks, self.weight, self.mask, scene_curvature=curv_now, likelihood=True)
        t_release[flat] = -np.inf
        log(f"{dim} parameters: {n_scene} scene pixels; {int(np.sum(flat))} coordinates without constraint stay frozen")
        for b in blocks:
            log(f"  {b.name:11s} {len(b.idx):5d} coords, moved by chains at t <= {b.t_earliest:.3g}, median inv_mass0 {np.median(inv_mass0[b.idx]):.3g}")
        lin, gibbs_fn = None, None
        if self.linear_gibbs:
            lin = linear_coordinates(model, flat)
            data_flat, weight_flat = flat_data_weight(model)
            # every slot's refresh reads the data with its level's variance: the extra variance goes in as the slot's "jj", times 1
            gibbs_fn = make_linear_gibbs_fn(images, as_dev(data_flat), as_dev(weight_flat), lambda t: jnp.ones((), DTYPE), lin, per_chain_jj=True, noise=model.meta.noise)
            gibbs_active = as_dev((t_release[lin["idx"]] > -np.inf).astype(np.float64))
        walls = {}
        center_idx = np.concatenate([b.idx for b in blocks if b.name == "ps_center"] or [np.zeros(0, dtype=int)]).astype(int)
        if self.ps_position_range is not None and len(center_idx):
            walls = {"wall_idx": center_idx, "wall_center": self.ps_center.ravel().astype(np.float32),
                     "wall_half": np.full(len(center_idx), self.ps_position_range, dtype=np.float32)}  # fmt: skip

        # Kernels
        run = make_tether_runner(
            log_prior, log_lik_scene, sigma_fn, scene_idx, nuisance_idx, 1, n_leap_x, self.tether_prior_steps, 0.0, tie,
            log_lik_nuisance, log_prior_nuisance, n_leap_n, guide="denoised", prior_scale=prior_scale,
            jacobian=str(self.tether_jacobian), move="joint", per_chain_level=True, tie_variance=tabled, level_extra_var=True, **walls,
        )  # fmt: skip
        plain = lambda x: log_lik(x, jnp.zeros((), DTYPE))  # noqa: E731
        ex = make_exchange(log_prior, log_lik, scene_idx, n_sub, bool(self.pt_drift), str(self.pt_aim))
        plain_loglik = jax.jit(jax.vmap(plain))

        # State: every slot at the top level, x at the initial scene (or at its own draw from the prior), z = that scene noised to the top level
        positions = jnp.tile(x0, (C, 1))
        from_prior = str(self.pt_start) == "prior"
        if from_prior:  # a clean draw given pure noise at sigma_max: a scene of the prior
            rng, key_noise, key_draw = jax.random.split(rng, 3)
            prior_draw = make_clean_draw(log_prior, scene_idx, sigma_min, sigma_max, int(self.pt_start_steps))
            noise = sigma_max * jax.random.normal(key_noise, (C, n_scene), DTYPE)
            scenes = prior_draw(jax.random.split(key_draw, C), positions, noise, jnp.full(C, sigma_max, DTYPE))[1]
            positions = positions.at[:, scene_dev_idx].set(scenes)
        rng, key_start = jax.random.split(rng)
        z = positions[:, scene_dev_idx] + rho_top * jax.random.normal(key_start, (C, n_scene), DTYPE)
        ll0 = np.asarray(plain_loglik(positions))
        log(f"every slot starts at the top level: x at {'its own draw from the prior' if from_prior else 'the initial scene'} "
            f"(log likelihood {'%.6g ... %.6g' % (ll0.min(), ll0.max()) if from_prior else '%.6g' % ll0[0]}), z at that scene + N(0, {rho_top:.3g}^2)")
        if not np.all(np.isfinite(ll0)):
            raise RuntimeError(f"{self.name}: non-finite log likelihood at the starting point")
        rho = np.full(K, rho_top)
        step_x, step_n = np.full(C, float(self.initial_step_size)), np.full(C, float(self.initial_step_size))
        inv_mass0_dev, t_release_dev = as_dev(inv_mass0), as_dev(t_release)
        ident = np.tile(np.arange(K), (n_lad, 1))  # which replica (by its starting level) sits in each slot
        fresh, delivered = np.zeros((n_lad, K), dtype=bool), 0
        lam_np = xhat_dev = lev = None
        pin = float(self.pt_pin)  # the stand-in's strength; moves in the burn-in with pt_pin_adapt
        grids = {}  # the exchange's grids of the even and odd sweeps, kept until the levels or the stand-in change

        def set_levels(new_rho):
            """The per-slot quantities that follow from the levels (and the scene curvature, and the tie's table)."""
            nonlocal rho, lev
            rho = np.asarray(new_rho, dtype=np.float64)
            _, t, w, _, shift = tables(rho)  # w, shift: (K, 1) or (K, n_scene)
            jac = tether_tie_width(rho, tie, "denoised", prior_scale) ** 2 / (tie * rho) ** 2  # the denoiser's Jacobian, scalar form
            inv_z = 1.0 / (1.0 / rho[:, None] ** 2 + jac[:, None] ** 2 / w)
            inv_x = tether_scene_inverse_mass(curv_now[None, :] * kept(rho)[level_of], rho[level_of, None], 0.0, width=np.sqrt(w)[level_of])
            lev = SimpleNamespace(t=as_dev(t[level_of]), shift=as_dev(shift[level_of, 0]), inv_z=as_dev(inv_z[level_of]), inv_x=as_dev(inv_x),
                                  tie_var=(as_dev(np.broadcast_to(w[level_of], (C, n_scene))),) if tabled else (),
                                  extra=as_dev(soft_of(rho)[level_of, None] * jj_np[None, :]))  # fmt: skip
            grids.clear()

        measure = make_tie_measure(log_prior, scene_idx, sigma_min, sigma_max, int(self.pt_tie_steps)) if measured else None
        v_floor = float(np.exp(np.interp(np.log(sigma_min), np.log(cal["sigma"]), np.log(cal["pixel"])))) if measured else 0.0

        def measure_tie(cycle, zs, levels, weight):
            """One measurement of the tie's variance per level and scene pixel, from clean draws given zs (slots,
            n_scene) at `levels` (K,), mixed into the table with `weight` (1: it replaces the table)."""
            nonlocal tie_tab, rng
            levels = np.asarray(levels, dtype=np.float64)
            n_draw, total = int(self.pt_tie_draws), np.zeros((C, n_scene))
            with Timer("tie variance measurement", timings, quiet=True):
                for _ in range(n_draw):
                    rng, key = jax.random.split(rng)
                    total += np.asarray(measure(jax.random.split(key, C), positions, zs, as_dev(levels[level_of])), dtype=np.float64)
            new = total.reshape(n_lad, K, n_scene).mean(axis=0) / n_draw + v_floor
            if not np.all(np.isfinite(new)):
                log(f"    WARNING: non-finite tie variance measured at cycle {cycle}; the table is kept")
                return
            if tie_tab is not None and weight < 1.0:
                new = (1.0 - weight) * np.exp(interp_log(np.log(levels), *tie_tab)) + weight * new
            order = np.argsort(levels)
            tie_tab = (np.log(levels[order]), np.log(new[order]))
            trace["tie_rho"], trace["tie_variance"] = levels.astype(np.float32), new.astype(np.float32)
            w_f = tether_tie_width(levels, tie, "denoised", prior_scale) ** 2
            v_f = np.exp(np.interp(np.log(levels), np.log(cal["sigma"]), np.log(cal["pixel"])))
            q = np.quantile(new, [0.05, 0.5, 0.95], axis=1)
            log(f"tie variance measured at cycle {cycle} ({n_draw} clean draws per slot, {int(self.pt_tie_steps)} reverse steps, weight {weight:g}); "
                "rho: per-pixel 5% | median | 95% | mean || prior-average Tweedie residual | formula")  # fmt: skip
            for k in range(K):
                log(f"  {levels[k]:8.4g}: {q[0, k]:9.4g} | {q[1, k]:9.4g} | {q[2, k]:9.4g} | {new[k].mean():9.4g} || {v_f[k]:9.4g} | {w_f[k]:9.4g}")

        draw = make_clean_draw(log_prior, scene_idx, sigma_min, sigma_max, int(self.pt_tie_steps)) if matched else None
        match = make_tie_match(images, flat_data_weight(model)[1], scene_idx) if matched else None

        def match_tie(cycle, zs, levels, weight):
            """One measurement of the matched tie (variance and mean shift per level), from clean draws given zs
            (slots, n_scene) at `levels` (K,) pushed through the forward model, mixed into the tables with `weight`."""
            nonlocal tie_tab, shift_tab, rng
            levels = np.asarray(levels, dtype=np.float64)
            n_draw, n_probe = int(self.pt_tie_draws), int(self.pt_tie_probes)
            with Timer("tie matching", timings, quiet=True):
                clean = []
                for _ in range(n_draw):
                    rng, key = jax.random.split(rng)
                    d0, cl = draw(jax.random.split(key, C), positions, zs, as_dev(levels[level_of]))
                    clean.append(cl)
                clean = jnp.stack(clean, axis=1)  # (C, n_draw, n_scene)
                rng, key = jax.random.split(rng)
                u = jax.random.normal(key, (n_lad, n_probe, n_scene), DTYPE)
                w_f, v_f = tether_tie_width(levels, tie, "denoised", prior_scale) ** 2, cal_pixel(levels)
                if tie_tab is not None:
                    w_old, m_old = np.exp(interp_log(np.log(levels), *tie_tab))[:, 0], np.interp(np.log(levels), *shift_tab)
                else:
                    w_old, m_old = w_f, 0.5 * np.clip(w_f - v_f, 0.0, None)
                new_w, new_m, infos = np.zeros(K), np.zeros(K), []
                for k in range(K):
                    sl = jnp.asarray(np.nonzero(level_of == k)[0])
                    new_w[k], new_m[k], info = match(positions[sl], d0[sl], clean[sl], u, w_old[k], m_old[k])
                    infos.append(info)
            if not (np.all(np.isfinite(new_w)) and np.all(new_w > 0) and np.all(np.isfinite(new_m))):
                log(f"    WARNING: the tie matching failed at cycle {cycle}; the tables are kept")
                return
            raw_w, raw_m = new_w.copy(), new_m.copy()
            if tie_tab is not None and weight < 1.0:
                new_w, new_m = (1.0 - weight) * w_old + weight * new_w, (1.0 - weight) * m_old + weight * new_m
            order = np.argsort(levels)
            tie_tab, shift_tab = (np.log(levels[order]), np.log(new_w[order])[:, None]), (np.log(levels[order]), new_m[order])
            trace["tie_rho"], trace["tie_variance"], trace["tie_shift"] = levels.astype(np.float32), new_w.astype(np.float32), new_m.astype(np.float32)
            log(f"tie matched at cycle {cycle} ({n_draw} clean draws and {n_probe} white scenes per slot, weight {weight:g}); rho: variance | shift "
                "(this measurement: variance | shift | mean image offset of the clean draws, left after the shift [data sigma] | iterations) "
                "|| formula variance | its excess shift | prior-average per-pixel Tweedie residual")  # fmt: skip
            for k in range(K):
                log(f"  {levels[k]:8.4g}: {new_w[k]:9.4g} | {new_m[k]:8.4g} ({raw_w[k]:9.4g} | {raw_m[k]:8.4g} | {infos[k]['offset']:.3g}, {infos[k]['offset_left']:.3g} | "
                    f"{infos[k]['iterations']}) || {w_f[k]:9.4g} | {0.5 * max(w_f[k] - v_f[k], 0.0):8.4g} | {v_f[k]:9.4g}")  # fmt: skip

        refresh_tie = measure_tie if measured else match_tie

        def refresh_standin(cycle):
            """The stand-in for the likelihood and the scene masses, from the chains' current scenes."""
            nonlocal curv_now, lam_np, xhat_dev, pin
            xs = np.asarray(positions[:, scene_dev_idx], dtype=np.float64)
            new = curvature(xs)
            if np.all(np.isfinite(new)):
                curv_now = new
            xhat_dev = as_dev(np.median(xs, axis=0))
            if bool(self.pt_pin_adapt) and cycle > 0 and pin > 0:
                tries = [0.5 * pin, pin, 2.0 * pin]
                score = [pin_score(p_, jax.random.fold_in(rng, 7)) for p_ in tries]  # the same random numbers for the three
                if np.any(np.isfinite(score)):
                    pin = tries[int(np.nanargmax(score))]
                log(f"stand-in strength {tries[1]:.4g} -> {pin:.4g}: mean log acceptance probability of the exchanges at half / the same / twice "
                    f"the strength {score[0]:.4g} / {score[1]:.4g} / {score[2]:.4g}")  # fmt: skip
            lam = lam_np = pin * np.maximum(curv_now, 0.0)  # at the cold level; kept(rho) of it above
            _, _, w, _, _ = tables(rho)
            pinned = [int(np.sum(lam * kept(r) * w_ > 1.0)) for r, w_ in ((rho[0], w[0]), (rho[-1], w[-1]))]
            log(f"stand-in refreshed at cycle {cycle}: precision max {lam.max():.3g}, {int(np.sum(lam > 0))} pixels with data; "
                f"pixels more pinned by the data than by the tie: {pinned[0]} at the top level, {pinned[1]} at the cold level")  # fmt: skip
            set_levels(rho)

        n_pair = K // 2  # pairs per ladder of a sweep; an odd sweep of an even ladder has one fewer and is padded

        def pin_score(strength, key):
            """The mean log acceptance probability of the exchanges of both parities on the current states, were the
            stand-in's strength `strength`; nothing is moved."""
            nonlocal lam_np
            lam_np = strength * np.maximum(curv_now, 0.0)
            grids.clear()
            log_ratio = []
            for parity in (0, 1):
                hi, slots_lo, slots_hi, valid, grid = pair_grid(parity)
                _, _, _, parts = ex.exchange(key, positions, z, slots_lo, slots_hi, valid, grid, jj_dev, xhat_dev, False)
                log_ratio.append(np.asarray(parts, dtype=np.float64).reshape(n_lad, n_pair, -1)[:, : len(hi)].sum(-1).ravel())
            grids.clear()
            return float(np.mean(np.minimum(np.concatenate(log_ratio), 0.0)))

        def full_grid(rho_lo, rho_hi):
            """The exchange's grid (make_exchange) between the levels rho_lo and rho_hi (pairs,), on the device."""
            g = sub_grid(rho_lo, rho_hi, n_sub, tables)
            lam = np.broadcast_to(lam_np * kept(g[0]), g[0].shape + (n_scene,))
            return tuple(as_dev(a) for a in g) + (as_dev(soft_of(g[0])), as_dev(lam))

        def pair_grid(parity):
            if parity not in grids:
                hi = np.arange(parity, K - 1, 2)
                pad = n_pair - len(hi)
                hi_all, lo_all = np.concatenate([hi, np.zeros(pad, dtype=int)]), np.concatenate([hi + 1, np.full(pad, K - 1)])  # padding: top with cold, never accepted
                base = np.arange(n_lad)[:, None] * K
                valid = np.tile(np.arange(n_pair) < len(hi), n_lad)
                grids[parity] = (hi, jnp.asarray((base + lo_all[None, :]).ravel()), jnp.asarray((base + hi_all[None, :]).ravel()), jnp.asarray(valid),
                                 full_grid(np.tile(rho[lo_all], n_lad), np.tile(rho[hi_all], n_lad)))  # fmt: skip
            return grids[parity]

        # Schedule: fanned start, rounds of burn-in with re-spacing, harvest
        fan_step = int(self.pt_fan_step)
        fan_cycles = (burn // 2 // period) * period
        n_fan = max(1, fan_cycles // fan_step)
        n_round = int(self.pt_respace_rounds) + 1
        per_round = max(period, ((burn - fan_cycles) // n_round // period) * period)
        round_ends = [fan_cycles + (r + 1) * per_round for r in range(n_round - 1) if fan_cycles + (r + 1) * per_round < burn]
        log(f"schedule: fanned start {fan_cycles} cycles ({n_fan} steps), burn-in to cycle {burn} with the levels re-spaced at cycles {round_ends}, "
            f"then {cycles - burn} cycles of harvest; one exchange sweep per cycle")  # fmt: skip
        nan = lambda *shape: np.full(shape, np.nan, dtype=np.float32)  # noqa: E731
        trace = {
            "name": self.name, "sampler": "tether_pt", "settings": json.dumps(self.settings(), default=str), "num_chains": C,
            "levels": K, "ladders": n_lad, "cycles": cycles, "burn": burn, "fan_cycles": fan_cycles, "start_loglik": ll0, "exchange_parts": np.array(EXCHANGE_PARTS),
            "soften": soften, "soften_kept_top": kept_top(soften) if soften > 0 else 1.0, "rho_cold": rho_cold,
            "scene_idx": scene_idx, "scene_shape": np.array(pix.I.shape), "cycles_done": 0,
            "rho": nan(cycles, K), "exchange_accept": nan(cycles, n_lad, K - 1), "exchange_log_ratio": nan(cycles, n_lad, K - 1),
            "exchange_part": nan(cycles, n_lad, K - 1, len(EXCHANGE_PARTS)), "exchange_keep": np.zeros(cycles, dtype=bool),
            "accept_prob": nan(cycles, C), "accept_prob_nuis": nan(cycles, C), "loglik": nan(cycles, C), "logtie": nan(cycles, C),
            "step_size": nan(cycles, C), "step_size_nuis": nan(cycles, C), "replica": np.full((cycles, n_lad, K), -1, dtype=np.int16),
            "delivered": np.zeros(cycles, dtype=np.int32), "saved_cycle": [], "pin": nan(cycles),
            **({"tweedie_sigma": cal["sigma"], "tweedie_pixel": cal["pixel"]} if cal is not None else {}),
        }  # fmt: skip
        self.trace = trace
        files.chains.unlink(missing_ok=True)
        tpath, zpath, z_saved = files.path("pt_trace.npz"), files.path("pt_z.npz"), []

        def save(cycle):
            save_chain_states(model, positions, group1, files.chains)
            trace["saved_cycle"].append(cycle)
            write_trace(tpath, trace)
            z_saved.append(np.asarray(z, dtype=np.float32).reshape((C,) + tuple(pix.I.shape)))
            np.savez(zpath, z=np.stack(z_saved), saved_cycle=np.array(trace["saved_cycle"]))

        if tabled:  # the first table: the initial scene noised to every level's final place, twice
            for weight in (1.0, 0.5):
                rng, key = jax.random.split(rng)
                zs = positions[:, scene_dev_idx] + as_dev(rho_end[level_of, None]) * jax.random.normal(key, (C, n_scene), DTYPE)
                refresh_tie(0, zs, rho_end, weight)
        set_levels(rho)
        refresh_standin(0)
        save(0)
        fmt = lambda a, p=2: np.array2string(np.asarray(a, dtype=np.float64), precision=p, floatmode="fixed", max_line_width=10_000)  # noqa: E731
        per_level = lambda a, f=np.nanmedian: f(np.asarray(a, dtype=np.float64).reshape(n_lad, K), axis=0)  # noqa: E731
        keep_every = int(self.pt_keep_every)
        round_acc = np.zeros((2, K - 1))  # accepted, tried per pair since the last re-spacing
        rewarm, settle = int(self.tether_rewarm_chunks) * period, []

        for c in range(cycles):
            in_burn = c < burn
            if c < fan_cycles and c % fan_step == 0:  # one step of the fanned start: the levels spread, each state taken down with its level
                i = c // fan_step + 1
                new_rho = np.minimum(rho_top ** (1.0 - i / n_fan) * rho_end ** (i / n_fan), rho)  # never upward
                new_rho[0] = rho_top
                rng, key = jax.random.split(rng)
                with Timer("fanned start", timings, quiet=True):
                    positions, z = ex.lower(key, positions, z, full_grid(new_rho[level_of], rho[level_of]), jj_dev, xhat_dev)
                    jax.block_until_ready(positions)
                set_levels(new_rho)
            if tabled and fan_cycles <= c < burn and (c - fan_cycles) % int(self.pt_refresh_every) == 0:  # from the slots' own z
                refresh_tie(c, z, rho, float(self.pt_tie_update))
                set_levels(rho)
            if in_burn and c > 0 and c % int(self.pt_refresh_every) == 0:
                refresh_standin(c)
            if c == fan_cycles:
                round_acc[:] = 0.0
            if c == burn:  # from here on the kernel is fixed: one step size per level, the stand-in and the levels as they are
                if settle:  # the bang-bang adaptation may stop on a step that is one notch too large: take the median of those that worked
                    step_x = settled_step_size([r[0] for r in settle], [r[1] for r in settle], step_x, self.target_acceptance, self.acceptance_tol)
                step_x, step_n = np.tile(per_level(step_x), n_lad), np.tile(per_level(step_n), n_lad)
                round_acc[:] = 0.0
                log(f"burn-in ends at cycle {c}: levels {fmt(rho, 3)}; step sizes per level {fmt(step_x[:K], 3)}, non-scene {fmt(step_n[:K], 3)}; harvest begins")

            rng, key_h, key_e, key_g = jax.random.split(rng, 4)
            with Timer("sampling", timings, quiet=True):
                positions, z, ctrace = run(
                    jax.random.split(key_h, C), positions, z, as_dev(step_x), as_dev(step_x), as_dev(step_n), lev.inv_x, lev.inv_z,
                    inv_mass0_dev, lev.t, lev.extra, t_release_dev, lev.shift, *lev.tie_var,
                )  # fmt: skip
                jax.block_until_ready(positions)
            for name in ("accept_prob", "accept_prob_nuis", "loglik", "logtie"):
                trace[name][c] = np.asarray(ctrace[name])[:, -1]
            trace["step_size"][c], trace["step_size_nuis"][c], trace["rho"][c], trace["pin"][c] = step_x, step_n, rho, pin

            parity = c % 2
            keep = bool(keep_every) and (c // 2) % keep_every == keep_every - 1
            hi, slots_lo, slots_hi, valid, grid = pair_grid(parity)
            with Timer("exchange", timings, quiet=True):
                positions, z, acc, parts = ex.exchange(key_e, positions, z, slots_lo, slots_hi, valid, grid, jj_dev, xhat_dev, keep)
                jax.block_until_ready(positions)
            acc = np.asarray(acc).reshape(n_lad, n_pair)[:, : len(hi)]
            parts = np.asarray(parts, dtype=np.float64).reshape(n_lad, n_pair, -1)[:, : len(hi)]
            trace["exchange_accept"][c][:, hi], trace["exchange_log_ratio"][c][:, hi], trace["exchange_part"][c][:, hi] = acc, parts.sum(-1), parts
            trace["exchange_keep"][c] = keep
            if not keep:
                round_acc[0, hi] += acc.sum(0)
                round_acc[1, hi] += n_lad
            for l_, j in zip(*np.nonzero(acc)):  # the replicas of an accepted pair change slots
                ident[l_, [hi[j], hi[j] + 1]] = ident[l_, [hi[j] + 1, hi[j]]]
            rows = np.arange(n_lad)
            fresh[rows, ident[:, 0]] = True  # a replica is fresh once it has been at the top
            delivered += int(fresh[rows, ident[:, K - 1]].sum())  # and delivers a new sample when it next reaches the cold level
            fresh[rows, ident[:, K - 1]] = False
            trace["replica"][c], trace["delivered"][c], trace["cycles_done"] = ident, delivered, c + 1

            if (c + 1) % period == 0:
                gibbs_acc = None
                if gibbs_fn is not None:
                    with Timer("linear gibbs", timings, quiet=True):
                        positions, g_acc, _, _ = gibbs_fn(jax.random.split(key_g, C), positions, 0.0, lev.extra, gibbs_active)
                        jax.block_until_ready(positions)
                    gibbs_acc = float(np.mean(np.asarray(g_acc)))
                win = slice(c + 1 - period, c + 1)
                acc_x, acc_n = np.nanmean(trace["accept_prob"][win], axis=0), np.nanmean(trace["accept_prob_nuis"][win], axis=0)
                if in_burn:
                    warming = c < rewarm
                    adapt = lambda step, a: adapt_step_size(  # noqa: E731
                        step, a, self.target_acceptance, self.acceptance_tol,
                        self.step_down_warmup if warming else self.step_down, self.step_up_warmup if warming else self.step_up,
                    )  # fmt: skip
                    settle = (settle + [(step_x.copy(), acc_x)])[-4:]
                    step_x = adapt(step_x, acc_x)
                    step_n = np.where(np.isfinite(acc_n), adapt(step_n, acc_n), step_n)
                with np.errstate(invalid="ignore", divide="ignore"):
                    plain_win = ~trace["exchange_keep"][win]
                    ex_acc = np.nanmean(trace["exchange_accept"][win][plain_win], axis=(0, 1)) if plain_win.any() else np.full(K - 1, np.nan)
                    ex_lr = np.nanmedian(trace["exchange_log_ratio"][win][plain_win], axis=(0, 1)) if plain_win.any() else np.full(K - 1, np.nan)
                    ex_parts = np.nanmedian(trace["exchange_part"][win][plain_win], axis=(0, 1)) if plain_win.any() else np.full((K - 1, 6), np.nan)
                phase = "fan" if c < fan_cycles else ("burn" if in_burn else "harvest")
                log(f"cycle {c + 1}/{cycles} [{phase}] rho {fmt(rho, 3)} | exchange accepted per pair (top first) {fmt(ex_acc)} | median log ratio {fmt(ex_lr, 1)} | "
                    f"fresh arrivals at the cold level {delivered} | HMC acc per level {fmt(per_level(acc_x))} eps {fmt(per_level(step_x), 3)} | "
                    f"log L per level {fmt(per_level(trace['loglik'][c]), 1)} | rms tie residual / width {fmt(per_level(np.sqrt(-2.0 * trace['logtie'][c] / n_scene)))}"
                    + (f" | nuis acc {fmt(per_level(acc_n, np.nanmean))}" if np.any(np.isfinite(acc_n)) else "")
                    + (f" | gibbs acc {gibbs_acc:.2f}" if gibbs_acc is not None else ""))  # fmt: skip
                log("    median parts of the log ratio per pair: " + "; ".join(f"{name} {fmt(ex_parts[:, k], 1)}" for k, name in enumerate(EXCHANGE_PARTS)))
                if not np.all(np.isfinite(trace["loglik"][c])):
                    log("    WARNING: non-finite log likelihood in a slot")
            if (c + 1) in round_ends:  # re-space the levels so that every pair refuses equally often
                pair_acc = round_acc[0] / np.maximum(round_acc[1], 1.0)
                new_rho = respace_levels(rho, pair_acc)
                log(f"levels re-spaced at cycle {c + 1} from the round's acceptance {fmt(pair_acc)}: {fmt(rho, 3)} -> {fmt(new_rho, 3)}")
                set_levels(new_rho)
                round_acc[:] = 0.0
            if (c + 1) % int(self.pt_save_every) == 0 or c + 1 == cycles:
                with Timer("save state", timings, quiet=True):
                    save(c + 1)

        pair_acc = round_acc[0] / np.maximum(round_acc[1], 1.0)
        log(f"harvest: exchange accepted per pair (top first) {fmt(pair_acc)}, mean {np.mean(pair_acc):.2f}; fresh arrivals at the cold level {delivered} "
            f"({delivered / n_lad:.1f} per ladder)")  # fmt: skip
        save_json(files.timings, timings)
        try:
            stats = jax.devices()[0].memory_stats()
            if stats and "peak_bytes_in_use" in stats:
                timings["peak_device_memory_GB"] = stats["peak_bytes_in_use"] / 1e9
                save_json(files.timings, timings)
                log(f"peak device memory {stats['peak_bytes_in_use'] / 1e9:.2f} GB ({C} chains)")
        except Exception:  # noqa: BLE001
            pass
        log(f"finished {self.name}; total {sum(v for v in timings.values() if isinstance(v, (int, float))) / 60:.1f} min")
        return trace


__all__ = ["NovamacTetherPT", "make_exchange", "make_tie_measure", "make_clean_draw", "make_tie_match", "interp_log", "sub_grid", "respace_levels", "EXCHANGE_PARTS"]
