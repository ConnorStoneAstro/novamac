"""
The kernels of the annealed tether, the sampler Novamac.sample runs
(inference.py holds the loop; this file the moves).

The idea
--------
The host prior is a diffusion model: it knows the density of a scene with
Gaussian noise of any width rho added (in ln I), and at large rho that
density is smooth and easy to move through. The likelihood is only
meaningful on a clean scene. So the sampler keeps two copies of the scene:

  x  the clean scene the likelihood renders, with the non-scene parameters
     n (sky levels, fluxes, alignment, PSF, positions). It is never noised.
  z  a scene at the prior's noise level rho. The prior is only ever
     evaluated at z with the label rho, which is what it was trained on.

and ties them through the prior's own estimate of the clean scene given the
noisy one, the Tweedie mean D(z) = z + rho^2 score(z):

    pi_rho(x, z, n) = L(y | x, n) * N(x; D(z) - shift, r^2) * p_rho(z) * p(n)
    r^2 = rho^2 s^2 / (rho^2 + s^2)        (s the prior's data_std)

N(D(z), r^2) is the Gaussian approximation of the clean scene given the
noisy one (exact for a Gaussian prior of scale s, at every rho), so with z
integrated out x follows the likelihood times the prior as far as that
approximation holds, and x is never further than a few r <= s from a
denoised scene: the tie carries the prior's structure at every rho. rho
goes down a ladder of levels to the prior's smallest noise level, where the
tie is tight and x, z and the posterior under the prior agree; the run then
ends with plain HMC on that posterior (the hold, hmc.make_hold_runner),
which is what the draws come from.

One cycle at a level
--------------------
  joint move      (x, z) ~ L(y | x, n) N(x; D(z) - shift, r^2) p_rho(z)
                  one Metropolis-corrected HMC transition of both scenes
  non-scene move  n ~ L(y | x, n) p(n), the scene held

x and z move in ONE transition because the tie pins each to the other: a
move that changes the scene needs both to go together, and two alternating
steps, each with the other held, cannot make it. The force on z goes
through the denoiser, dD/dz = 1 + rho^2 H (H the Hessian of log p_rho); it
is taken exactly, by a Hessian-vector product of the prior per leapfrog step
(forward over reverse through the network). The Gaussian approximation's
scalar r^2 / rho^2 is not a usable stand-in: x - D(z) is mostly pixel-scale
noise, which the real denoiser removes, so the scalar form pushes the
leapfrog with a force that is not the density's gradient in every pixel and
the step size collapses.

Softening
---------
While the tie is loose the likelihood's variance is increased by
rho^2 * diag(J J^T), J = d images / d ln I at the chain's own scene
(jacobian.SceneJacobian): a scene that may still be r away from where it
will end is not held to the data more tightly than that. It is part of
pi_rho (every move of the cycle and the linear refresh use it), follows rho
down the ladder and is absent in the hold. The chains' progress is always
read off the plain log likelihood.

The mean shift
--------------
x is ln I and the data see I = exp(x). A scene drawn from N(D(z), r^2) has
mean flux exp(D + r^2 / 2) per pixel; a real scene given z has
exp(D + v / 2), v the true per-pixel variance of ln I given z. The tie is
wider than the truth (r^2 > v), so x would be brighter than a scene of z
should be by exp((r^2 - v) / 2), and the likelihood, which fixes the flux
of x, would push D(z) faint by that. The tie is therefore centred on
D(z) - shift with shift = (r^2 - v) / 2, v measured on the prior's own
samples (sampler.calibrate_tweedie_variance). The shift vanishes where the
tie is as wide as the truth (rho >> s) and where it is tight (rho -> 0).

Between levels z is taken from one noise level to the next by the prior's
own reverse diffusion (make_lower_fn); x is left alone.

Mass matrices (diagonal): x uses 1 / (softened Gauss-Newton curvature +
1 / r^2) per scene pixel (tether_scene_inverse_mass), z uses
1 / (1 / rho^2 + r^2 / rho^4) (the prior at most 1 / rho^2 curved, plus the
tie's curvature in z), the non-scene move the Gauss-Newton masses of
sampler.setup_inverse_mass.
"""

import jax
import jax.numpy as jnp
import numpy as np

from .ddsum import as_pair, dd_add, dd_diff, dd_sum, value_and_grad_dd
from .hmc import fold_into_box, make_reverse_diffusion_step


# One HMC transition
#####################################################################
def hmc_transition(key, q, step_size, inv_mass, active, n_leap, vg, reflect=None):
    """
    One Metropolis-corrected HMC transition of `q` with `n_leap` leapfrog
    steps of size `step_size`, diagonal inverse mass `inv_mass` (an array like
    q or a scalar) and `active` (1 for the coordinates that move, 0 for frozen
    ones; an array or a scalar).

    vg(q) -> ((log density, aux), gradient), the log density a double-float
    pair (ddsum) or a plain number. `reflect(q)` -> (q folded into its box,
    which coordinates crossed a wall an odd number of times) puts reflecting
    walls in the leapfrog. Returns (q, (log density as a pair, aux),
    gradient, acceptance probability, log Metropolis ratio), the first three
    at the state returned. A non-finite proposal is rejected.

    The log Metropolis ratio is the change of (log density - kinetic energy)
    between the two ends of the trajectory, taken from the pairs: the totals
    are 1e4 to 1e5, and a plain float32 difference of them would carry the
    rounding of their sums, which depends on the order of the additions and
    so on the machine.
    """
    velocity_scale = inv_mass * active
    kinetic = lambda p: dd_sum(0.5 * velocity_scale * p * p)  # noqa: E731

    def vg_pair(q):
        (lp, aux), g = vg(q)
        return (as_pair(lp), aux), g

    (lp0, aux0), g0 = vg_pair(q)
    key_p, key_u = jax.random.split(key)
    p = jax.random.normal(key_p, q.shape, q.dtype) / jnp.sqrt(inv_mass) * active
    ke0 = kinetic(p)
    p = p + 0.5 * step_size * g0 * active

    def leap(i, state):
        q, p, _, _, _ = state
        q = q + step_size * velocity_scale * p
        if reflect is not None:
            q, flipped = reflect(q)
            p = jnp.where(flipped, -p, p)
        (lp, aux), g = vg_pair(q)
        p = p + step_size * g * active * jnp.where(i == n_leap - 1, 0.5, 1.0)
        return q, p, lp, aux, g

    q1, p1, lp1, aux1, g1 = jax.lax.fori_loop(0, n_leap, leap, (q, p, lp0, aux0, g0))
    ke1 = kinetic(p1)
    log_alpha = dd_diff(lp1, lp0) - dd_diff(ke1, ke0)
    log_alpha = jnp.where(jnp.isfinite(log_alpha) & jnp.all(jnp.isfinite(q1)), log_alpha, -jnp.inf)
    accept_prob = jnp.minimum(1.0, jnp.exp(log_alpha))
    accept = jax.random.uniform(key_u, dtype=q.dtype) < accept_prob
    pick = lambda a, b: jax.tree_util.tree_map(lambda u, v: jnp.where(accept, u, v), a, b)  # noqa: E731
    return pick(q1, q), (pick(lp1, lp0), pick(aux1, aux0)), pick(g1, g0), accept_prob, log_alpha


# The tether cycle
#####################################################################
TETHER_TRACE = ("logdensity", "loglik", "logprior", "logtie", "accept_prob", "log_alpha", "accept_prob_nuis", "log_alpha_nuis")


def make_tether_runner(log_prior, lik_scene, sigma_fn, scene_idx, nuisance_idx, chunk_steps, prior_scale, nuisance_log_lik, nuisance_log_prior,
                       n_leap=8, n_leap_nuis=8, wall_idx=None, wall_center=None, wall_half=None):  # fmt: skip
    """
    Build the jitted, chain-vmapped function that advances every chain by
    `chunk_steps` tether cycles, each chain at its own level (see the module
    docstring):

        run(keys, x, z, step, step_nuis, inv_mass_x, inv_mass_z, inv_mass, t, extra_var, t_release, shift)
            -> (x, z, trace)

    Per chain (leading chain axis): keys, x (dim,), z (n_scene,), the step
    sizes of the joint and the non-scene move, inv_mass_x (n_scene,) and
    inv_mass_z (a scalar), the inverse masses of x and z in the joint move,
    t the diffusion time of the chain's level (rho = sigma(t)), extra_var
    (n_data,) the likelihood's extra variance per data pixel (the softening)
    and shift, the tie's mean shift at that level. Shared: inv_mass (dim,),
    which the non-scene move reads its coordinates from, and t_release
    (dim,), the diffusion time at or below which a non-scene coordinate
    moves (-inf: never).

    log_prior(x, t) is the model's log prior of the full parameter vector
    (the host prior of its scene entries at sigma(t) plus the non-scene
    priors); it is evaluated with the scene entries replaced by z and the
    other entries held at their values at the start of the chunk, a constant
    the non-scene move's own prior term replaces in the logged density.
    lik_scene(x_scene, x_nuis, extra_var) is hmc.make_scene_log_lik,
    nuisance_log_lik / nuisance_log_prior hmc.make_nuisance_log_lik /
    make_nuisance_log_prior. log_prior, lik_scene and nuisance_log_lik may
    return their total as a double-float pair (ddsum), which the Metropolis
    tests then use in full, or as a plain number. prior_scale is the prior's data_std s.
    wall_idx / wall_center / wall_half put reflecting walls on non-scene
    coordinates (x[wall_idx] stays within wall_center +- wall_half).

    trace: per-step arrays (chains, chunk_steps) named in TETHER_TRACE.
    logdensity is log pi_rho at the state the cycle ends on, loglik the
    softened log likelihood there, logprior the log prior of z plus the
    non-scene priors, logtie the tie's log density; accept_prob / log_alpha
    belong to the joint move, *_nuis to the non-scene move (nan when the
    model has no non-scene coordinate).
    """
    sidx, nidx = jnp.asarray(scene_idx), jnp.asarray(nuisance_idx)
    if not (prior_scale is not None and float(prior_scale) > 0):
        raise ValueError("the tie needs prior_scale > 0 (the prior's data_std)")
    n_s = int(sidx.shape[0])
    nuisance = len(nuisance_idx) > 0
    walls = wall_idx is not None and len(wall_idx) > 0
    if walls:
        wall_idx = jnp.asarray(wall_idx)
        wall_center, wall_half = jnp.asarray(wall_center), jnp.asarray(wall_half)

    def reflect(y):
        inside, flip_w = fold_into_box(y[wall_idx] - wall_center, wall_half, jnp.ones_like(wall_half))
        return y.at[wall_idx].set(inside + wall_center), jnp.zeros(y.shape, bool).at[wall_idx].set(flip_w)

    def single_chain(key, x, z, step, step_n, inv_mass_x, inv_mass_z, inv_mass, t, extra_var, t_release, shift):
        rho = sigma_fn(t)
        w2 = rho**2 * prior_scale**2 / (rho**2 + prior_scale**2)  # the tie's variance r^2
        x_ref = x  # the non-scene entries the prior's evaluations carry (a constant in z)
        prior_vg = value_and_grad_dd(lambda zz: log_prior(x_ref.at[sidx].set(zz), t))
        prior_gv = lambda zz: prior_vg(zz)[::-1]  # noqa: E731  (score, log prior as a pair): the form jax.linearize takes
        lpn_ref = nuisance_log_prior(x_ref)
        active_n = (t <= t_release).astype(x.dtype) * jnp.zeros(x.shape, x.dtype).at[nidx].set(1.0)
        inv_mass_q = jnp.concatenate([inv_mass_x, jnp.broadcast_to(jnp.asarray(inv_mass_z, x.dtype), (n_s,))])

        def cycle(carry, key):
            x, z = carry
            key_q, _, key_n = jax.random.split(key, 3)
            x_nuis = x[nidx]

            # joint move: q = (scene x, z) on L(x) N(x; D(z) - shift, r^2) p_rho(z)
            def vg_q(q):
                xs, zz = q[:n_s], q[n_s:]
                ll, g_ll = value_and_grad_dd(lambda s: lik_scene(s, x_nuis, extra_var))(xs)
                g, hvp, lp = jax.linearize(prior_gv, zz, has_aux=True)
                d = zz + rho**2 * g - shift - xs  # D(z) - shift - x
                g_z = g - (d + rho**2 * hvp(d)) / w2  # the tie's force on z through D(z): -(1 + rho^2 H) d / r^2
                tie = dd_sum(-0.5 * d * d / w2)
                return (dd_add(ll, lp, tie), (ll[0], lp[0], g)), jnp.concatenate([g_ll + d / w2, g_z])

            q, (_, (ll, lpz, gz)), _, acc, la = hmc_transition(key_q, jnp.concatenate([x[sidx], z]), step, inv_mass_q, 1.0, n_leap, vg_q)
            xs, z = q[:n_s], q[n_s:]
            x = x.at[sidx].set(xs)
            d = z + rho**2 * gz - shift - xs
            logtie = -0.5 * jnp.sum(d * d) / w2

            # non-scene move: the free non-scene entries of x on L(x, n) p(n), the scene held
            if nuisance:

                def vg_n(y):
                    def logp(y_nuis):
                        ll = as_pair(nuisance_log_lik(y_nuis, xs, extra_var))
                        lpn = nuisance_log_prior(y.at[nidx].set(y_nuis))
                        hi, lo = dd_add(ll, as_pair(lpn))
                        return hi, (lo, (ll[0], lpn))

                    (hi, (lo, aux)), g_n = jax.value_and_grad(logp, has_aux=True)(y[nidx])
                    return ((hi, lo), aux), jnp.zeros_like(y).at[nidx].set(g_n)

                x, (_, (ll, lpn)), _, acc_n, la_n = hmc_transition(key_n, x, step_n, inv_mass, active_n, n_leap_nuis, vg_n,
                                                                    reflect=reflect if walls else None)  # fmt: skip
            else:
                lpn, acc_n, la_n = lpn_ref, jnp.asarray(jnp.nan, x.dtype), jnp.asarray(jnp.nan, x.dtype)
            lpr = lpz - lpn_ref + lpn
            return (x, z), (ll + logtie + lpr, ll, lpr, logtie, acc, la, acc_n, la_n)

        (x, z), out = jax.lax.scan(cycle, (x, z), jax.random.split(key, chunk_steps))
        return x, z, dict(zip(TETHER_TRACE, out))

    return jax.jit(jax.vmap(single_chain, in_axes=(0, 0, 0, 0, 0, 0, 0, None, 0, 0, None, 0)))


def make_lower_fn(log_prior, sigma_fn, scene_idx, n_steps, max_abs_scene=jnp.inf):
    """
    Jitted, chain-vmapped lower(keys, x, z, t_prev, t) -> z: every chain's z
    taken from noise level sigma(t_prev) to sigma(t) (its own pair, (chains,)
    each) by `n_steps` Heun steps of the prior's reverse diffusion
    (hmc.make_reverse_diffusion_step), the score evaluated at z with the
    non-scene entries of x riding along. x is not changed.
    """
    sidx = jnp.asarray(scene_idx)
    reverse_step = make_reverse_diffusion_step(jax.grad(log_prior), sigma_fn, jnp.asarray(max_abs_scene))

    def single(key, x, z, t_prev, t):
        scene_mask = jnp.zeros(x.shape, x.dtype).at[sidx].set(1.0)
        ts = jnp.linspace(t_prev, t, n_steps + 1)  # linear in t: geometric in sigma
        # a scan, not a Python loop: a loop is unrolled when compiled, which takes minutes for 32 steps of the network
        step = lambda y, inp: (reverse_step(inp[0], y, inp[1], inp[2], scene_mask), None)  # noqa: E731
        y, _ = jax.lax.scan(step, x.at[sidx].set(z), (jax.random.split(key, n_steps), ts[:-1], ts[1:]))
        return y[sidx]

    return jax.jit(jax.vmap(single))


# The ladder and its widths
#####################################################################
def tether_levels(sde, rho_start, rho_end, n_levels):
    """(rho per level, its diffusion time on `sde`): `n_levels` levels spaced
    geometrically from rho_start down to rho_end (None: the schedule's
    sigma_min, t = 0 exactly)."""
    sigma_min, sigma_max = float(sde.sigma_min), float(sde.sigma_max)
    rho_end = sigma_min if rho_end is None else float(rho_end)
    rho_start = min(float(rho_start), sigma_max) if np.isclose(float(rho_start), sigma_max, rtol=1e-4) else float(rho_start)
    if not sigma_min <= rho_end < rho_start <= sigma_max:
        raise ValueError(f"need sigma_min ({sigma_min:g}) <= rho_end ({rho_end:g}) < rho_start ({rho_start:g}) <= sigma_max ({sigma_max:g})")
    rho = np.geomspace(rho_start, rho_end, int(n_levels))
    t = np.minimum(np.log(rho / sigma_min) / np.log(sigma_max / sigma_min), 1.0)
    t[np.isclose(rho, sigma_min, rtol=1e-9)] = 0.0
    return rho, t


def tether_tie_width(rho, prior_scale):
    """The tie's width r in ln I: rho s / sqrt(rho^2 + s^2), s = prior_scale."""
    rho = np.asarray(rho, dtype=np.float64)
    return rho * prior_scale / np.sqrt(rho**2 + prior_scale**2)


def tether_scene_inverse_mass(curvature, rho, width):
    """Inverse mass of x per scene pixel in the joint move: 1 / (softened
    curvature + 1 / width^2), the softened curvature c / (1 + rho^2 c) (exact
    for a scene pixel that is alone under a data pixel, an upper bound
    otherwise) and `width` the tie's."""
    c = np.maximum(np.asarray(curvature, dtype=np.float64), 0.0)
    return 1.0 / (c / (1.0 + rho**2 * c) + 1.0 / width**2)


__all__ = ["TETHER_TRACE", "hmc_transition", "make_tether_runner", "make_lower_fn", "tether_levels", "tether_tie_width", "tether_scene_inverse_mass"]
