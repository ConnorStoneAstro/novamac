"""
The "tether" sampler: an alternative to the annealed predictor-corrector of
hmc.py / Novamac.sample that never forms a Tweedie estimate. EXPERIMENTAL: a
separate path, nothing in the annealed pipeline depends on this file.

The idea
--------
Two copies of the scene, tied by a Gaussian of width rho in log I:

    pi_rho(x, z, n) = L(y | x, n) * N(x - z; rho^2) * p_rho(z) * p(n)

  x  the clean scene the likelihood renders (with the non-scene parameters n).
     It persists from cycle to cycle and from level to level and is never
     noised, so the likelihood is only ever evaluated in its own domain.
  z  a scene at the prior's noise level rho. The host prior is only ever
     evaluated at z with the label rho, its own domain. z enters the model as
     the stored log scene (logI, build_likelihood) and the prior reads that
     directly, so no exponential is taken of a noised scene.

One cycle at a fixed rho is three Metropolis-corrected HMC transitions, each
a valid kernel for pi_rho with the other variables held:

  likelihood step   x   ~ L(y | x, n) N(x; z, rho^2)        no network call
  prior step        z   ~ p_rho(z) N(z; x, rho^2)           no likelihood call
  non-scene step    n   ~ L(y | x, n) p(n)                  as in the annealed sampler

and once per chunk the exact refresh of the sky levels and point source fluxes
(hmc.make_linear_gibbs_fn, at the clean x). rho goes down a ladder of levels;
between two levels z is taken from one noise level to the next by the prior's
own reverse diffusion (a few Heun steps, evaluated at z), x is left alone.
Integrating z out, x is distributed as L(x) p_{sqrt(2) rho}(x): the posterior
under the prior noised at sqrt(2) rho, which tends to the posterior as rho
goes to the prior's sigma_min. The run ends with the annealed sampler's hold:
plain HMC on L(x) p_{sigma_min}(x) started from x, step sizes adapted and
then frozen for the draws (hmc.make_chunk_runner at t = 0, unchanged).

Softening: while the tie is loose the likelihood's variance is increased by
soften * rho^2 * diag(J J^T) (J = d images / d log I at the chains' current
scenes, jacobian.SceneJacobian, refreshed at every level start), the same
form as the annealed sampler's broadening linearised, and without a
log-determinant. It is part of pi_rho (every step uses it), follows rho down
to the last level and is absent in the hold.

The guided tie (tether_guide = "denoised")
------------------------------------------
The plain tie N(x - z; rho^2) holds the clean scene to a NOISY one and the
noisy scene to a clean one: while rho is large it carries no structure. The
guided tie compares the two in the clean space, through the Tweedie mean of z,
D(z) = z + rho^2 score(z), with the width of PiGDM's Gaussian closure:

    pi_rho(x, z, n) = L(y | x, n) * N(x; D(z), r^2) * p_rho(z) * p(n),
    r^2 = rho^2 s^2 / (rho^2 + s^2)        (s the prior's data_std)

  likelihood step   x ~ L(y | x, n) N(x; D(z), r^2)     D(z) from the prior
                                                        step's last score: no
                                                        network call
  prior step        z ~ p_rho(z) N(x; D(z), r^2)        z moves until its
                                                        denoised version
                                                        matches x

N(D(z), r^2) is the Gaussian approximation of the clean scene given the noisy
one, so with z integrated out x follows L(x) times the prior as far as that
approximation holds (exactly for a Gaussian prior of scale s, at every rho),
and x is never further than a few r <= s from a denoised scene. The prior
step's force needs the denoiser's Jacobian, dD/dz = 1 + rho^2 H (H the
Hessian of log p_rho): tether_jacobian = "exact" takes it by a
Hessian-vector product (forward over reverse through the network, about
three score evaluations per leapfrog step in place of one); "scalar" takes
it as r^2 / rho^2, that of the same Gaussian approximation (hmc.Target's
"scalar"), which makes the tie's force (x - D(z)) / rho^2. The Metropolis
test uses the density itself either way, so the step is valid whatever the
Jacobian really is, but the scalar one does NOT work at full scale: x - D(z)
is mostly pixel-scale white noise, which the real denoiser removes (true
Jacobian near 0 there, not r^2 / rho^2), so the leapfrog is pushed by a force
that is not the density's gradient in 16k directions and the step size
collapses (0.001 against the plain tie's 0.1-0.2; mock 000, 2026-12-03).
The annealed sampler is this model with x integrated out by linearising the
likelihood about D(z). No softening is needed (set tether_soften = 0).

The joint move (tether_move = "joint")
-------------------------------------
Two alternating steps, each holding the other variable fixed, cannot cross a
barrier that needs x and z to move together: the tie pins each to the other.
With tether_move = "joint" the likelihood and prior steps are ONE HMC
transition of q = (x, z) on pi_rho, with the same evaluations per leapfrog
step as the two steps had between them (the likelihood at x, the prior and
its Hessian-vector product at z): x and z then cross together. In the toy
(pnp_toy, 2026-12-03) this, with the mean shift below, took the tether's
mode-weight error from 0.2-0.9 to the annealed sampler's 0.05-0.1.

The mean shift (tether_mean_shift)
----------------------------------
x is ln I and the data see I = exp(x). A scene drawn from N(D(z), r^2) has
mean FLUX exp(D + r^2 / 2) per pixel; a real scene given z has
exp(D + v / 2), v the true per-pixel variance of ln I given z. The tie is
wider than the truth (r^2 > v: the measured Tweedie residual per pixel is
3 to 20 times below the formula's r^2), so x is brighter than a scene of z
should be by exp((r^2 - v) / 2), and the likelihood, which fixes the flux of
x, pushes D(z) FAINT by that. tether_mean_shift centres the tie on
D(z) - shift so the two mean fluxes agree: "excess" uses shift =
(r^2 - v) / 2 with v measured on the prior's own samples
(sampler.calibrate_tweedie_variance, "pixel"); it vanishes where the tie is
as wide as the truth (rho >> s) and where the tie is tight (rho -> 0).
"full" uses r^2 / 2 (v = 0). "none" (default) leaves the tie on D(z).

The trim (tether_trim_sigma)
---------------------------
At the end of every level a chain whose log likelihood lies far below the
others' is replaced by a copy of a healthy chain (trim_outliers). A guard
against a chain that has left the population, not a reweighting: weights
computed from each chain's own density double count the posterior (tried in
the toy: tempered resampling and copy proposals thin and sharpen the
population), so nothing is done to chains inside the population's scatter.

Self-paced levels (tether_pace)
-------------------------------
With tether_pace = True the levels are no longer left on a schedule: every
chain goes down, and if need be back up, the ladder on its own evidence, the
plain log likelihood of its x averaged over a block (one tether chunk of
cycles), with two pieces of information from the other chains (LevelPacer):

  down   when its log likelihood has stopped rising (the mean of its last two
         blocks at the level is not above the mean of the two before by more
         than the block-to-block noise, measured across the chains at the
         level) AND it lies inside the level's band: within tether_pace_sigma
         robust standard deviations below the median of the block means of
         every chain that has stopped rising at that level so far (the
         level's pooled history; blocks in which a chain was still rising
         never enter it). The band exists once half the chains have stopped
         rising there; until then the first ones wait.
  low    when it has stopped rising BELOW the band it is let through to
         the next level all the same and named in the log
         (tether_pace_rises = 0, the default). With tether_pace_rises > 0 it
         is first sent UP that many times (also when its acceptance has been
         under stuck_acceptance for that many blocks): z is noised to the
         level above (exact, no network call), x is kept, and the chain does
         that level again. On a toy problem every chain put into a wrong
         mode was sent up, but one level up healed almost none of them: a
         chain has to go back to where the modes still exchange, which is
         another run. So a low chain is taken to the end instead and judged
         there:

At the end of a self-paced run every chain's log likelihood over the draw
phase is compared with the others' (median and robust standard deviation
over the chains): one more than tether_pace_sigma below is marked in the
trace (chain_clipped; chain_low_sigma holds the distances, pace_let_through
the chains that were let through low on the way) and named in the log. The
products still hold every chain; the mark is for whoever reads them.

A visit to a level never lasts longer than the level's tether_cycles and the
tether phase never longer than their sum, so the fixed schedule is the upper
bound. Chains that have finished the last level keep cycling there until all
have; the hold then starts for every chain as before. Nothing is copied
between chains and nothing is reweighted: the rules only decide how long a
chain stays where, and the hold is what the draws come from, as before. The
step sizes of a level are remembered (the median over the chains there), and
its mass matrix is set when the first chain arrives. The trace gains
chunk_level (the level of every chain in every chunk) and pace_* (every
change of level: step, chain, from, to, reason); "t" and the plateaus then
describe the median chain. With the softening (tether_soften > 0) every chain
has its own extra variance, soften * rho^2 * diag(J J^T) at its own level's
rho and its own scene (set when it arrives at a level), and the pacer reads
the plain log likelihood at the end of each block (the softened one is not
comparable between chains or levels).

The start (tether_start)
-----------------------
"scene" (default): every chain's x starts at the initial scene (the drizzled
templates), z at that scene plus noise of the first level. "prior": every
chain starts at its OWN draw of the prior, with nothing of the data in it:
z is taken from the prior's t = 1 marginal (white noise of sigma_max about
the prior's mean) down to the first level by the prior's reverse diffusion,
and x is the same path taken on to t = 0, so (x, z) is a draw of the
tether's joint without the likelihood. tether_start_steps Heun steps in all,
shared between the two stretches in proportion to their length in t. The
chains then begin in different scenes (different modes of the prior) and
the likelihood step has to bring each of them to the data. While it does,
a non-scene parameter would be fitted to a scene that has nothing to do
with the data, so every non-scene block stays at its initial values during
the first level and is free from the second on (or from its own release
time if that is later). The chains are then in different scenes, and the
curvature of the likelihood in ln I goes as the flux squared, so one mass
matrix for all chains fits none of them (tried on a mock: the likelihood
step size collapsed by a factor 10 to 30 and 15 chains of 16 never healed).
Every chain therefore has its OWN likelihood-step mass, from the curvature at
its own scene: at the start, every tether_start_mass_every cycles while it is
at the first level, and on arriving at each level. Needs tether_pace (the
kernel that takes a mass per chain). The initial scene is still what the
non-scene initial values and the hold's first masses come from.

Mass matrices (diagonal): the likelihood step uses 1 / (softened Gauss-Newton
curvature + 1 / rho^2) per scene pixel, the curvature the analytic one the
annealed sampler uses (softened as c / (1 + soften rho^2 c), exact for a
scene pixel that is alone under a data pixel and an upper bound otherwise);
the prior step uses rho^2 / 2 (tie plus a prior at most 1 / rho^2 curved);
the non-scene step the annealed sampler's Gauss-Newton masses.

Products: the same files as Novamac.sample (chain file, trace, Tweedie file,
timings), so the plots and the readers of products.py work unchanged. The
trace's per-step arrays cover the tether phase and the hold; "t" is the
level's diffusion time, the levels are logged as the trace's plateaus, and
the keys accept_prob_z, log_alpha_z, logtie, step_size_z, tether_rho and
chunk_loglik (the plain, unsoftened log likelihood of x at every chunk end)
are added. {name}_tether_z.npz holds z at every saved state of the tether
phase; the Tweedie file holds exp(z + rho^2 score(z)) there.
"""

import json

import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np

from . import _backend
from ._backend import DTYPE
from .hmc import (
    SCORE_FIELDS,
    adapt_step_size,
    block_indices,
    fold_into_box,
    make_chunk_runner,
    make_linear_gibbs_fn,
    make_log_parts,
    make_nuisance_log_lik,
    make_nuisance_log_prior,
    make_predictor_step,
    make_scene_log_lik,
    make_score_fn,
    make_sigma_fn,
    make_target,
    sampler_sde,
    settled_step_size,
)
from .inference import Novamac
from .jacobian import SceneJacobian
from .pace import LevelPacer, _robust_sigma
from .sampler import (
    calibrate_prior_offset,
    calibrate_tweedie_variance,
    flat_data_weight,
    linear_coordinates,
    parameter_blocks,
    save_chain_states,
    setup_inverse_mass,
    start_time,
    write_trace,
)
from .utils import Timer, log, save_json


# One HMC transition
#####################################################################
def hmc_transition(key, q, step_size, inv_mass, active, n_leap, vg, start=None, reflect=None):
    """
    One Metropolis-corrected HMC transition of `q` with `n_leap` leapfrog
    steps of size `step_size`, diagonal inverse mass `inv_mass` (an array like
    q or a scalar) and `active` (1 for the coordinates that move, 0 for frozen
    ones; an array or a scalar).

    vg(q) -> ((log density, aux), gradient); `start`, when given, is that
    tuple at the incoming q (a cached evaluation). `reflect(q)` -> (q folded
    into its box, which coordinates crossed a wall an odd number of times)
    puts reflecting walls in the leapfrog. Returns (q, (log density, aux),
    gradient, acceptance probability, log Metropolis ratio), the first three
    at the state returned. A non-finite proposal is rejected.
    """
    velocity_scale = inv_mass * active
    (lp0, aux0), g0 = vg(q) if start is None else start
    key_p, key_u = jax.random.split(key)
    p = jax.random.normal(key_p, q.shape, q.dtype) / jnp.sqrt(inv_mass) * active
    ke0 = 0.5 * jnp.sum(velocity_scale * p * p)
    p = p + 0.5 * step_size * g0 * active

    def leap(i, state):
        q, p, _, _, _ = state
        q = q + step_size * velocity_scale * p
        if reflect is not None:
            q, flipped = reflect(q)
            p = jnp.where(flipped, -p, p)
        (lp, aux), g = vg(q)
        p = p + step_size * g * active * jnp.where(i == n_leap - 1, 0.5, 1.0)
        return q, p, lp, aux, g

    q1, p1, lp1, aux1, g1 = jax.lax.fori_loop(0, n_leap, leap, (q, p, lp0, aux0, g0))
    ke1 = 0.5 * jnp.sum(velocity_scale * p1 * p1)
    log_alpha = (lp1 - ke1) - (lp0 - ke0)
    log_alpha = jnp.where(jnp.isfinite(log_alpha) & jnp.all(jnp.isfinite(q1)), log_alpha, -jnp.inf)
    accept_prob = jnp.minimum(1.0, jnp.exp(log_alpha))
    accept = jax.random.uniform(key_u, dtype=q.dtype) < accept_prob
    pick = lambda a, b: jax.tree_util.tree_map(lambda u, v: jnp.where(accept, u, v), a, b)  # noqa: E731
    return pick(q1, q), (pick(lp1, lp0), pick(aux1, aux0)), pick(g1, g0), accept_prob, log_alpha


# The tether cycle
#####################################################################
TETHER_TRACE = ("logdensity", "loglik", "logprior", "logtie", "accept_prob", "log_alpha", "accept_prob_z", "log_alpha_z",
                "accept_prob_nuis", "log_alpha_nuis")  # fmt: skip


def make_tether_runner(log_prior, lik_scene, sigma_fn, scene_idx, nuisance_idx, chunk_steps, n_leap=8, n_leap_z=8, soften=1.0, tie=1.0,
                       nuisance_log_lik=None, nuisance_log_prior=None, n_leap_nuis=8, wall_idx=None, wall_center=None, wall_half=None,
                       joint_log_lik=None, guide="plain", prior_scale=None, jacobian="exact", move="alternate", per_chain_level=False,
                       tie_variance=False, level_extra_var=False):  # fmt: skip
    """
    Build the jitted, chain-vmapped function that advances every chain by
    `chunk_steps` tether cycles at one level (see the module docstring):

        run(keys, x, z, step_x, step_z, step_nuis, inv_mass_x, inv_mass_z, inv_mass, t, jj, t_release, shift)
            -> (x, z, trace)

    keys, x (chains, dim), z (chains, n_scene) and the three step sizes carry
    a leading chain axis. inv_mass_x (n_scene,) and inv_mass_z (a scalar) are
    the inverse masses of the likelihood and prior steps, inv_mass (dim,) the
    one the non-scene step reads its coordinates from; t is the level's
    diffusion time (rho = sigma(t)), jj is diag(J J^T) over the flattened
    data and t_release (dim,) the release time of every coordinate (the
    non-scene step moves the non-scene coordinates with t <= t_release).
    shift (a scalar) is the mean shift: x is tied to centre(z) - shift.
    per_chain_level=True: every chain is at its own level (tether_pt), so
    inv_mass_x (chains, n_scene), inv_mass_z, t and shift (chains,) carry the
    chain axis too.
    tie_variance=True (with per_chain_level and the denoised guide): run takes
    one more argument, the tie's variance per chain and scene pixel (chains,
    n_scene), in place of the formula's w2; inv_mass_z may then be per pixel
    too (chains, n_scene). The scalar form of the denoiser's Jacobian stays
    the formula's.
    level_extra_var=True (with per_chain_level): the argument jj carries the
    chain axis (chains, data) and IS the likelihood's extra variance of each
    chain (its level's softening, tether_pt); soften is then not used.

    move="joint": the likelihood and prior steps are one HMC transition of
    (scene x, z) with the step size step_x (step_z is not used), the inverse
    mass inv_mass_x on x and inv_mass_z on z; accept_prob / log_alpha and
    their *_z copies then hold the same numbers. Not with joint_log_lik.

    log_prior(x, t) is the model's log prior of the full parameter vector
    (the host prior of its scene entries at sigma(t) plus the non-scene
    priors): the prior step evaluates it with the scene entries replaced by
    z, the other entries held at their values at the start of the chunk (a
    constant within the chunk, so the cached value stays consistent).
    lik_scene(x_scene, x_nuis, extra_var) is hmc.make_scene_log_lik;
    nuisance_log_lik / nuisance_log_prior as in hmc.make_chunk_runner (the
    non-scene step is skipped without them). The tie's width is tie * rho.
    The likelihood's extra variance is soften * rho^2 * jj for t > 0.

    With `joint_log_lik` (log_lik(x, extra_var) of the full vector) the
    likelihood step moves the scene and the released non-scene coordinates
    together, against L(x, n) N(x; z, w2) p(n) with one step size (step_x)
    and the inverse mass inv_mass_x on the scene, inv_mass elsewhere; there
    is then no separate non-scene step (its trace entries are nan).

    trace: per-step arrays (chains, chunk_steps) named in TETHER_TRACE.
    logdensity is log pi_rho at the state the cycle ends on, loglik the
    (softened) log likelihood there, logprior the log prior of z plus the
    non-scene priors, logtie the tie's log density; accept_prob / log_alpha
    belong to the likelihood step, *_z to the prior step, *_nuis to the
    non-scene step.

    guide="denoised" (needs prior_scale, the prior's data_std s): the tie is
    N(x; D(z), w2) with D(z) = z + rho^2 score(z) and w2 = tie^2 rho^2 s^2 /
    (rho^2 + s^2) in place of N(x; z, (tie rho)^2); see the module docstring.
    The prior step's force takes the denoiser's Jacobian exactly (jacobian=
    "exact": a Hessian-vector product of the prior per leapfrog step) or as
    the scalar rho^2 s^2 / (rho^2 + s^2) / rho^2 ("scalar"); its Metropolis
    test uses the density itself.
    """
    sidx, nidx = jnp.asarray(scene_idx), jnp.asarray(nuisance_idx)
    joint = joint_log_lik is not None
    if guide not in ("plain", "denoised"):
        raise ValueError(f"guide must be 'plain' or 'denoised', got {guide!r}")
    guided = guide == "denoised"
    if jacobian not in ("exact", "scalar"):
        raise ValueError(f"jacobian must be 'exact' or 'scalar', got {jacobian!r}")
    exact = guided and jacobian == "exact"
    if move not in ("alternate", "joint"):
        raise ValueError(f"move must be 'alternate' or 'joint', got {move!r}")
    joint_move = move == "joint"
    if joint_move and joint:
        raise ValueError("the joint (x, z) move cannot be combined with joint_log_lik (the scene + non-scene likelihood step)")
    if guided and not (prior_scale is not None and float(prior_scale) > 0):
        raise ValueError("the denoised guide needs prior_scale > 0 (the prior's data_std)")
    if joint and nuisance_log_prior is None:
        raise ValueError("the joint likelihood step needs nuisance_log_prior")
    if tie_variance and not (per_chain_level and guided):
        raise ValueError("a tie variance per pixel needs per_chain_level=True and the denoised guide")
    if level_extra_var and not per_chain_level:
        raise ValueError("an extra variance per chain needs per_chain_level=True")
    nuisance = not joint and nuisance_log_lik is not None and nuisance_log_prior is not None and len(nuisance_idx) > 0
    walls = wall_idx is not None and len(wall_idx) > 0
    if walls:
        wall_idx = jnp.asarray(wall_idx)
        wall_center, wall_half = jnp.asarray(wall_center), jnp.asarray(wall_half)

    def reflect(y):
        inside, flip_w = fold_into_box(y[wall_idx] - wall_center, wall_half, jnp.ones_like(wall_half))
        return y.at[wall_idx].set(inside + wall_center), jnp.zeros(y.shape, bool).at[wall_idx].set(flip_w)

    def single_chain(key, x, z, step_x, step_z, step_n, inv_mass_x, inv_mass_z, inv_mass, t, jj, t_release, shift, tie_var=None):
        rho = sigma_fn(t)
        f2 = (tie * rho) ** 2  # the tie's force on z is (centre - x) / f2 in both forms (the scalar Jacobian w2 / f2 times 1 / w2)
        w2 = f2 * prior_scale**2 / (rho**2 + prior_scale**2) if guided else f2
        if tie_var is None:  # one variance for every pixel
            quad = lambda d: jnp.sum(d * d) / w2  # noqa: E731  the tie's quadratic form
            pull_exact = lambda d, hvp: (d + rho**2 * hvp(d)) / w2  # noqa: E731  (1 + rho^2 H) d / w2: the tie's force on z through D(z)
            pull_scalar = lambda d: d / f2  # noqa: E731  the same with the scalar Jacobian w2 / f2
        else:  # a variance per pixel: the weights go inside the sums and before the Jacobian
            jac_s, w2 = w2 / f2, tie_var
            quad = lambda d: jnp.sum(d * d / w2)  # noqa: E731
            pull_exact = lambda d, hvp: d / w2 + rho**2 * hvp(d / w2)  # noqa: E731
            pull_scalar = lambda d: jac_s * d / w2  # noqa: E731
        centre = (lambda zz, g: zz + rho**2 * g - shift) if guided else (lambda zz, g: zz - shift)  # what x is tied to: D(z) or z, less the mean shift
        extra_var = jj if level_extra_var else jnp.where(t > 0, soften * rho**2, 0.0) * jj
        x_ref = x  # the non-scene entries the prior step's evaluations carry (a constant in z)
        prior_vg = jax.value_and_grad(lambda zz: log_prior(x_ref.at[sidx].set(zz), t))
        prior_gv = lambda zz: prior_vg(zz)[::-1]  # noqa: E731  (score, log prior): the form jax.linearize takes
        lpn_ref = nuisance_log_prior(x_ref) if (nuisance or joint) else jnp.zeros((), x.dtype)
        nuis_mask = jnp.zeros(x.shape, x.dtype).at[nidx].set(1.0)
        active_n = (t <= t_release).astype(x.dtype) * nuis_mask

        def step(carry, key):
            x, z, lpz, gz = carry
            key_x, key_z, key_n = jax.random.split(key, 3)
            cen = centre(z, gz)

            if joint_move:
                # one transition of q = (scene x, z) on L(x) N(x; centre(z), w2) p_rho(z)
                x_nuis = x[nidx]
                n_s = sidx.shape[0]

                def vg_q(q):
                    xs_, zz = q[:n_s], q[n_s:]
                    ll, g_ll = jax.value_and_grad(lambda s_: lik_scene(s_, x_nuis, extra_var))(xs_)
                    if exact:
                        g, hvp, lp = jax.linearize(prior_gv, zz, has_aux=True)
                        d = centre(zz, g) - xs_
                        g_z = g - pull_exact(d, hvp)
                    else:
                        lp, g = prior_vg(zz)
                        d = centre(zz, g) - xs_
                        g_z = g - pull_scalar(d)
                    return (ll + lp - 0.5 * quad(d), (ll, lp, g)), jnp.concatenate([g_ll + d / w2, g_z])

                q, (_, (ll, lpz, gz)), _, acc_x, la_x = hmc_transition(
                    key_x, jnp.concatenate([x[sidx], z]), step_x, jnp.concatenate([inv_mass_x, jnp.broadcast_to(jnp.asarray(inv_mass_z, x.dtype), (n_s,))]), 1.0, n_leap, vg_q
                )  # fmt: skip
                xs, z = q[:n_s], q[n_s:]
                x = x.at[sidx].set(xs)
                acc_z, la_z = acc_x, la_x
            elif joint:
                # likelihood step on everything released: x against L(x, n) N(x; z, w2) p(n)
                def vg_j(y):
                    def logp(y):
                        ll = joint_log_lik(y, extra_var)
                        lpn = nuisance_log_prior(y)
                        d = y[sidx] - cen
                        return ll + lpn - 0.5 * quad(d), (ll, lpn)

                    return jax.value_and_grad(logp, has_aux=True)(y)

                x, (_, (ll, lpn_j)), _, acc_x, la_x = hmc_transition(
                    key_x, x, step_x, inv_mass.at[sidx].set(inv_mass_x), active_n.at[sidx].set(1.0), n_leap, vg_j,
                    reflect=reflect if walls else None,
                )  # fmt: skip
                xs = x[sidx]
            else:
                # likelihood step: the scene entries of x against L(x, n) N(x; z, w2)
                x_nuis = x[nidx]

                def vg_x(xs):
                    ll, g = jax.value_and_grad(lambda s: lik_scene(s, x_nuis, extra_var))(xs)
                    d = xs - cen
                    return (ll - 0.5 * quad(d), ll), g - d / w2

                xs, (_, ll), _, acc_x, la_x = hmc_transition(key_x, x[sidx], step_x, inv_mass_x, 1.0, n_leap, vg_x)
                x = x.at[sidx].set(xs)

            # prior step: z against p_rho(z) N(x; centre(z), w2), starting from the cached prior value and score at z
            # (done already by the joint move)
            def vg_z(zz):
                if exact:  # the tie's gradient through D(z) = z + rho^2 score(z): -(1 + rho^2 H) d / w2
                    g, hvp, lp = jax.linearize(prior_gv, zz, has_aux=True)
                    d = centre(zz, g) - xs
                    return (lp - 0.5 * quad(d), (lp, g)), g - pull_exact(d, hvp)
                lp, g = prior_vg(zz)
                d = centre(zz, g) - xs
                return (lp - 0.5 * quad(d), (lp, g)), g - pull_scalar(d)

            if not joint_move:
                d0 = cen - xs
                start = None if exact else ((lpz - 0.5 * quad(d0), (lpz, gz)), gz - pull_scalar(d0))
                z, (_, (lpz, gz)), _, acc_z, la_z = hmc_transition(key_z, z, step_z, inv_mass_z, 1.0, n_leap_z, vg_z, start=start)
            d = centre(z, gz) - xs
            logtie = -0.5 * quad(d)

            # non-scene step: the released non-scene entries of x against L(x, n) p(n), the scene held
            if nuisance:

                def vg_n(y):
                    def logp(y_nuis):
                        ll = nuisance_log_lik(y_nuis, xs, extra_var)
                        lpn = nuisance_log_prior(y.at[nidx].set(y_nuis))
                        return ll + lpn, (ll, lpn)

                    (val, aux), g_n = jax.value_and_grad(logp, has_aux=True)(y[nidx])
                    return (val, aux), jnp.zeros_like(y).at[nidx].set(g_n)

                x, (_, (ll, lpn)), _, acc_n, la_n = hmc_transition(key_n, x, step_n, inv_mass, active_n, n_leap_nuis, vg_n,
                                                                    reflect=reflect if walls else None)  # fmt: skip
            else:
                lpn, acc_n, la_n = (lpn_j if joint else lpn_ref), jnp.asarray(jnp.nan, x.dtype), jnp.asarray(jnp.nan, x.dtype)
            lpr = lpz - lpn_ref + lpn
            return (x, z, lpz, gz), (ll + logtie + lpr, ll, lpr, logtie, acc_x, la_x, acc_z, la_z, acc_n, la_n)

        lpz0, gz0 = prior_vg(z)
        (x, z, _, _), out = jax.lax.scan(step, (x, z, lpz0, gz0), jax.random.split(key, chunk_steps))
        return x, z, dict(zip(TETHER_TRACE, out))

    level = 0 if per_chain_level else None
    in_axes = (0, 0, 0, 0, 0, 0, level, level, None, level, 0 if level_extra_var else None, None, level)
    return jax.jit(jax.vmap(single_chain, in_axes=in_axes + ((0,) if tie_variance else ())))


def make_lower_fn(log_prior, sigma_fn, scene_idx, n_steps=2, noise=1.0, max_abs_scene=jnp.inf, per_chain=False):
    """
    Jitted, chain-vmapped lower(keys, x, z, t_prev, t) -> z: z taken from
    noise level sigma(t_prev) to sigma(t) by `n_steps` Heun steps of the
    prior's reverse diffusion (hmc.make_predictor_step; noise = 1 the reverse
    SDE, 0 the probability-flow ODE), the score evaluated at z with the
    non-scene entries of x riding along. x is not changed. per_chain=True:
    t_prev and t carry the chain axis (every chain its own pair of levels).
    """
    sidx = jnp.asarray(scene_idx)
    predictor_step = make_predictor_step(jax.grad(log_prior), sigma_fn, noise, jnp.asarray(max_abs_scene))

    def single(key, x, z, t_prev, t):
        scene_mask = jnp.zeros(x.shape, x.dtype).at[sidx].set(1.0)
        y = x.at[sidx].set(z)
        ts = jnp.linspace(t_prev, t, n_steps + 1)  # linear in t: geometric in sigma
        # a scan, not a Python loop: the loop is unrolled at compile time, which took 5 minutes for 32 steps at full scale
        step = lambda y, inp: (predictor_step(inp[0], y, inp[1], inp[2], scene_mask)[0], None)  # noqa: E731
        y, _ = jax.lax.scan(step, y, (jax.random.split(key, n_steps), ts[:-1], ts[1:]))
        return y[sidx]

    return jax.jit(jax.vmap(single, in_axes=(0, 0, 0, 0, 0) if per_chain else (0, 0, 0, None, None)))


def tether_levels(sde, rho_start, rho_end, n_levels):
    """(rho per level, its diffusion time on `sde`): `n_levels` levels spaced
    geometrically from rho_start down to rho_end (None: the schedule's
    sigma_min, t = 0 exactly)."""
    sigma_min = float(sde.sigma_min)
    rho_end = sigma_min if rho_end is None else float(rho_end)
    sigma_max = float(sde.sigma_max)
    rho_start = min(float(rho_start), sigma_max) if np.isclose(float(rho_start), sigma_max, rtol=1e-4) else float(rho_start)  # "start at sigma_max"
    if not sigma_min <= rho_end < rho_start <= sigma_max:
        raise ValueError(f"need sigma_min ({sigma_min:g}) <= rho_end ({rho_end:g}) < rho_start ({rho_start:g}) <= sigma_max ({sigma_max:g})")
    rho = np.geomspace(rho_start, rho_end, int(n_levels))
    t = np.minimum(np.log(rho / sigma_min) / np.log(sigma_max / sigma_min), 1.0)
    t[np.isclose(rho, sigma_min, rtol=1e-9)] = 0.0
    return rho, t


def tether_scene_inverse_mass(curvature, rho, soften, tie=1.0, width=None):
    """Inverse mass of the likelihood step per scene pixel: 1 / (softened
    curvature + 1 / width^2), the softened curvature c / (1 + soften rho^2 c)
    (see the module docstring) and `width` the tie's (None: tie * rho)."""
    c = np.maximum(np.asarray(curvature, dtype=np.float64), 0.0)
    width = tie * rho if width is None else width
    return 1.0 / (c / (1.0 + soften * rho**2 * c) + 1.0 / width**2)


def trim_outliers(values, n_sigma, rng):
    """
    The chains to trim: those whose value (the chain's log likelihood) lies
    more than `n_sigma` robust standard deviations BELOW the median over
    chains, the robust standard deviation being 1.4826 x the median absolute
    deviation (a Gaussian's). Returns (outliers, sources, median, sigma):
    for each outlier a healthy chain drawn at random to copy. Nothing is
    flagged with fewer than 4 chains, with no spread, or without a healthy
    chain; chains above the median are never touched.

    Why it is safe: the log likelihood of a posterior draw is a sum over
    many data and so close to Gaussian across healthy chains; at 4 sigma a
    healthy chain is removed about 3 times in 100,000. It is not an
    importance weight and corrects nothing among healthy chains; it removes
    a chain that has left the population. A real minority mode whose
    typical log likelihood is more than n_sigma below the majority's would
    be removed too.
    """
    v = np.asarray(values, dtype=np.float64)
    none = np.zeros(0, dtype=int)
    finite = v[np.isfinite(v)]
    if len(finite) < 4:
        return none, none, np.nan, np.nan
    med = float(np.median(finite))
    sigma = 1.4826 * float(np.median(np.abs(finite - med)))
    if sigma <= 0:
        return none, none, med, sigma
    bad = np.flatnonzero(~(v >= med - n_sigma * sigma))  # a non-finite value is an outlier
    good = np.setdiff1d(np.arange(len(v)), bad)
    if len(bad) == 0 or len(good) == 0:
        return none, none, med, sigma
    return bad, rng.choice(good, len(bad)), med, sigma


def tether_tie_width(rho, tie=1.0, guide="plain", prior_scale=None):
    """Width of the tie in log I: tie * rho, or with the denoised guide
    tie * rho s / sqrt(rho^2 + s^2) (s = prior_scale)."""
    rho = np.asarray(rho, dtype=np.float64)
    return tie * rho * (prior_scale / np.sqrt(rho**2 + prior_scale**2) if guide == "denoised" else 1.0)


# The sampler
#####################################################################
class NovamacTether(Novamac):
    """Novamac with the tether sampler in place of the annealed one: the same
    inputs, model, initial scene, non-scene blocks, hold and products; only
    sample() differs. See the module docstring. The annealed schedule's
    settings (sigma_start, warmup_steps, anneal_steps, plateau_*, predictor*,
    ramp_*, renoise_*, tweedie*, mean_correction, likelihood_t, restart_*,
    release_latest_t, mass_refresh, likelihood, freeze_non_scene) are not used."""

    # The ladder of levels: tether_levels values of rho spaced geometrically
    # from tether_rho_start down to tether_rho_end (None: the sampler's
    # sigma_min, i.e. sigma(prior_t_min)), tether_cycles cycles at each (a
    # multiple of chunk_steps). The start is where the tie begins to bind:
    # about 1.8 x the prior's data scale (0.84 in log I for the encoder_v4
    # prior), the toy's best start in the same units. 16 x 224 cycles is the
    # annealed default's number of HMC steps before its hold (512 + 3072).
    tether_rho_start = 1.5
    tether_rho_end = None
    tether_levels = 16
    tether_cycles = 224  # cycles at each level: one number, or one per level (each a multiple of the tether chunk)
    tether_tie = 1.0  # width of the tie in units of rho (of r with the denoised guide)
    # what x is tied to: "plain" z itself, width rho; "denoised" the Tweedie mean D(z), width
    # r = rho s / sqrt(rho^2 + s^2) with s the prior's data_std (the guided tether; use tether_soften = 0 with it)
    tether_guide = "plain"
    # the denoiser's Jacobian in the guided prior step's force: "exact" (a Hessian-vector product of the prior per
    # leapfrog step, about 3 score evaluations in place of 1) or "scalar" (r^2 / rho^2; the step size collapses with it
    # at full scale, see the module docstring)
    tether_jacobian = "exact"
    # "alternate": a likelihood step on x then a prior step on z; "joint": one HMC transition of (x, z) (see the
    # module docstring), tether_likelihood_steps leapfrog steps, the same evaluations per cycle
    tether_move = "alternate"
    # centre the tie on D(z) - shift so that the mean flux of a scene drawn from it is that of a real scene given z:
    # "none", "excess" (shift = (r^2 - v) / 2, v the per-pixel Tweedie residual measured on tether_shift_samples
    # prior samples at tether_shift_sigmas noise levels) or "full" (r^2 / 2). Guided tie only.
    tether_mean_shift = "none"
    # trim at the end of every level (never in the hold): a chain whose log likelihood, averaged over the level's last
    # chunk, is more than this many robust standard deviations below the median over chains is replaced by a copy of a
    # randomly chosen healthy chain (trim_outliers; logged as a restart). None: no trimming. 8 with 16 chains: replayed on
    # finished runs (2026-12-04) a chain frozen by a since-fixed bug sat 14 to 49 sigma low from the second level on,
    # while healthy chains reached -6.8 sigma twice in 480 chain-levels (the width from 16 chains is itself noisy), so
    # 4 trims healthy chains now and then and 8 does not. Chains that go wrong in the hold are out of its reach.
    tether_trim_sigma = 8.0
    tether_shift_samples = 16
    tether_shift_sigmas = 12
    tether_soften = 1.0  # extra likelihood variance = this x rho^2 x diag(J J^T); 0 for none
    tether_prior_steps = 8  # leapfrog steps of the prior step
    # leapfrog steps of the likelihood and non-scene steps of a cycle (None: num_integration_steps and
    # nuisance_integration_steps, which the hold always uses)
    tether_likelihood_steps = None
    tether_nuisance_steps = None
    # True: the likelihood step moves the scene and the released non-scene coordinates together (one HMC
    # transition, one step size), and there is no separate non-scene step in a cycle. The hold is unchanged.
    tether_joint = False
    tether_chunk_steps = None  # cycles per jitted chunk / adaptation period / Gibbs refresh in the tether phase (None: chunk_steps)
    tether_lower_steps = 2  # Heun steps of the prior's reverse diffusion that take z from one level to the next
    tether_lower_noise = 1.0  # their noise fraction (1: reverse SDE, 0: probability-flow ODE)
    tether_rewarm_chunks = 8  # chunks of warmup-rate step size adaptation at the start of the run and of the hold
    # what the hold starts from: "x", the clean scene the likelihood sampled, or "z", the prior-side scene taken to
    # sigma_min by the prior's reverse diffusion (tether_lower_steps steps; as it is if the last level is at
    # sigma_min). x fits the data but carries a per-pixel scatter of the last level's tie width; z is at the hold's
    # own noise level by construction, which matters when the ladder stops above sigma_min.
    tether_hold_start = "x"
    # True: the chains set their own pace down the ladder (see "Self-paced levels" in the module docstring and
    # LevelPacer). A block is one tether chunk; tether_cycles is then the longest a visit to a level may last.
    # tether_pace_blocks: the window the "stopped rising" test and the band read (its halves are compared);
    # tether_pace_sigma: how far below the level's band a settled chain may lie before it is sent up (6: replayed on
    # five finished 16-chain runs, 2026-12-10, it would have sent up one chain in 400 chain-levels, one that did end
    # 37 below the rest; a chain frozen by a since-fixed bug sat below 8 at every level from the second);
    # tether_pace_rises: how often a chain may go up (0: a low chain is let through and judged at the end of the run;
    # one level up healed next to nothing on the toy, 2026-12-10). The trim is not used.
    tether_pace = False
    tether_pace_blocks = 4
    tether_pace_sigma = 6.0
    tether_pace_rises = 0
    # "scene": x starts at the initial scene, z at that scene + noise of the first level. "prior": every chain starts at
    # its own draw of the prior (tether_start_steps Heun steps of its reverse diffusion from t = 1) and the non-scene
    # blocks stay at their initial values during the first level (see "The start" in the module docstring)
    tether_start = "scene"
    tether_start_steps = 256
    tether_start_mass_every = 128  # prior start: cycles between refreshes of a chain's own mass matrix while it is at the first level
    hold_initial_step_size = 0.1  # the hold's scene step size before its adaptation (a different kernel from the tether's)

    @classmethod
    def setting_names(cls):
        own = [k for k, v in vars(NovamacTether).items()
               if not k.startswith("_") and not callable(v) and not isinstance(v, (property, classmethod, staticmethod))]  # fmt: skip
        return sorted(set(super().setting_names()) | set(own))

    def phase_of(self, step):
        scheduled = int(np.sum(np.broadcast_to(np.asarray(self.tether_cycles, dtype=int), (int(self.tether_levels),))))
        return "tether" if step <= getattr(self, "_tether_total", scheduled) else "hold"  # self-paced: where the tether phase did end

    def sample(self, seed=None):
        """Run the tether sampler and its hold, and write the products.
        Returns the trace dict (also kept as self.trace)."""
        n_chunk = int(self.chunk_steps)  # the hold's chunk
        n_tchunk = int(self.tether_chunk_steps or n_chunk)  # the tether phase's
        if self.save_every % n_chunk != 0 or self.save_every % n_tchunk != 0:
            raise ValueError("save_every must be a multiple of chunk_steps and tether_chunk_steps")
        if np.any(np.asarray(self.tether_cycles, dtype=int) % n_tchunk != 0) or self.hold_steps % n_chunk != 0:
            raise ValueError("tether_cycles must be multiples of tether_chunk_steps, hold_steps of chunk_steps")
        if str(self.tether_hold_start) not in ("x", "z"):
            raise ValueError(f"tether_hold_start must be 'x' or 'z', got {self.tether_hold_start!r}")
        n_leap_x = int(self.tether_likelihood_steps or self.num_integration_steps)
        n_leap_n = int(self.tether_nuisance_steps or self.nuisance_integration_steps)
        joint = bool(self.tether_joint)
        move, shift_mode = str(self.tether_move), str(self.tether_mean_shift)
        if shift_mode not in ("none", "excess", "full"):
            raise ValueError(f"tether_mean_shift must be 'none', 'excess' or 'full', got {shift_mode!r}")
        if shift_mode != "none" and str(self.tether_guide) != "denoised":
            raise ValueError("tether_mean_shift needs the denoised guide (tether_guide='denoised')")
        prior_start = str(self.tether_start) == "prior"
        if str(self.tether_start) not in ("scene", "prior"):
            raise ValueError(f"tether_start must be 'scene' or 'prior', got {self.tether_start!r}")
        if prior_start and int(self.tether_start_steps) < 2:
            raise ValueError("tether_start_steps must be at least 2")
        pace = bool(self.tether_pace)
        if prior_start and not pace:
            raise ValueError("tether_start='prior' needs tether_pace (every chain then has its own mass matrix)")
        if prior_start and (int(self.tether_start_mass_every) < n_tchunk or int(self.tether_start_mass_every) % n_tchunk != 0):
            raise ValueError("tether_start_mass_every must be a multiple of the tether chunk")
        C = self.num_chains
        timings = {}
        rng = jax.random.key(self.seed if seed is None else seed)
        trim_rng = np.random.default_rng(int(self.seed if seed is None else seed) + 7919)
        files = self.files
        files.mkdir()
        if self.matmul_precision != _backend.MATMUL_PRECISION:
            _backend.configure(self.matmul_precision)
        log(f"TETHER sampler; matmul precision {_backend.MATMUL_PRECISION}, backend {jax.default_backend()}")

        with Timer("build model", timings):
            model = self.build_model()
        log(f"{self.name}: {self.n_images} cutouts ({int(self.is_template.sum())} templates), {self.n_sources} point source(s)")
        for line in self.geometry_report():
            log(line)
        with ck.ValidContext(model):
            x0, group1 = model.get_values()
        x0 = jnp.asarray(x0, dtype=DTYPE)
        group1 = jnp.asarray(group1, dtype=DTYPE)
        as_dev = lambda a: jnp.asarray(np.asarray(a), dtype=DTYPE)  # noqa: E731
        dim = x0.shape[0]
        log_lik, log_prior, images = make_log_parts(model, group1)
        log_prior_nuisance = make_nuisance_log_prior(model, group1)
        sde = sampler_sde(model)
        sigma_fn = make_sigma_fn(sde)
        pix = model.models.pixelated_batch_model.model
        scene_idx = block_indices(model, [pix.I.logI])
        scene_dev_idx = jnp.asarray(scene_idx)
        nuisance_idx = np.setdiff1d(np.arange(dim), scene_idx)
        n_scene = len(scene_idx)
        log_lik_nuisance = make_nuisance_log_lik(model, group1, pix.I.logI)
        log_lik_scene = make_scene_log_lik(model, group1, pix.I.logI)
        scene_mask = np.zeros(dim)
        scene_mask[scene_idx] = 1.0

        # The ladder
        rho, level_t = tether_levels(sde, self.tether_rho_start, self.tether_rho_end, self.tether_levels)
        n_levels = len(rho)
        cycles = np.broadcast_to(np.asarray(self.tether_cycles, dtype=int), (n_levels,)).copy()  # per level
        cycles_txt = f"{cycles[0]}" if np.all(cycles == cycles[0]) else "/".join(str(c) for c in cycles)
        t_start = float(start_time(sde, float(rho[0])))
        soften, tie = float(self.tether_soften), float(self.tether_tie)
        guide = str(self.tether_guide)
        prior_scale = self.prior.config["sde"].get("data_std")
        if guide == "denoised" and prior_scale is None:
            raise ValueError("the denoised guide needs the prior's data_std (sde.data_std in its config.json)")
        prior_scale = None if prior_scale is None else float(prior_scale)
        width = tether_tie_width(rho, tie, guide, prior_scale)  # the tie's width at every level
        # prior step inverse mass: tie plus a prior at most 1 / rho^2 curved; the denoised tie's curvature in z is width^2 / (tie rho)^4
        inv_mass_z = 0.5 * (tie * rho) ** 2 if guide == "plain" else 1.0 / (1.0 / rho**2 + width**2 / (tie * rho) ** 4)
        log(
            f"{n_levels} levels of {cycles_txt} cycles, rho = {rho[0]:.3g} ... {rho[-1]:.3g} in log I (t = {level_t[0]:.3f} ... {level_t[-1]:.3f}; "
            f"sigma range [{sde.sigma_min:.3g}, {sde.sigma_max:.3g}]); "
            + (f"GUIDED tie: x to the denoised z, width {width[0]:.3g} ... {width[-1]:.3g} (prior scale {prior_scale:.3g}), {self.tether_jacobian} denoiser Jacobian in the prior step" if guide == "denoised" else f"tie width {tie:g} rho")
            + f", likelihood softened by {soften:g} rho^2 diag(JJ^T); "
            f"{n_leap_x} / {self.tether_prior_steps} / {n_leap_n} leapfrog steps (likelihood / prior / non-scene)"
            + ("; JOINT likelihood step (scene + released non-scene coordinates in one transition, no separate non-scene step)" if joint else "")
            + ("; x and z moved TOGETHER in one HMC transition per cycle (tether_move='joint')" if move == "joint" else "")
        )
        if self.prior_t_min > 0:
            log(f"the prior is shown t_a = {self.prior_t_min:g} + {1 - self.prior_t_min:g} t (prior_t_min)")

        prior_offset_table = None
        if self.prior_energy_offset:
            rng, key_off = jax.random.split(rng)
            with Timer("prior energy offset calibration", timings):
                scene_log = np.asarray(x0)[scene_idx].reshape(pix.I.shape)
                prior_offset_table = calibrate_prior_offset(model, scene_log, key_off, self.prior_offset_sigmas)
        with Timer("Jacobian diagonals: geometry (analytic, includes compile)", timings):
            jac = SceneJacobian(
                self.crpix, self.crtan, self.CD, self.ps_center[0], self.scene_pixel_scale, pix.I.shape, self.data.shape[1:],
                self.weight, self.mask, self.psf_n, self.psf_Rd, self.psf_q, self.psf_PA, self.psf_shape, sub=self.psf_upsample,
            )  # fmt: skip
        for line in self.init_info["report"]:
            log(line)

        # The mean shift of the tie at every level (see the module docstring)
        shift = np.zeros(n_levels)
        if shift_mode == "full":
            shift = 0.5 * width**2
        elif shift_mode == "excess":
            rng, key_var = jax.random.split(rng)
            sig_cal = np.geomspace(float(sde.sigma_min), max(float(rho[0]), 2.0 * float(sde.sigma_min)), int(self.tether_shift_sigmas))
            with Timer("Tweedie residual variance calibration (includes compile)", timings):
                cal = calibrate_tweedie_variance(model, images, x0, scene_idx, sig_cal, key_var, None, 1.0, None, int(self.tether_shift_samples))
            v_pix = np.exp(np.interp(np.log(rho), np.log(cal["sigma"]), np.log(cal["pixel"])))  # the true per-pixel variance of ln I given z
            shift = 0.5 * np.clip(width**2 - v_pix, 0.0, None)
            log("mean shift of the tie = (tie width^2 - measured per-pixel Tweedie residual) / 2; rho: tie width^2 | measured | shift")
            for k in range(n_levels):
                log(f"  {rho[k]:8.4g}: {width[k] ** 2:9.4g} | {v_pix[k]:9.4g} | {shift[k]:.4g}")
        if shift_mode != "none":
            log(f"the tie is centred on D(z) - shift ('{shift_mode}'): shift {shift[0]:.3g} ... {shift[-1]:.3g} in ln I")

        # Blocks: free from the start, or released at the first level at or below their release time
        blocks = parameter_blocks(model, self.release_t, {})
        t_release = np.full(dim, np.inf)
        for b in blocks:
            if b.name == "scene_scale" and self.freeze_scene_scale:
                b.freeze()
            if b.name in self.frozen_blocks:
                b.freeze()
                log(f"{b.name} frozen at its initial values (frozen_blocks)")
            if prior_start:  # nothing but the scene moves during the first level (between the first two levels' times: no equality to rely on)
                b.t_earliest = min(b.t_earliest, 0.5 * float(level_t[0] + level_t[1]) if n_levels > 1 else 0.0)
            t_release[b.idx] = np.inf if b.t_earliest >= t_start else -np.inf
        if prior_start:
            log("PRIOR START (tether_start='prior'): every non-scene block stays at its initial values during the first level")
        scale0 = float(pix.scale.npvalue)

        def jacobian_terms(I_sq):
            return jac.curvature(I_sq, scale0).ravel(), jac.jj_diag(I_sq, scale0)

        with Timer("Jacobian diagonals (analytic, includes compile)", timings):
            I0_sq = np.exp(2.0 * np.asarray(x0, dtype=np.float64)[scene_idx]).reshape(pix.I.shape)
            curv_now, jj_now = jacobian_terms(I0_sq)
        if not np.all(np.isfinite(jj_now)):
            raise RuntimeError(f"{self.name}: non-finite Jacobian diagonal")
        with Timer("Gauss-Newton mass matrix (includes compile)", timings):
            inv_mass0, reference_var, flat, gn_curv, precision = setup_inverse_mass(
                model, images, x0, scene_idx, blocks, self.weight, self.mask, scene_curvature=curv_now, likelihood=True
            )
        if np.any(flat):
            t_release[flat] = -np.inf
            log(f"{int(np.sum(flat))} coordinates are constrained by neither the likelihood nor a proper prior and stay frozen")
        log(f"{dim} parameters: {n_scene} scene pixels")
        for b in blocks:
            log(f"  {b.name:11s} {len(b.idx):5d} coords, released at t <= {b.t_earliest:.3g}, median inv_mass0 {np.median(inv_mass0[b.idx]):.3g}")

        # the softening: extra variance = soften * rho^2 * jj for t > 0 (none in the hold)
        soft_pace = pace and soften != 0.0  # self-paced: one extra variance per chain (its level's rho, its own scene)
        broaden_fn = lambda t: jnp.where(t > 0, soften * sigma_fn(t) ** 2, 0.0)  # noqa: E731
        lin, gibbs_fn = None, None
        if self.linear_gibbs:
            lin = linear_coordinates(model, flat)
            data_flat, weight_flat = flat_data_weight(model)
            if soft_pace:  # the extra variance of every chain is handed over as it is
                gibbs_fn = make_linear_gibbs_fn(images, as_dev(data_flat), as_dev(weight_flat), lambda t: jnp.ones((), DTYPE), lin, per_chain_jj=True, noise=model.meta.noise)
            else:
                gibbs_fn = make_linear_gibbs_fn(images, as_dev(data_flat), as_dev(weight_flat), broaden_fn, lin, noise=model.meta.noise)
            log(f"linear Gibbs refresh once per chunk on {int(np.sum(lin['source'] < 0))} sky levels + {int(np.sum(lin['source'] >= 0))} point source fluxes")
        walls = {}
        center_idx = np.concatenate([b.idx for b in blocks if b.name == "ps_center"] or [np.zeros(0, dtype=int)]).astype(int)
        if self.ps_position_range is not None and len(center_idx):
            walls = {"wall_idx": center_idx, "wall_center": self.ps_center.ravel().astype(np.float32),
                     "wall_half": np.full(len(center_idx), self.ps_position_range, dtype=np.float32)}  # fmt: skip
            log(f"point source position walled to +-{self.ps_position_range:g} arcsec of the input position (reflecting)")

        # Kernels
        tether_run = make_tether_runner(
            log_prior, log_lik_scene, sigma_fn, scene_idx, nuisance_idx, n_tchunk, n_leap_x, self.tether_prior_steps,
            soften, tie, log_lik_nuisance, log_prior_nuisance, n_leap_n, joint_log_lik=log_lik if joint else None,
            guide=guide, prior_scale=prior_scale, jacobian=str(self.tether_jacobian), move=move, per_chain_level=pace, level_extra_var=soft_pace, **walls,
        )  # fmt: skip
        lower_fn = make_lower_fn(log_prior, sigma_fn, scene_idx, int(self.tether_lower_steps), float(self.tether_lower_noise), self.max_abs_log_scene)
        lower_each = make_lower_fn(log_prior, sigma_fn, scene_idx, int(self.tether_lower_steps), float(self.tether_lower_noise),
                                   self.max_abs_log_scene, per_chain=True) if pace else None  # fmt: skip
        # the hold: the annealed sampler's kernel at t = 0 (plain likelihood, prior at sigma_min)
        hold_target = make_target(log_lik, log_prior, sigma_fn, as_dev(scene_mask), False, "identity")
        hold_target_scene = make_target(log_lik, log_prior, sigma_fn, as_dev(scene_mask), False, "identity",
                                        lik_scene=log_lik_scene, scene_idx=scene_idx, nuisance_idx=nuisance_idx)  # fmt: skip
        hold_run = make_chunk_runner(
            hold_target_scene, broaden_fn, sigma_fn, self.num_integration_steps, n_chunk, self.mass_sigma_fraction, 0.0,
            max_abs_scene=self.max_abs_log_scene, predictor=False, nuisance_log_prior=log_prior_nuisance,
            nuisance_steps=self.nuisance_integration_steps, nuisance_log_lik=log_lik_nuisance, nuisance_idx=nuisance_idx,
            scene_idx=scene_idx, reuse_prior=self.reuse_prior_score, carry_score=self.reuse_prior_score, **walls,
        )  # fmt: skip
        score_fn = make_score_fn(hold_target, broaden_fn, scene_idx)
        plain_loglik = jax.jit(jax.vmap(lambda x: log_lik(x, jnp.zeros((), DTYPE))))
        prior_grad = jax.grad(log_prior)
        tweedie_fn = jax.jit(jax.vmap(
            lambda y, t: jnp.exp(y[scene_dev_idx] + sigma_fn(t) ** 2 * prior_grad(y, t)[scene_dev_idx]).reshape(pix.I.shape),
        ))  # fmt: skip

        # Schedule and trace
        tether_total = int(cycles.sum())
        ts = np.concatenate([np.repeat(level_t, cycles), np.zeros(int(self.hold_steps))])
        total = len(ts)
        chunk_bounds = [(s, s + n_tchunk) for s in range(0, tether_total, n_tchunk)] + [(s, s + n_chunk) for s in range(tether_total, total, n_chunk)]
        n_chunks = len(chunk_bounds)
        level_starts = np.concatenate([[0], np.cumsum(cycles)[:-1]]).astype(int)
        draws_from = min(total, tether_total + self.hold_adapt_chunks * n_chunk) if self.hold_steps > 0 else total
        nan = lambda *shape: np.full(shape, np.nan)  # noqa: E731
        trace = {
            "name": self.name,
            "sampler": "tether",
            "settings": json.dumps(self.settings(), default=str),
            "num_chains": C,
            "warmup_steps": 0,
            "anneal_steps": tether_total,  # the tether phase, logged as the anneal with one plateau per level
            "plateau_steps": cycles,
            "plateau_step": level_starts,
            "plateau_t": level_t,
            "tether_rho": rho,
            "tether_tie_width": width,
            "tether_guide": guide,
            "tether_move": move,
            "tether_mean_shift": shift,
            "hold_steps": self.hold_steps,
            "chunk_steps": n_chunk,
            "t_start": t_start,
            "mass_sigma_fraction": self.mass_sigma_fraction,
            "predictor_noise": self.tether_lower_noise,
            "predictor": False,
            "predictor_chunks": np.zeros(n_chunks, bool),
            "prior_t_min": self.prior_t_min,
            "tweedie": False,
            **({"prior_offset_sigma": prior_offset_table[0], "prior_offset_value": prior_offset_table[1]} if prior_offset_table is not None else {}),
            "mean_correction": False,
            "likelihood_t": "None",
            "likelihood_on_step": 0,
            "draws_from_step": draws_from,
            "score_fields": np.array(SCORE_FIELDS),
            "scene_idx": scene_idx,
            "scene_shape": np.array(pix.I.shape),
            **{f"block_idx_{b.name}": b.idx for b in blocks},
            "inv_mass0": inv_mass0.astype(np.float32),
            "inv_mass0_setup": inv_mass0.astype(np.float32),
            "jj_diag_setup": jj_now.astype(np.float32),
            "jj_diag": jj_now.astype(np.float32),
            "mass_refresh_step": [],
            "gauss_newton_curvature": gn_curv.astype(np.float32),
            "t": ts,
            **{k: nan(total, C) for k in TETHER_TRACE},
            "divergent": np.zeros((total, C), dtype=bool),
            "divergent_nuis": np.zeros((total, C), dtype=bool),
            "predictor_rms": nan(total, C),
            "steps_done": 0,
            "chunk_step": np.array([e for _, e in chunk_bounds]),
            "chunk_t": ts[[e - 1 for _, e in chunk_bounds]],
            "step_size": nan(n_chunks, C),
            "step_size_z": nan(n_chunks, C),
            "step_size_nuis": nan(n_chunks, C),
            "scores": nan(n_chunks, C, len(SCORE_FIELDS)),
            "chunk_logdensity": nan(n_chunks, C),
            "chunk_loglik": nan(n_chunks, C),  # the plain (unsoftened) log likelihood of x at the end of the chunk
            **({
                "lin_idx": lin["idx"], "lin_image": lin["image"], "lin_source": lin["source"], "lin_is_log": lin["is_log"],
                "gibbs_accept": nan(n_chunks, C),
                "cond_mean": np.full((n_chunks, C, len(lin["idx"])), np.nan, dtype=np.float32),
                "cond_cov": np.full((n_chunks, C, len(lin["idx"]), len(lin["idx"])), np.nan, dtype=np.float32),
            } if lin is not None else {}),
            "saved_step": [],
            "saved_t": [],
            "block_names": np.array([b.name for b in blocks]),
            "block_t_earliest": np.array([b.t_earliest for b in blocks]),
            "block_t_latest": np.array([b.t_latest for b in blocks]),
            "block_release_step": np.full(len(blocks), -1),
            "block_release_t": np.full(len(blocks), np.nan),
            "restart_step": [], "restart_chain": [], "restart_source": [], "restart_reason": [],
            **({
                "tether_pace": True,
                "chunk_level": np.full((n_chunks, C), -1, dtype=np.int16),  # the level of every chain in every tether chunk (-1: the hold)
                "pace_step": [], "pace_chain": [], "pace_from": [], "pace_to": [], "pace_reason": [],  # every change of level; to = n_levels: finished
                "saved_level": [],
            } if pace else {}),
        }  # fmt: skip
        self.trace = trace
        for bi, b in enumerate(blocks):
            if b.t_earliest >= t_start:
                b.released_chunk = -1
                trace["block_release_step"][bi], trace["block_release_t"][bi] = 0, t_start

        # State: x at the clean initial scene, z = that scene noised to the first level, per chain; or a draw of the prior per chain
        positions = jnp.tile(x0, (C, 1))
        rng, key_start = jax.random.split(rng)
        if prior_start:
            n_start = int(self.tether_start_steps)
            n_top = int(np.clip(round(n_start * (1.0 - float(level_t[0]))), 1, n_start - 1))  # steps from t = 1 to the first level
            centre = float(getattr(sde, "data_mean", 0.0)) - float(np.log(getattr(model.meta, "prior_scene_factor", 1.0)))  # prior units -> scene units
            key_n, key_a, key_b = jax.random.split(key_start, 3)
            with Timer("prior draws for the start (includes compile)", timings):
                # z is never rendered, so it is not folded into the box of the scene on the way down from sigma_max
                z = centre + float(sigma_fn(1.0)) * jax.random.normal(key_n, (C, n_scene), DTYPE)
                z = make_lower_fn(log_prior, sigma_fn, scene_idx, n_top, float(self.tether_lower_noise))(jax.random.split(key_a, C), positions, z, 1.0, float(level_t[0]))
                x_start = make_lower_fn(log_prior, sigma_fn, scene_idx, n_start - n_top, float(self.tether_lower_noise), self.max_abs_log_scene)(
                    jax.random.split(key_b, C), positions, z, float(level_t[0]), 0.0)  # fmt: skip
                positions = positions.at[:, scene_dev_idx].set(x_start)
                jax.block_until_ready(positions)
            xs = np.asarray(x_start)
            log(f"x starts at a draw of the prior per chain: reverse diffusion from sigma {float(sigma_fn(1.0)):.3g} (white noise about {centre:.3g}) "
                f"to rho {rho[0]:.3g} in {n_top} Heun steps (that state is z) and on to sigma_min in {n_start - n_top} (x); "
                f"log I of the draws: median {np.median(xs):.3g}, range [{xs.min():.3g}, {xs.max():.3g}], rms difference between chains "
                f"{np.sqrt(np.mean(xs.var(axis=0))):.3g} (the initial scene: median {float(np.median(np.asarray(x0)[scene_idx])):.3g})")  # fmt: skip
        else:
            z = positions[:, scene_dev_idx] + float(rho[0]) * jax.random.normal(key_start, (C, n_scene), DTYPE)
            log(f"x starts at the initial scene, z at that scene + N(0, {rho[0]:.3g}^2) in log I per chain")
        ll0 = np.asarray(plain_loglik(positions))
        log(f"log likelihood of the initial state: {np.array2string(ll0, precision=1) if prior_start else format(ll0[0], '.6g')}")
        if not np.all(np.isfinite(ll0)):
            raise RuntimeError(f"{self.name}: non-finite log likelihood at the starting point")
        step_x = np.full(C, float(self.initial_step_size))
        step_z = np.full(C, float(self.initial_step_size))
        step_n = np.full(C, float(self.initial_step_size))
        step_hold = np.full(C, float(self.hold_initial_step_size))
        rewarm_until = self.tether_rewarm_chunks
        rewarm_nuis_until = self.tether_rewarm_chunks
        inv_mass0_dev, jj_dev = as_dev(inv_mass0), as_dev(jj_now)
        inv_mass_x = as_dev(tether_scene_inverse_mass(curv_now, float(rho[0]), soften, width=float(width[0])))
        settle, scene_hat, z_saved = [], [], []
        files.chains.unlink(missing_ok=True)
        tpath, zpath = files.trace, files.path("tether_z.npz")

        def save(step, t, in_tether, t_chains=None):
            """t_chains: the diffusion time of every chain when they are not all at t (self-paced levels)."""
            save_chain_states(model, positions, group1, files.chains)
            trace["saved_step"].append(step)
            trace["saved_t"].append(t)
            if pace:
                trace["saved_level"].append(pacer.level.copy() if in_tether else np.full(C, n_levels))
            write_trace(tpath, trace)
            y = positions.at[:, scene_dev_idx].set(z) if in_tether else positions
            t_each = np.full(C, float(t)) if t_chains is None else np.asarray(t_chains, dtype=float)
            scene_hat.append(np.asarray(tweedie_fn(y, as_dev(t_each)), dtype=np.float32))
            np.savez(files.tweedie, scene_hat=np.stack(scene_hat), saved_step=np.array(trace["saved_step"]), saved_t=np.array(trace["saved_t"]))
            if in_tether:
                z_saved.append(np.asarray(z, dtype=np.float32).reshape((C,) + tuple(pix.I.shape)))
                np.savez(zpath, z=np.stack(z_saved), saved_step=np.array(trace["saved_step"][: len(z_saved)]),
                         saved_rho=np.array([float(sigma_fn(tt)) for tt in trace["saved_t"][: len(z_saved)]]),
                         **({"saved_level": np.array(trace["saved_level"][: len(z_saved)]), "rho": rho} if pace else {}))  # fmt: skip

        def refresh_jacobian(s0, what):
            """The scene curvature and diag(JJ^T) at the per-pixel median over chains of the squared scene."""
            nonlocal curv_now, jj_now, jj_dev
            I_sq = np.median(np.exp(2.0 * np.asarray(positions[:, scene_dev_idx], dtype=np.float64)), axis=0).reshape(pix.I.shape)
            curv_new, jj_new = jacobian_terms(I_sq)
            if not (np.all(np.isfinite(curv_new)) and np.all(np.isfinite(jj_new))):
                log(f"WARNING: non-finite Jacobian terms at step {s0}; the previous ones are kept")
                return
            log(
                f"Jacobian refreshed at step {s0} ({what}): scene curvature max {np.max(curv_now):.3g} -> {np.max(curv_new):.3g}, "
                f"diag(JJ^T) median {np.median(jj_now):.3g} -> {np.median(jj_new):.3g}, max {np.max(jj_now):.3g} -> {np.max(jj_new):.3g}"
            )
            curv_now, jj_now, jj_dev = curv_new, jj_new, as_dev(jj_new)
            trace["jj_diag"] = jj_new.astype(np.float32)
            trace["mass_refresh_step"].append(s0)

        pacer = None
        if pace:
            pacer = LevelPacer(n_levels, C, cycles // n_tchunk, int(self.tether_pace_blocks), float(self.tether_pace_sigma),
                               int(self.tether_pace_rises), float(self.stuck_acceptance))  # fmt: skip
            level_mass = {0: np.asarray(inv_mass_x)}  # likelihood-step inverse mass of every level a chain has reached
            level_steps = {}  # level -> (likelihood, prior, non-scene) step sizes: the median over the chains last there
            warm_nuis_until = np.zeros(C, dtype=int)  # per chain: warmup-rate adaptation of the non-scene step until this chunk

            def own_mass(chains, levels):
                """The likelihood-step inverse mass of each of `chains` at its own scene, for the level it is at."""
                xs = np.asarray(positions[:, scene_dev_idx], dtype=np.float64)[chains]
                return np.stack([tether_scene_inverse_mass(jac.curvature(np.exp(2.0 * x).reshape(pix.I.shape), scale0).ravel(), float(rho[k]), soften, width=float(width[k]))
                                 for x, k in zip(xs, levels)])  # fmt: skip

            def own_jj(chains):
                """diag(J J^T) of each of `chains` at its own scene."""
                xs = np.asarray(positions[:, scene_dev_idx], dtype=np.float64)[chains]
                return np.stack([jac.jj_diag(np.exp(2.0 * x).reshape(pix.I.shape), scale0) for x in xs])

            if soft_pace:
                chain_jj = own_jj(np.arange(C)) if prior_start else np.tile(np.asarray(jj_now, dtype=np.float64), (C, 1))
                chain_extra = lambda: as_dev((soften * rho[lev] ** 2)[:, None] * chain_jj)  # noqa: E731
                log(f"softened likelihood with self-paced levels: every chain's extra variance is {soften:g} rho^2 diag(JJ^T) at its own level and scene")
            if prior_start:  # the chains are in different scenes: a mass matrix each (see "The start" in the module docstring)
                chain_mass = own_mass(np.arange(C), np.zeros(C, dtype=int))
                log(f"every chain has its own likelihood-step mass, from the curvature at its own scene (refreshed every {int(self.tether_start_mass_every)} "
                    f"cycles at the first level and on arriving at a level): inverse mass median per chain {np.array2string(np.median(chain_mass, axis=1), precision=3)}, "
                    f"min {np.array2string(chain_mass.min(axis=1), precision=3)} (at the initial scene: median {float(np.median(level_mass[0])):.3g}, min {float(np.min(level_mass[0])):.3g})")  # fmt: skip
            for b in blocks:  # every chain is at its own level: a block is free for the chains at or below its release time
                if b.released_chunk is None and np.isfinite(b.t_earliest):
                    t_release[b.idx[~flat[b.idx]]] = b.t_earliest
            log(
                f"SELF-PACED levels (tether_pace): a block is {n_tchunk} cycles; down when the log likelihood has not risen over "
                f"{pacer.window} blocks and lies no more than {pacer.n_sigma:g} sigma below the level's band (needs {pacer.quorum} "
                f"chains)" + (f", up when it lies lower or the acceptance stays below {pacer.stuck_acceptance:g} ({pacer.max_rises} rises per "
                f"chain at most)" if pacer.max_rises > 0 else "; a chain that lies lower is let through, named, and judged at the end of the run")
                + f"; at most {cycles_txt} cycles per visit and {tether_total} in all. The trim is not used."
            )
        save(0, ts[0], True)
        log(f"schedule: {n_levels} x {cycles_txt} tether cycles + {self.hold_steps} hold = {total} steps in {n_chunks} chunks"
            + (" (the longest the tether phase may last)" if pace else ""))  # fmt: skip
        fmt = lambda a: np.array2string(np.asarray(a), precision=3)  # noqa: E731
        adapt = lambda step, acc, warming: adapt_step_size(  # noqa: E731
            step, acc, self.target_acceptance, self.acceptance_tol,
            self.step_down_warmup if warming else self.step_down, self.step_up_warmup if warming else self.step_up,
        )  # fmt: skip

        # Chunk loop
        # ----------------------------------------------------------------
        ci = -1
        while ci + 1 < len(chunk_bounds):  # the list is cut short when self-paced chains finish the ladder early
            ci += 1
            s0, s1 = chunk_bounds[ci]
            in_tether = s0 < tether_total
            if in_tether and pace:  # "t" of the trace follows the median chain
                lev = pacer.level.copy()
                ts[s0:s1] = trace["chunk_t"][ci] = float(np.median(level_t[lev]))
            t_chunk = float(ts[s0])
            t_low = float(level_t[lev].min()) if in_tether and pace else t_chunk  # the lowest level any chain is at
            nuis_on = bool(np.any((t_low <= t_release) & (scene_mask == 0))) and not (joint and in_tether)
            if in_tether and not pace and s0 in level_starts:
                k = int(np.searchsorted(level_starts, s0))
                if k > 0:
                    rng, key = jax.random.split(rng)
                    with Timer("lower z", timings, quiet=True):
                        z = lower_fn(jax.random.split(key, C), positions, z, float(level_t[k - 1]), t_chunk)
                        jax.block_until_ready(z)
                    with Timer("mass / Jacobian refresh", timings, quiet=True):
                        refresh_jacobian(s0, f"level {k}, rho {rho[k]:.3g}")
                inv_mass_x = as_dev(tether_scene_inverse_mass(curv_now, float(rho[k]), soften, width=float(width[k])))
                log(
                    f"level {k + 1}/{n_levels} at step {s0}: rho {rho[k]:.3g} (t={t_chunk:.3f}); likelihood-step inverse mass "
                    f"median {float(np.median(np.asarray(inv_mass_x))):.3g}, min {float(np.min(np.asarray(inv_mass_x))):.3g} (tie alone {width[k] ** 2:.3g})"
                )
                for bi, b in enumerate(blocks):
                    if b.released_chunk is None and t_chunk <= b.t_earliest:
                        b.released_chunk = ci
                        trace["block_release_step"][bi], trace["block_release_t"][bi] = s0, t_chunk
                        t_release[b.idx[~flat[b.idx]]] = t_chunk
                        step_n = step_n * self.release_step_factor
                        rewarm_nuis_until = ci + self.rewarm_chunks
                        nuis_on = not joint
                        log(f"released {b.name} at step {s0} (t={t_chunk:.3f}, rho {rho[k]:.3g})")
            if s0 == tether_total and str(self.tether_hold_start) == "z":
                ll_x = np.asarray(plain_loglik(positions))
                if level_t[-1] > 0:
                    rng, key = jax.random.split(rng)
                    with Timer("lower z", timings, quiet=True):
                        z = lower_fn(jax.random.split(key, C), positions, z, float(level_t[-1]), 0.0)
                positions = positions.at[:, scene_dev_idx].set(z)
                jax.block_until_ready(positions)
                log(f"the hold starts from z taken from rho {rho[-1]:.3g} to sigma_min by the prior's reverse diffusion: "
                    f"plain log L of x {fmt(ll_x)} -> of z {fmt(np.asarray(plain_loglik(positions)))}")  # fmt: skip
            if s0 == tether_total:
                # the hold: every block still frozen by its release time is released, the scene mass is the
                # annealed sampler's t = 0 one at the chains' scenes, and the scene step size starts afresh
                with Timer("mass / Jacobian refresh", timings, quiet=True):
                    refresh_jacobian(s0, "hold start")
                inv_mass0 = inv_mass0.copy()
                inv_mass0[scene_idx] = 1.0 / (np.maximum(curv_now, 0.0) + precision[scene_idx])
                inv_mass0_dev = as_dev(inv_mass0)
                trace["inv_mass0"] = inv_mass0.astype(np.float32)
                for bi, b in enumerate(blocks):
                    if b.released_chunk is None and np.isfinite(b.t_earliest):
                        b.released_chunk = ci
                        trace["block_release_step"][bi], trace["block_release_t"][bi] = s0, 0.0
                        t_release[b.idx[~flat[b.idx]]] = 0.0
                        rewarm_nuis_until = ci + self.rewarm_chunks
                        log(f"released {b.name} at the hold start")
                nuis_on = bool(np.any((0.0 <= t_release) & (scene_mask == 0)))
                step_n = step_n * self.hold_step_factor
                rewarm_until = ci + self.tether_rewarm_chunks
                if joint:  # the non-scene step size was never adapted
                    rewarm_nuis_until = ci + self.tether_rewarm_chunks
                log(f"hold starts at step {s0}: scene inv_mass0 median {np.median(inv_mass0[scene_idx]):.3g}, min {np.min(inv_mass0[scene_idx]):.3g}; "
                    f"scene step size {fmt(step_hold)}, non-scene {fmt(step_n)}")  # fmt: skip

            rng, key = jax.random.split(rng)
            keys = jax.random.split(key, C)
            level_now = int(np.searchsorted(level_starts, s0, side="right")) - 1 if in_tether else n_levels - 1
            with Timer("sampling", timings, quiet=True) as tm:
                if in_tether and pace:
                    positions, z, ctrace = tether_run(
                        keys, positions, z, as_dev(step_x), as_dev(step_z), as_dev(step_n), as_dev(chain_mass if prior_start else np.stack([level_mass[k] for k in lev])),
                        as_dev(inv_mass_z[lev]), inv_mass0_dev, as_dev(level_t[lev]), chain_extra() if soft_pace else jj_dev, as_dev(t_release), as_dev(shift[lev]),
                    )  # fmt: skip
                elif in_tether:
                    positions, z, ctrace = tether_run(
                        keys, positions, z, as_dev(step_x), as_dev(step_z), as_dev(step_n), inv_mass_x,
                        as_dev(inv_mass_z[level_now]), inv_mass0_dev, as_dev(t_chunk), jj_dev, as_dev(t_release), as_dev(shift[level_now]),
                    )  # fmt: skip
                else:
                    zeros = as_dev(np.zeros(n_chunk))
                    positions, ctrace = hold_run(
                        keys, positions, as_dev(step_hold), as_dev(step_n), inv_mass0_dev, zeros, zeros, jj_dev, as_dev(t_release), as_dev(scene_mask)
                    )
                jax.block_until_ready(positions)
            for name, v in ctrace.items():
                if name in trace:
                    trace[name][s0:s1] = np.asarray(v).T
            trace["steps_done"] = s1

            gibbs_acc = None
            if gibbs_fn is not None:
                t_high = float(level_t[lev].max()) if in_tether and pace else t_chunk  # refreshed once free for every chain
                active = (t_high <= t_release[lin["idx"]]).astype(np.float64)
                if active.any():
                    rng, key = jax.random.split(rng)
                    with Timer("linear gibbs", timings, quiet=True):
                        if soft_pace:  # lev: the levels of the chunk just run (none in the hold)
                            g_extra = chain_extra() if in_tether else jnp.zeros((C, len(jj_now)), DTYPE)
                        positions, g_acc, c_mean, c_cov = gibbs_fn(jax.random.split(key, C), positions, t_chunk, g_extra if soft_pace else jj_dev, as_dev(active))
                        jax.block_until_ready(positions)
                    gibbs_acc = np.asarray(g_acc)
                    trace["gibbs_accept"][ci], trace["cond_mean"][ci], trace["cond_cov"][ci] = gibbs_acc, np.asarray(c_mean), np.asarray(c_cov)

            # diagnostics at the end of the chunk
            ll_end = np.asarray(plain_loglik(positions))
            trace["chunk_loglik"][ci] = ll_end
            if in_tether:
                trace["chunk_logdensity"][ci] = np.asarray(ctrace["logdensity"])[:, -1]
                trace["step_size"][ci], trace["step_size_z"][ci] = step_x, step_z
            else:
                with Timer("scores", timings, quiet=True):
                    scores, logp_end = score_fn(positions, 0.0, jj_dev, as_dev(inv_mass0 + self.mass_sigma_fraction * float(sigma_fn(0.0)) ** 2 * scene_mask))
                trace["scores"][ci], trace["chunk_logdensity"][ci] = np.asarray(scores), np.asarray(logp_end)
                trace["step_size"][ci] = step_hold
            trace["step_size_nuis"][ci] = step_n if nuis_on else np.nan

            # step size adaptation for the next chunk (until the draws start)
            acc_x = np.asarray(ctrace["accept_prob"]).mean(axis=1)
            acc_z = np.asarray(ctrace["accept_prob_z"]).mean(axis=1) if in_tether else None
            acc_n = np.nanmean(np.asarray(ctrace["accept_prob_nuis"]), axis=1) if nuis_on else None
            used = np.array(step_hold, dtype=float), np.array(step_n, dtype=float)
            if s1 < draws_from:
                warming = ci < rewarm_until
                if in_tether:
                    step_x, step_z = adapt(step_x, acc_x, warming), adapt(step_z, acc_z, warming)
                    if move == "joint":
                        step_z = step_x  # one transition, one step size
                else:
                    step_hold = adapt(step_hold, acc_x, warming)
                if nuis_on and in_tether and pace:
                    acc_n = np.where(np.isfinite(acc_n), acc_n, self.target_acceptance)  # no free non-scene coordinate at that chain's level
                    step_n = np.where((ci < warm_nuis_until) | (ci < rewarm_nuis_until), adapt(step_n, acc_n, True), adapt(step_n, acc_n, False))
                elif nuis_on:
                    step_n = adapt(step_n, acc_n, ci < rewarm_nuis_until)
            if tether_total < s1 <= draws_from:
                settle.append((used[0], acc_x, used[1], acc_n))
            if s1 == draws_from and s1 > tether_total:
                recent = settle[-self.hold_settle_chunks :] if self.hold_settle_chunks else []
                if recent:
                    step_hold = settled_step_size([r[0] for r in recent], [r[1] for r in recent], step_hold, self.target_acceptance, self.acceptance_tol)
                    if nuis_on and all(r[3] is not None for r in recent):
                        step_n = settled_step_size([r[2] for r in recent], [r[3] for r in recent], step_n, self.target_acceptance, self.acceptance_tol)
                log(f"step sizes frozen at step {s1}: {fmt(step_hold)}, non-scene {fmt(step_n)}; the states saved from here on are the posterior draws")

            # trim at the end of a level: unhealthy chains become copies of healthy ones (they part ways in the next
            # level's cycles, or in the hold's adaptation after the last level)
            if in_tether and not pace and self.tether_trim_sigma is not None and (s1 in level_starts or s1 == tether_total):
                stat = np.asarray(ctrace["loglik"]).mean(axis=1) if soften == 0 else ll_end  # plain log L, averaged over the chunk when it is not softened
                bad, src, med, sig = trim_outliers(stat, float(self.tether_trim_sigma), trim_rng)
                log(f"trim at the end of level {level_now + 1} (step {s1}): log L median {med:.1f}, robust sigma {sig:.2f}, lowest chain "
                    f"{(np.min(stat) - med) / max(sig, 1e-30):+.1f} sigma; {len(bad)} chain(s) below -{float(self.tether_trim_sigma):g} sigma")  # fmt: skip
                if len(bad):
                    bad_dev, src_dev = jnp.asarray(bad), jnp.asarray(src)
                    positions = positions.at[bad_dev].set(positions[src_dev])
                    z = z.at[bad_dev].set(z[src_dev])
                    jax.block_until_ready(positions)
                    for arr in (step_x, step_z, step_n, step_hold):
                        arr[bad] = arr[src]
                    for b, s_ in zip(bad, src):
                        trace["restart_step"].append(s1); trace["restart_chain"].append(int(b)); trace["restart_source"].append(int(s_))
                        trace["restart_reason"].append(f"trim: log L {(stat[b] - med) / sig:+.1f} sigma")
                        log(f"  chain {b} (log L {stat[b]:.1f}, {(stat[b] - med) / sig:+.1f} sigma) replaced by a copy of chain {s_} (log L {stat[s_]:.1f})")

            # self-paced levels: every chain's block goes to the pacer, and the chains it moves are moved
            pace_note = ""
            if in_tether and pace:
                trace["chunk_level"][ci] = lev
                for k in np.unique(lev):  # the step sizes a chain arriving at this level later starts from
                    level_steps[int(k)] = tuple(float(np.median(a[lev == k])) for a in (step_x, step_z, step_n))
                block_ll = np.asarray(ctrace["loglik"]).mean(axis=1) if soften == 0 else ll_end  # the plain log L either way
                events = pacer.update(block_ll, np.minimum(acc_x, acc_z))
                end_now = s1 == tether_total or (bool(pacer.done.all()) and s1 % self.save_every == 0)
                if end_now and not pacer.done.all():  # out of time: the stragglers go straight to the last level
                    late = np.flatnonzero(~pacer.done)
                    log(f"  WARNING: the tether phase is at its longest ({tether_total} cycles) with chain(s) {late.tolist()} not finished "
                        f"(levels {(pacer.level[late] + 1).tolist()} of {n_levels}); they are taken to the last level as they are")  # fmt: skip
                    events = [e for e in events if e[0] not in late] + [(int(c), int(lev[c]), n_levels - 1, "down: OUT OF TIME") for c in late if lev[c] < n_levels - 1]
                    pacer.level[late], pacer.flagged[late], pacer.done[late] = n_levels - 1, True, True
                for c, a, b, why in events:
                    trace["pace_step"].append(s1); trace["pace_chain"].append(int(c)); trace["pace_from"].append(int(a))
                    trace["pace_to"].append(int(b)); trace["pace_reason"].append(why)
                    log(f"  chain {c}: level {a + 1} (rho {rho[a]:.3g}) -> " + (f"level {b + 1} (rho {rho[b]:.3g})" if b < n_levels else "finished") + f"; {why}")
                moved = [(c, a, b) for c, a, b, _ in events if b < n_levels and b != a]
                if moved:
                    new_levels = sorted({b for _, _, b in moved} - set(level_mass))
                    for k in new_levels:  # the first chain to reach a level sets its mass matrix (and frees what is released there)
                        with Timer("mass / Jacobian refresh", timings, quiet=True):
                            refresh_jacobian(s1, f"first chain at level {k + 1}, rho {rho[k]:.3g}")
                        level_mass[k] = np.asarray(tether_scene_inverse_mass(curv_now, float(rho[k]), soften, width=float(width[k])))
                        for bi, b_ in enumerate(blocks):
                            if b_.released_chunk is None and level_t[k] <= b_.t_earliest:
                                b_.released_chunk = ci + 1
                                trace["block_release_step"][bi], trace["block_release_t"][bi] = s1, level_t[k]
                                log(f"released {b_.name} at step {s1} for the chains at level {k + 1} or below (t={level_t[k]:.3f}, rho {rho[k]:.3g})")
                    t_from, t_to, going_down, noise_up = np.full(C, level_t[0]), np.full(C, level_t[min(1, n_levels - 1)]), np.zeros(C, bool), np.zeros(C)
                    for c, a, b in moved:
                        if b > a:
                            t_from[c], t_to[c], going_down[c] = level_t[a], level_t[b], True
                        else:
                            noise_up[c] = np.sqrt(rho[b] ** 2 - rho[a] ** 2)
                        if b in level_steps and b not in new_levels:
                            step_x[c], step_z[c], step_n[c] = level_steps[b]
                        elif b > a and any(level_t[b] <= b_.t_earliest < level_t[a] for b_ in blocks):  # a block is freed for this chain
                            step_n[c] *= self.release_step_factor
                            warm_nuis_until[c] = ci + 1 + self.rewarm_chunks
                    rng, key_d, key_u = jax.random.split(rng, 3)
                    if going_down.any():  # z down by the prior's reverse diffusion (the chains that stay get a dummy pair and are not touched)
                        with Timer("lower z", timings, quiet=True):
                            z_low = lower_each(jax.random.split(key_d, C), positions, z, as_dev(t_from), as_dev(t_to))
                            z = jnp.where(jnp.asarray(going_down)[:, None], z_low, z)
                    if noise_up.any():  # z up: noise added to the level above's rho
                        z = z + as_dev(noise_up)[:, None] * jax.random.normal(key_u, z.shape, DTYPE)
                    jax.block_until_ready(z)
                if prior_start or soft_pace:  # a chain's own mass / softening: on arriving at a level, and (prior start) every so often while at the first
                    redo = np.zeros(C, dtype=bool)
                    redo[np.array([c for c, _, _ in moved], dtype=int)] = True
                    periodic = (pacer.level == 0) & ~pacer.done & (s1 % int(self.tether_start_mass_every) == 0) & prior_start
                    if (redo | periodic).any():
                        which = np.flatnonzero(redo | periodic)
                        with Timer("mass / Jacobian refresh", timings, quiet=True):
                            if soft_pace:
                                new_jj = own_jj(which)
                                ok = np.all(np.isfinite(new_jj), axis=1)
                                chain_jj[which[ok]] = new_jj[ok]
                            if prior_start:
                                chain_mass[which] = own_mass(which, pacer.level[which])
                        if periodic.any() and prior_start:
                            log(f"  own masses refreshed at step {s1} for the {int(periodic.sum())} chain(s) at the first level: inverse mass median per chain "
                                f"{fmt(np.median(chain_mass[periodic], axis=1))}")  # fmt: skip
                counts = np.bincount(pacer.level[~pacer.done], minlength=n_levels)
                pace_note = (f" | chains per level {counts.tolist()} + {int(pacer.done.sum())} finished; band median "
                             f"{fmt(pacer.band[:, 0])} sigma {fmt(pacer.band[:, 1])}; block noise {fmt(pacer.noise)}")  # fmt: skip
                if end_now:
                    cut = tether_total - s1  # the cycles of the schedule that were not needed: taken out of the trace
                    if cut > 0:
                        n_cut = cut // n_tchunk
                        for name in ("t", "divergent", "divergent_nuis", "predictor_rms") + TETHER_TRACE:
                            trace[name] = np.delete(trace[name], np.s_[s1:tether_total], axis=0)
                        for name in ("predictor_chunks", "chunk_t", "step_size", "step_size_z", "step_size_nuis", "scores", "chunk_logdensity",
                                     "chunk_loglik", "gibbs_accept", "cond_mean", "cond_cov", "chunk_level"):  # fmt: skip
                            if name in trace:
                                trace[name] = np.delete(trace[name], np.s_[ci + 1 : ci + 1 + n_cut], axis=0)
                        ts = trace["t"]
                        chunk_bounds[ci + 1 :] = [(a - cut, b - cut) for a, b in chunk_bounds[ci + 1 + n_cut :]]
                        trace["chunk_step"] = np.array([e for _, e in chunk_bounds])
                        tether_total, total, draws_from, n_chunks = s1, total - cut, draws_from - cut, len(chunk_bounds)
                        trace["anneal_steps"], trace["draws_from_step"] = tether_total, draws_from
                    median_level = np.median(trace["chunk_level"][: ci + 1], axis=1)
                    starts = np.array([int(np.argmax(median_level >= k)) * n_tchunk if np.any(median_level >= k) else tether_total for k in range(n_levels)])
                    trace["plateau_step"], trace["plateau_steps"] = starts, np.diff(np.append(starts, tether_total))  # the median chain's levels
                    self._tether_total = tether_total
                    log(f"every chain has finished the ladder at step {s1}: the tether phase took {s1} of the schedule's {s1 + cut} cycles; "
                        f"rises per chain {pacer.rises.tolist()}, let through {np.flatnonzero(pacer.flagged).tolist()}")  # fmt: skip

            if s1 % self.save_every == 0 or s1 == total:
                with Timer("save state", timings, quiet=True):
                    save(s1, ts[s1 - 1], in_tether, level_t[pacer.level] if in_tether and pace else None)

            if in_tether:
                rms = np.sqrt(-2.0 * np.asarray(ctrace["logtie"])[:, -1] / n_scene)  # rms of (x - what it is tied to) / the tie's width
                log(
                    f"step {s1}/{total} " + (f"levels {(lev + 1).tolist()}" if pace else f"rho={float(sigma_fn(t_chunk)):.3g}")
                    + f" [tether] {tm.elapsed:.1f} s | plain log L {fmt(ll_end)} | "
                    f"acc x {fmt(acc_x)} eps {fmt(step_x)} | acc z {fmt(acc_z)} eps {fmt(step_z)} | rms tie residual / width {fmt(rms)}"
                    + (f" | nuis acc {fmt(acc_n)} eps {fmt(step_n)}" if nuis_on else "")
                    + (f" | gibbs acc {fmt(gibbs_acc)}" if gibbs_acc is not None else "")
                    + pace_note
                )
            else:
                log(
                    f"step {s1}/{total} t=0 [hold] {tm.elapsed:.1f} s | acc {fmt(acc_x)} | eps {fmt(step_hold)} | "
                    f"logp {fmt(np.asarray(ctrace['logdensity'])[:, -1])} | log L {fmt(ll_end)}"
                    + (f" | nuis acc {fmt(acc_n)} eps {fmt(step_n)}" if nuis_on else "")
                    + (f" | gibbs acc {fmt(gibbs_acc)}" if gibbs_acc is not None else "")
                )
            if not np.all(np.isfinite(np.asarray(ctrace["logdensity"]))):
                log("  WARNING: non-finite log density in this chunk")
            for c in np.where(acc_x < self.stuck_acceptance)[0]:
                log(f"  WARNING: chain {c} looks stuck (acceptance {acc_x[c]:.3f})")

        if pace:  # a chain that ends the run far below the others is marked; nothing is removed
            ll_draw = trace["loglik"][draws_from:total] if total > draws_from else trace["chunk_loglik"][-1:]
            stat = np.asarray(ll_draw, dtype=np.float64).mean(axis=0)
            med, sig = float(np.median(stat)), _robust_sigma(stat)
            low = (stat - med) / max(sig, 1e-300) if sig > 0 else np.zeros(C)
            clipped = low < -float(self.tether_pace_sigma)
            trace["chain_low_sigma"], trace["chain_clipped"], trace["pace_let_through"] = low, clipped, pacer.flagged.copy()
            write_trace(tpath, trace)
            through = np.flatnonzero(pacer.flagged)
            log(f"end of the run: log L over the draw phase, median {med:.1f}, robust sigma {sig:.2f} over the chains; per chain {fmt(low)} sigma. "
                + (f"CLIPPED (more than {float(self.tether_pace_sigma):g} sigma low): chain(s) {np.flatnonzero(clipped).tolist()}" if clipped.any() else "No chain is clipped")
                + (f"; let through low in the tether: {through.tolist()}, of which healed {[int(c) for c in through if not clipped[c]]}" if len(through) else ""))  # fmt: skip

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


__all__ = ["NovamacTether", "LevelPacer", "make_tether_runner", "make_lower_fn", "hmc_transition", "tether_levels", "tether_scene_inverse_mass", "tether_tie_width", "trim_outliers"]
