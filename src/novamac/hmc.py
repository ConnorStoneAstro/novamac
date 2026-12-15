"""
The parts of the novamac sampler that do not involve the tether: model
wrappers, the prior's reverse-diffusion step, the hold kernel, the score
diagnostics, the step-size adaptation and the exact linear refresh.

The sampler
-----------
The host-galaxy prior is a score/energy model trained at noise levels
sigma(t), t in [0, 1] (a VE schedule); p_t is the prior at noise level
sigma(t). The sampler is an annealed tether: two copies of the scene, x for
the likelihood and z for the prior, tied by a Gaussian, are taken down a
ladder of noise levels (the tether phase), and the chains then sample the
posterior itself,

    log pi(x) = log L(x) + log p_0(x),

with plain HMC at t = 0 (the hold). Only the hold's states are draws of the
posterior. The tether kernels are in tether.py and the loop that runs both
phases is Novamac.sample (inference.py).

What is here
------------
* Model wrappers: the likelihood, the prior and the model images as jitted
  functions of the flat parameter vector, the likelihood with the scene or
  the non-scene coordinates as the only differentiated argument, and the
  index helpers that locate parameter blocks in the vector.
* `make_reverse_diffusion_step`: one Heun step of the prior's reverse SDE,
  which the tether uses to take z from one level to the next.
* `Target` / `make_target` and `make_hold_runner`: the posterior density with
  its force, and the hold kernel, a jitted, chain-vmapped chunk of steps,
  each one HMC transition of the scene followed by one of the non-scene
  coordinates.
* `make_score_fn`: the norms of the likelihood and prior scores (full
  vector, scene block, metric-weighted scene block) and their cosine on the
  scene block.
* `adapt_step_size` / `settled_step_size`: the step size is a plain argument
  of the kernels, adapted between chunks on the host without recompiling.
* `make_linear_gibbs_fn`: the exact linear refresh of the sky levels and
  point source fluxes, run once per chunk.
* `make_gauss_newton_fn` (the likelihood curvature behind the mass matrix)
  and `hutchinson_jj_diag` (the autodiff check of the analytic Jacobian
  diagonal).

The mass matrix is diagonal and fixed: a Gauss-Newton estimate of the
posterior variance made once at setup (sampler.setup_inverse_mass). Nothing
about it is learned from the chain, so it cannot drift; a bad mass only
shows up as a small step size.

Everything here works in caskade's unconstrained (ValidContext) space; the
scene block there is exactly log(I), the prior's own coordinate.
"""

import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np

from .ddsum import as_pair, dd_add, dd_diff, dd_sum, value_and_grad_dd

# Names of the per-chunk score diagnostics returned by make_score_fn
SCORE_FIELDS = (
    "lik_norm",  # ||grad log L|| over the full parameter vector
    "prior_norm",  # ||grad log p|| over the full parameter vector
    "lik_norm_scene",  # same restricted to the scene (pixel) block
    "prior_norm_scene",
    "lik_mnorm_scene",  # metric-weighted: sqrt(sum inv_mass * g^2) on the scene block
    "prior_mnorm_scene",
    "cos_scene",  # cosine between the two scene-block scores
)


# Model wrappers
#####################################################################
def make_log_parts(model, group1):
    """
    Jitted log_lik(x, extra_var), log_prior(x, t) and images(x) with x the
    group-0 parameter vector in caskade's unconstrained space. extra_var is
    added to the variance of every data pixel (a scalar or one value per
    flattened data pixel; zero for the plain likelihood). With the keyword
    pair=True the two log densities return their total as a double-float
    pair (ddsum), which is what the kernels' Metropolis tests take.

    The ValidContext is entered *inside* each function on purpose: caskade's
    valid_context is a plain Python flag read when the forward methods are
    traced, so this guarantees every trace works in unconstrained space no
    matter where the function is first called from.
    """

    def call(method, x, **kwargs):
        with ck.ValidContext(model):
            return method(params=(x, group1), **kwargs)

    log_lik = jax.jit(lambda x, extra_var, pair=False: call(model.log_likelihood, x, extra_var=extra_var, pair=pair), static_argnames="pair")
    log_prior = jax.jit(lambda x, t, pair=False: call(model.log_prior, x, t=t, pair=pair), static_argnames="pair")
    images = jax.jit(lambda x: call(model.model_image_flat, x))
    return log_lik, log_prior, images


def make_nuisance_log_prior(model, group1):
    """Jitted log_prior_nuisance(x): every prior term except the host prior
    on the scene (Gaussian, no network), or None if the model has no such
    method. It is the prior of the HMC transition of the non-scene
    coordinates, which holds the scene fixed and so needs no evaluation of
    the host prior."""
    if not hasattr(model, "log_prior_nuisance"):
        return None

    def call(x):
        with ck.ValidContext(model):
            return model.log_prior_nuisance(params=(x, group1))

    return jax.jit(call)


def make_nuisance_log_lik(model, group1, scene_param):
    """log_lik_nuisance(x_nuis, scene, extra_var): the log likelihood with the
    scene given separately, for a gradient with respect to the non-scene
    coordinates only. `x_nuis` is the group-0 vector without the scene
    (its entries in order), `scene` the scene's entries (x[scene_idx]).

    The scene parameter is moved to caskade group 2 while the function is
    traced and put back afterwards, so the model is filled from
    (x_nuis, group1, scene) and the scene is an ordinary non-differentiated
    argument at the JAX level: JAX then never emits the renderer's adjoint
    with respect to the scene pixels, which a full-vector gradient masked
    afterwards would compute and throw away at every leapfrog step of the
    non-scene transition. Not jitted: it is traced inside the kernel that
    uses it. Only valid while the scene is in group 0 and is the model's
    only group-2 candidate (checked). pair=True returns the total as a
    double-float pair (ddsum)."""
    if scene_param.group != 0:
        raise ValueError(f"the scene parameter {scene_param.name} is in group {scene_param.group}, expected 0")

    def log_lik_nuisance(x_nuis, scene, extra_var, pair=False):
        scene_param.group = 2
        try:
            if model.dynamic_param_groups != (0, 1, 2):
                raise ValueError(f"unexpected parameter groups {model.dynamic_param_groups} with the scene in group 2")
            with ck.ValidContext(model):
                return model.log_likelihood(params=(x_nuis, group1, scene), extra_var=extra_var, pair=pair)
        finally:
            scene_param.group = 0

    return log_lik_nuisance


def make_scene_log_lik(model, group1, scene_param):
    """
    Jitted log_lik_scene(x_scene, x_nuis, extra_var): the likelihood with the
    scene coordinates as the differentiated argument and every other group-0
    parameter (x_nuis, their entries in group-0 order with the scene removed,
    i.e. x[nuisance_idx]) as a non-differentiated one. The HMC transition of
    the scene only ever uses the scene part of the gradient (the non-scene
    coordinates move in a transition of their own), so differentiating with
    respect to the scene alone spares the renderer the PSF and alignment
    adjoints. Same mechanism as make_nuisance_log_lik: at trace time the
    other parameters are moved to caskade group 2 and the model called with
    params=(x_scene, group1, x_nuis). pair=True returns the total as a
    double-float pair (ddsum).
    """
    if scene_param.group != 0:
        raise ValueError("the scene parameter must be in group 0")
    others = [p for p in model.dynamic_params if p.group == 0 and p is not scene_param]

    def log_lik_scene(x_scene, x_nuis, extra_var, pair=False):
        for p in others:
            p.group = 2
        try:
            if model.dynamic_param_groups != (0, 1, 2):
                raise ValueError(f"unexpected parameter groups {model.dynamic_param_groups}")
            with ck.ValidContext(model):
                return model.log_likelihood(params=(x_scene, group1, x_nuis), extra_var=extra_var, pair=pair)
        finally:
            for p in others:
                p.group = 0

    return jax.jit(log_lik_scene, static_argnames="pair")


def flat_index(model, group=0):
    """
    One entry per element of the flat parameter vector, in order:
    (Param, index-within-param). Used to locate parameter blocks.
    """
    return model._array_inspection(group)


def block_indices(model, params, element=None, group=0):
    """Flat-vector indices belonging to any of the given Param objects,
    optionally only the entries with a given index-within-param (e.g.
    element=(0,) for the x component of every image's crtan)."""
    ids = {id(p) for p in params}
    return np.array(
        [i for i, (p, ix) in enumerate(flat_index(model, group))
         if id(p) in ids and (element is None or tuple(ix) == tuple(element))],
        dtype=int,
    )  # fmt: skip


def sampler_sde(model):
    """The VE schedule the sampler runs on: model.meta.prior_sde (build_prior;
    the prior's own schedule unless prior_t_min raised its sigma_min), falling
    back to the prior's for a model built without it."""
    return getattr(model.meta, "prior_sde", model.meta.host_prior.sde)


def make_sigma_fn(sde):
    """sigma(t) of the prior's VE schedule as a pure jnp function."""
    sigma_min, sigma_max = float(sde.sigma_min), float(sde.sigma_max)
    return lambda t: sigma_min * (sigma_max / sigma_min) ** t


# The posterior density
#####################################################################
class Target:
    """
    The posterior density at diffusion time t and its force, built by
    make_target:

        log pi_t(x) = log L(x) + log p_t(x),

    the plain likelihood (no extra variance) times the prior at noise level
    sigma(t). The hold samples it at t = 0, where the prior is the one at
    sigma_min.

    The two terms are kept apart because the kernel and the diagnostics need
    them apart: the trace logs log L and log p separately, the score
    diagnostics compare the two gradients, and the prior's value and score at
    a state can be handed back in (value_and_grad_cached) so a state whose
    scene has not changed costs one likelihood render and no prior
    evaluation.

    The values are double-float pairs (ddsum: (hi, lo) with hi the float32
    value and lo what it could not hold), so that the kernels can take the
    difference of two of them without rounding. log_lik and log_prior may
    return a pair or a plain number (lo is then zero).

    With `lik_scene` (make_scene_log_lik) and the complementary index arrays
    `scene_idx` / `nuisance_idx`, the likelihood's gradient is taken with
    respect to the scene coordinates only and is zero elsewhere. That is the
    force of the HMC transition of the scene: the non-scene coordinates move
    in a transition of their own, so their part of the gradient would be
    computed for nothing.
    """

    def __init__(self, log_lik, log_prior, lik_scene=None, scene_idx=None, nuisance_idx=None):
        self.log_lik, self.log_prior = log_lik, log_prior
        self.lik_scene = lik_scene
        self.scene_idx = None if scene_idx is None else jnp.asarray(scene_idx)
        self.nuisance_idx = None if nuisance_idx is None else jnp.asarray(nuisance_idx)
        self.prior_vg = value_and_grad_dd(log_prior)  # (x, t) -> (log p_t as a pair, score)
        self.lik_vg = value_and_grad_dd(lambda x: log_lik(x, jnp.zeros(())))

    def lik_force(self, x):
        """(log L as a pair, its gradient at x): with respect to every
        coordinate, or to the scene coordinates only (zero elsewhere) when
        lik_scene is set."""
        if self.lik_scene is None:
            return self.lik_vg(x)
        sidx, nidx = self.scene_idx, self.nuisance_idx
        ll, g_s = value_and_grad_dd(lambda s: self.lik_scene(s, x[nidx], jnp.zeros(())))(x[sidx])
        return ll, jnp.zeros_like(x).at[sidx].set(g_s)

    def parts(self, x, t):
        """(log L, log p_t, grad log L, score), the score being grad log p_t
        and the two values plain float32 numbers."""
        lp, score = self.prior_vg(x, t)
        ll, g_ll = self.lik_force(x)
        return ll[0], lp[0], g_ll, score

    def value_and_grad(self, x, t):
        """((log pi_t, (log L, log p_t, score)), force), the shape
        jax.value_and_grad(has_aux=True) gives, the three values as pairs.
        The prior's value and score ride along so the caller can reuse them
        (value_and_grad_cached)."""
        lp, score = self.prior_vg(x, t)
        return self.value_and_grad_cached(x, lp, score)

    def value_and_grad_cached(self, x, lp, score):
        """value_and_grad with the prior's (value as a pair, score) at x
        supplied, for a state at which they are already known: only the
        likelihood is evaluated."""
        ll, g_ll = self.lik_force(x)
        return (dd_add(ll, lp), (ll, lp, score)), g_ll + score


def make_target(log_lik, log_prior, lik_scene=None, scene_idx=None, nuisance_idx=None):
    """The posterior density of log_lik(x, extra_var) and log_prior(x, t) (see Target)."""
    return Target(log_lik, log_prior, lik_scene, scene_idx, nuisance_idx)


# Jacobian diagonal
#####################################################################
def hutchinson_jj_diag(images, x0, scene_idx, rng_key, num_probes=256, batch=32):
    """
    diag(J J^T) with J = d images / d x[scene_idx], evaluated at x0, from
    Rademacher probe JVPs: E[(J z)^2] = diag(J J^T) for z with iid +-1 entries.
    Relative error per pixel ~ sqrt(2 / num_probes). The sampler computes this
    diagonal analytically (jacobian.SceneJacobian.jj_diag); this estimate is
    the independent autodiff check of it.
    """
    assert num_probes % batch == 0, "num_probes must be a multiple of batch"
    scene_idx = jnp.asarray(scene_idx)
    xs0 = x0[scene_idx]

    def f(xs):
        return images(x0.at[scene_idx].set(xs))

    def probe(key):
        z = jax.random.rademacher(key, xs0.shape, dtype=xs0.dtype)
        return jax.jvp(f, (xs0,), (z,))[1] ** 2

    vprobe = jax.jit(lambda keys: jnp.sum(jax.vmap(probe)(keys), axis=0))
    keys = jax.random.split(rng_key, num_probes)
    acc = 0.0
    for i in range(0, num_probes, batch):
        acc = acc + vprobe(keys[i : i + batch])
    return acc / num_probes


# Gauss-Newton curvature of the likelihood (for the setup mass matrix)
#####################################################################
def make_gauss_newton_fn(images, groups):
    """
    gauss_newton(x, weight) -> diag(J^T W J) for the coordinates in `groups`
    (in the order of np.concatenate(groups)), with J = d images / d x at x
    and W = diag(weight) over the flattened data (1 / variance, 0 on masked
    pixels). That is the likelihood's curvature in the Gauss-Newton
    approximation, which ignores the residual x second-derivative term and
    so is positive wherever a coordinate touches any data.

    Each group must contain coordinates that share no data pixels: it is
    probed with one JVP (J z for the group's indicator z) and one VJP
    (J^T W J z), whose entries on the group are the diagonal plus cross terms
    that vanish without shared pixels. The VJP linearisation is built once
    and reused for every group.
    """
    groups = [jnp.asarray(g) for g in groups]

    @jax.jit
    def gauss_newton(x, weight):
        _, pullback = jax.vjp(images, x)
        out = []
        for g in groups:
            probe = jnp.zeros_like(x).at[g].set(1.0)
            jz = jax.jvp(images, (x,), (probe,))[1]
            (jtwjz,) = pullback(weight * jz)
            out.append(jtwjz[g])
        return jnp.concatenate(out)

    return gauss_newton


# Reflecting box on the scene coordinates
#####################################################################
def fold_into_box(x, bound, scene_mask):
    """
    Fold the scene coordinates of x (scene_mask > 0) back into [-bound, bound]
    by reflection at the walls, however many walls a jump crossed (a triangle
    wave of period 4 * bound), so the map is its own inverse and the leapfrog
    stays reversible. Also returns, per coordinate, whether an odd number of
    walls was crossed, which is when the momentum must flip. No-op for an
    infinite bound.
    """
    finite = jnp.isfinite(bound)
    b = jnp.where(finite, bound, 1.0)
    u = jnp.mod(x + b, 4.0 * b)
    folded = jnp.where(u <= 2.0 * b, u - b, 3.0 * b - u)
    crossings = jnp.floor((x + b) / (2.0 * b))
    in_box = (scene_mask > 0) & finite
    flip = in_box & (jnp.mod(crossings, 2.0) != 0)
    return jnp.where(in_box, folded, x), flip


# Reverse diffusion of the prior
#####################################################################
def make_reverse_diffusion_step(prior_grad, sigma_fn, bound):
    """
    step(key, x, t_prev, t, scene_mask) -> x_new: one Heun step of the prior's
    reverse VE SDE on the scene coordinates (scene_mask > 0), from noise level
    sigma(t_prev) down to sigma(t),

        dx = -d(sigma^2) * score + sqrt(|d(sigma^2)|) * z,

    with `prior_grad(x, t)` the prior's score: the reverse SDE takes a sample
    of p_{t_prev} to a sample of p_t. The tether moves z from one level to
    the next with it (tether.py). The likelihood plays no part: its score in
    log I is proportional to exp(x), so an explicit step with it, which
    nothing can reject, sends a pixel that is a few e-folds too bright
    straight into float32 overflow.

    The same noise draw is used in both Heun stages (the Euler state and the
    corrected step). Both are reflected into |x| <= bound on the scene
    (fold_into_box). The step is a no-op when sigma(t) >= sigma(t_prev), and
    a step with a non-finite result is dropped (x is returned), so one bad
    score evaluation does not poison the chain.
    """

    def step(key, x, t_prev, t, scene_mask):
        dvar = jnp.maximum(sigma_fn(t_prev) ** 2 - sigma_fn(t) ** 2, 0.0)  # decrease of the noise variance
        noise = jnp.sqrt(dvar) * jax.random.normal(key, x.shape, x.dtype) * scene_mask
        g_cur = prior_grad(x, t_prev)
        x_euler, _ = fold_into_box(x + dvar * g_cur * scene_mask + noise, bound, scene_mask)
        g_new = prior_grad(x_euler, t)
        x_new, _ = fold_into_box(x + 0.5 * dvar * (g_cur + g_new) * scene_mask + noise, bound, scene_mask)
        return jnp.where(jnp.all(jnp.isfinite(x_new)), x_new, x)

    return step


# The hold kernel
#####################################################################
def make_hold_runner(
    target,
    num_integration_steps,
    chunk_steps,
    scene_mask,
    nuisance_log_lik,
    nuisance_log_prior,
    nuisance_steps,
    scene_idx,
    nuisance_idx,
    max_abs_scene=jnp.inf,
    wall_idx=None,
    wall_center=None,
    wall_half=None,
):
    """
    Build the jitted, chain-vmapped function that advances every chain by
    `chunk_steps` steps of the hold, HMC at t = 0 on `target` (a Target with
    lik_scene: the posterior log L(x) + log p_0(x)):

        run(keys, x, step_size, step_size_nuis, inv_mass, active) -> (x, trace)

    keys, x (chains, dim), step_size and step_size_nuis (chains,) carry the
    chain axis. inv_mass (dim,), the diagonal inverse mass, and active (dim,;
    1 = the coordinate moves, 0 = frozen) are shared by the chains. A frozen
    coordinate gets no momentum, no velocity and no kicks, which is HMC
    restricted to the active subspace. scene_mask (dim,) is 1 on the scene
    coordinates; scene_idx / nuisance_idx are the complementary index arrays
    of the scene and of everything else.

    Each step is two HMC transitions, each a valid kernel for the posterior
    with the other block held fixed:

      scene: the active scene coordinates, `num_integration_steps` leapfrog
        steps of size step_size on the target. The initial evaluation reuses
        the prior's value and score from the end of the step before (the
        scene has not moved since, and the non-scene move's change of the
        prior value is accounted for exactly), so it costs one likelihood
        render; one prior evaluation at the chunk's first state seeds this.
        That bookkeeping requires nuisance_log_prior to be exactly the
        non-scene part of the target's log prior (novamac's model: both are
        its log_prior_nuisance).
      non-scene: the active non-scene coordinates with the scene held,
        `nuisance_steps` leapfrog steps of size step_size_nuis on
        nuisance_log_lik (make_nuisance_log_lik) + nuisance_log_prior
        (make_nuisance_log_prior). These coordinates have their own
        transition because one shared step size starves them: the scene's
        coupled curvature pins it small, and with the Gauss-Newton mass
        every coordinate then moves about step size x leapfrog steps of its
        posterior width per transition. The gradient is taken with respect
        to the non-scene entries only, so the renderer's adjoint with
        respect to the scene pixels is never built, and the host prior is
        not evaluated at all: with the scene fixed it is a constant.

    trace is a dict of per-step arrays of shape (chains, chunk_steps):
    logdensity, loglik, logprior (of the state the step returns, i.e. after
    the non-scene move), accept_prob, log_alpha (log Metropolis ratio, -inf
    if non-finite) and divergent (log_alpha < -1000) of the scene
    transition, and accept_prob_nuis, log_alpha_nuis, divergent_nuis of the
    non-scene one.

    max_abs_scene truncates the target to |x| <= max_abs_scene on the scene
    coordinates, the same box the tether phase keeps the scene in. The scene
    is stored as exp(x) in float32, which overflows at |x| ~ 88, so the box
    keeps the chain on representable values. The leapfrog reflects at the
    box: the coordinate is folded back across however many walls it crossed
    and its momentum flipped for an odd number (fold_into_box), which keeps
    the integrator volume preserving and reversible, so the wall causes no
    rejections. A hard wall without reflection would not do: with many
    pixels near the wall almost every proposal crosses it somewhere. The
    density is -inf outside as a backstop. Leave it at inf where the scene
    stays small.

    wall_idx / wall_center / wall_half put the same reflecting walls on other
    coordinates: x[wall_idx] stays within wall_center +- wall_half (arrays of
    one length; the target is truncated to that range). The leapfrog of
    whichever transition moves those coordinates reflects there as it does
    at the scene's box, so the density and its gradient agree everywhere the
    chain can be, which a clipped coordinate (caskade's two-sided `valid`,
    clip with a straight-through gradient) does not give: beyond the clip the
    density is flat while the gradient is not, and a chain that gets there
    loses its acceptance. A coordinate that starts inside never leaves, so no
    backstop in the density is needed.
    """
    scene_mask = jnp.asarray(scene_mask)
    sidx, nidx = jnp.asarray(scene_idx), jnp.asarray(nuisance_idx)
    bound = jnp.asarray(max_abs_scene)
    walls = wall_idx is not None and len(wall_idx) > 0
    if walls:
        wall_idx = jnp.asarray(wall_idx)
        wall_center, wall_half = jnp.asarray(wall_center), jnp.asarray(wall_half)

    def in_box(val, x):
        return jnp.where(jnp.all(jnp.abs(x) * scene_mask <= bound), val[0], -jnp.inf), val[1]

    def scene_value_and_grad(x):
        (val, aux), g = target.value_and_grad(x, jnp.zeros((), x.dtype))
        return (in_box(val, x), aux), g

    def scene_value_and_grad_cached(x, lp, score):
        (val, aux), g = target.value_and_grad_cached(x, lp, score)
        return (in_box(val, x), aux), g

    def nuisance_value_and_grad(y):
        # the gradient with respect to the non-scene entries only; the scene
        # is a non-differentiated argument (see make_nuisance_log_lik) and
        # the returned gradient is zero there
        def logp(y_nuis):
            ll = as_pair(nuisance_log_lik(y_nuis, y[sidx], jnp.zeros(())))
            lpn = nuisance_log_prior(y.at[nidx].set(y_nuis))
            hi, lo = dd_add(ll, as_pair(lpn))
            return hi, (lo, (ll[0], lpn))

        (hi, (lo, aux)), g_nuis = jax.value_and_grad(logp, has_aux=True)(y[nidx])
        return ((hi, lo), aux), jnp.zeros_like(y).at[nidx].set(g_nuis)

    def reflect(x):
        # scene coordinates folded back into the box (no-op when the bound is
        # inf), walled coordinates into their range; also returns which
        # coordinates need their momentum flipped
        x, flip = fold_into_box(x, bound, scene_mask)
        if walls:
            inside, flip_w = fold_into_box(x[wall_idx] - wall_center, wall_half, jnp.ones_like(wall_half))
            x, flip = x.at[wall_idx].set(inside + wall_center), flip.at[wall_idx].set(flip_w)
        return x, flip

    def transition(key, x, start, inv_mass, active, step_size, n_leap, value_and_grad):
        """One HMC transition of the coordinates in `active`: `n_leap` leapfrog
        steps of size `step_size` on `value_and_grad`, with `start` its value
        at x. Returns the new state, (log density, aux) there,
        (accept_prob, log_alpha, divergent) and the aux of the initial state.
        The log density and the kinetic energy are double-float pairs."""
        velocity_scale = inv_mass * active

        def kinetic(p):
            return dd_sum(0.5 * velocity_scale * p * p)

        (lp0, aux0), g0 = start
        key_momentum, key_accept = jax.random.split(key)
        p = jax.random.normal(key_momentum, x.shape, x.dtype) / jnp.sqrt(inv_mass) * active
        ke0 = kinetic(p)

        # Leapfrog: initial half kick, then n_leap x (drift, kick) with the
        # final kick halved so consecutive half kicks are merged.
        p = p + 0.5 * step_size * g0 * active

        def leap(i, state):
            x, p, _, _ = state
            x, reflected = reflect(x + step_size * velocity_scale * p)
            p = jnp.where(reflected, -p, p)
            (lp, aux), g = value_and_grad(x)
            p = p + step_size * g * active * jnp.where(i == n_leap - 1, 0.5, 1.0)
            return x, p, lp, aux

        x1, p1, lp1, aux1 = jax.lax.fori_loop(0, n_leap, leap, (x, p, lp0, aux0))
        ke1 = kinetic(p1)

        # The change of (log density - kinetic energy) between the two ends,
        # from the pairs: the totals are 1e4 to 1e5 and a plain float32
        # difference of them would carry the rounding of their sums (ddsum).
        # The prior's typical per-pixel energy level is subtracted inside
        # its sum as well (sampler.calibrate_prior_offset): its raw total
        # is ~1e7.
        log_alpha = dd_diff(lp1, lp0) - dd_diff(ke1, ke0)
        log_alpha = jnp.where(jnp.isfinite(log_alpha), log_alpha, -jnp.inf)
        # Recovery, not a Metropolis move: a chain whose current density is
        # non-finite (which no valid state has) takes the first finite
        # proposal instead of rejecting forever.
        log_alpha = jnp.where(jnp.isfinite(lp0[0]) | ~jnp.isfinite(lp1[0] - ke1[0]), log_alpha, jnp.inf)
        accept_prob = jnp.minimum(1.0, jnp.exp(log_alpha))
        accept = jax.random.uniform(key_accept, dtype=x.dtype) < accept_prob
        divergent = log_alpha < -1000.0

        x = jnp.where(accept, x1, x)
        lp, aux = jax.tree.map(lambda new, old: jnp.where(accept, new, old), (lp1, aux1), (lp0, aux0))
        return x, (lp, aux), (accept_prob, log_alpha, divergent), aux0

    def single_chain(key, x, step_size, step_size_nuis, inv_mass, active):
        def step(carry, key):
            # carry: the state, and the prior's value (a pair) and score at it
            x, lpr, score = carry
            # the step's key is split in three and the first is not used;
            # changing the split changes every chain's random stream
            _, key_scene, key_nuis = jax.random.split(key, 3)
            x, (_, (_, lpr, score)), stats, _ = transition(
                key_scene, x, scene_value_and_grad_cached(x, lpr, score), inv_mass, active * scene_mask, step_size,
                num_integration_steps, scene_value_and_grad,
            )  # fmt: skip
            y, (_, (ll, lpn)), stats_nuis, (_, lpn_start) = transition(
                key_nuis, x, nuisance_value_and_grad(x), inv_mass, active * (1.0 - scene_mask), step_size_nuis,
                nuisance_steps, nuisance_value_and_grad,
            )  # fmt: skip
            x = jnp.where(scene_mask > 0, x, y)  # the scene is the scene transition's
            # the logged density describes the state returned: the likelihood
            # after the non-scene move, and the prior with its non-scene part
            # swapped (the host prior term is the scene transition's, unchanged)
            lpr = dd_add(lpr, as_pair(lpn - lpn_start))
            return (x, lpr, score), (ll + lpr[0], ll, lpr[0]) + stats + stats_nuis

        keys = jax.random.split(key, chunk_steps)
        lpr0, score0 = target.prior_vg(x, jnp.zeros((), x.dtype))
        (x, _, _), (lp, ll, lpr, acc, la, div, acc_n, la_n, div_n) = jax.lax.scan(step, (x, lpr0, score0), keys)
        trace = {
            "logdensity": lp, "loglik": ll, "logprior": lpr,
            "accept_prob": acc, "log_alpha": la, "divergent": div,
            "accept_prob_nuis": acc_n, "log_alpha_nuis": la_n, "divergent_nuis": div_n,
        }  # fmt: skip
        return x, trace

    return jax.jit(jax.vmap(single_chain, in_axes=(0, 0, 0, 0, None, None)))


# Score diagnostics
#####################################################################
def make_score_fn(target, scene_idx):
    """
    Jitted, chain-vmapped: score(x, inv_mass) -> (scores, logdensity) at
    t = 0, with scores (chains, len(SCORE_FIELDS)) and logdensity (chains,)
    the target's value at x (the states handed in, e.g. after the linear
    refresh). inv_mass (dim,) is the metric of the metric-weighted norms. The
    norms of the likelihood's and the prior's gradients and their cosine on
    the scene show which term drives the chain and whether the two pull
    against each other.
    """
    scene_idx = jnp.asarray(scene_idx)

    def single(x, inv_mass):
        ll, lp, gl, gp = target.parts(x, jnp.zeros((), x.dtype))
        gls, gps, ms = gl[scene_idx], gp[scene_idx], inv_mass[scene_idx]
        norm = lambda v: jnp.sqrt(jnp.sum(v * v))
        mnorm = lambda v: jnp.sqrt(jnp.sum(ms * v * v))
        cos = jnp.sum(gls * gps) / (norm(gls) * norm(gps) + jnp.finfo(x.dtype).tiny)
        return jnp.stack([norm(gl), norm(gp), norm(gls), norm(gps), mnorm(gls), mnorm(gps), cos]), ll + lp

    return jax.jit(jax.vmap(single, in_axes=(0, None)))


# Step size adaptation (host side)
#####################################################################
def adapt_step_size(step_size, acceptance, target=0.65, tol=0.05, down=0.7, up=1.1):
    """Multiplicative step size update from the mean acceptance of the last
    window: shrink if below target - tol, grow if above target + tol."""
    step_size = np.asarray(step_size, dtype=float)
    acceptance = np.asarray(acceptance, dtype=float)
    return np.where(acceptance < target - tol, step_size * down,
                    np.where(acceptance > target + tol, step_size * up, step_size))  # fmt: skip


def settled_step_size(step_sizes, acceptances, current, target=0.65, tol=0.05):
    """Step size to keep once the adaptation stops, per chain: the median of
    the step sizes that reached the target (acceptance >= target - tol) over
    the given adaptation windows, (windows, chains) each; `current` for a
    chain where none did.

    adapt_step_size is a bang-bang controller: near a stability edge it
    alternates between a step that works and one a factor `up` larger that
    does not, so the value it happens to hold when the adaptation stops is the
    too-large one for a chain whose last window went well, and that chain
    then rejects every proposal for as long as the kernel stays fixed."""
    step_sizes, acceptances = np.asarray(step_sizes, dtype=float), np.asarray(acceptances, dtype=float)
    good = acceptances >= target - tol
    ranked = np.sort(np.where(good, step_sizes, np.inf), axis=0)  # the good ones first, per chain
    n = good.sum(axis=0)
    lo, hi = np.maximum((n - 1) // 2, 0), np.maximum(n // 2, 0)
    cols = np.arange(step_sizes.shape[1])
    median = 0.5 * (ranked[lo, cols] + ranked[hi, cols])
    return np.where(n > 0, median, np.asarray(current, dtype=float))


# Exact refresh of the linear parameters (sky levels, point source fluxes)
#####################################################################
def make_linear_gibbs_fn(images, data, weight, lin, extra_jitter=1e-6, noise=None, quad_nodes=7):
    """
    Build the jitted, chain-vmapped linear refresh: a Gibbs-type move of the
    coordinates that enter the model image linearly in their physical value,
    the per-image sky level (identity transform) and the point source fluxes
    (log transform in the unconstrained vector).

        gibbs(keys, x, extra_var, active) -> (x_new, accepted_fraction, c_mean, c_cov)

    keys and x (chains, dim) carry the chain axis, and so does extra_var
    (chains, n_data): the variance added to every data pixel's own for that
    chain, i.e. the likelihood the chain currently samples (the softened one
    of its level in the tether phase, zeros in the hold). `active` (K,) is 1
    for the linear coordinates that are currently free; the others stay put
    and act as part of the base.

    `lin` is a dict of per-coordinate arrays (K,): idx (flat index in x),
    group (coordinates in one group have disjoint image support, e.g. the sky
    of every image, or source p's flux in every image), image (which image
    the coordinate belongs to), is_log (True for log-transformed values),
    prior_mean / prior_prec (Gaussian prior in the unconstrained coordinate,
    precision 0 where there is none), optionally prior_slope (a term slope x
    the unconstrained coordinate in the log prior: 1 for a log coordinate
    whose prior is flat in the physical value); plus pix_image (n_data,), the
    image index of every flattened data pixel, and n_images
    (sampler.linear_coordinates builds it). The Metropolis-Hastings test is
    made per image (the conditional is block diagonal across images), and
    accepted_fraction is the fraction of images with a free coordinate whose
    refresh was accepted.

    With everything else fixed, image = base + Phi c, so the likelihood is
    exactly Gaussian in the physical values c: precision A = Phi^T W Phi,
    mean c_hat = A^{-1} Phi^T W r with r the data minus the base and
    W = 1 / (variance + extra_var). Phi comes from one JVP per group (the
    columns of a group are separated by image afterwards). The draw
    c' ~ N(c_hat, A^{-1}) is an independence proposal; the likelihood
    ratio cancels against the proposal exactly, leaving the prior ratio and,
    for log coordinates, the Jacobian prod(c / c') of the change of
    variables, so the move is an exact Metropolis-Hastings step for the
    target in the unconstrained coordinates. For a flux with the
    flat-in-flux prior (prior_slope 1) the prior ratio is c' / c and cancels
    the Jacobian: every positive draw is accepted, i.e. the refresh is a
    rejection sampler of the likelihood conditional truncated at zero. A
    proposal that sends a flux below zero is rejected for that image only
    (the model forbids it; for a faint epoch that happens often and must
    not block the other epochs).

    A ridge is added to A's diagonal so a column without support stays
    solvable: `extra_jitter` x that coordinate's own diagonal entry (1 where
    the entry is zero). It is per coordinate because the entries carry
    different units (sky and flux) and the frozen coordinates' placeholder
    1 must not set the scale: a ridge relative to the mean diagonal can be
    several percent of the flux precisions, which pulls their proposals that
    much toward zero. The proposal differs from the likelihood conditional
    by exp(-sum(jitter c^2) / 2), and the acceptance ratio carries the
    matching term, so the move stays exact. A Gaussian prior on an identity
    coordinate (a sky level) is conjugate and is part of the proposal; one
    on a log coordinate enters the acceptance ratio.

    c_mean and c_cov are the mean and covariance of the conditional of the
    physical values given the rest of the state under the likelihood and
    the sky prior, before the flux prior and the positivity constraint (not
    posterior moments). With a fixed variance plane that conditional is the
    Gaussian proposal itself.

    `noise` (build_likelihood's model.meta.noise: flattened "floor", "gain"
    and "vmin") is the noise model of a likelihood whose variance follows
    the model image, floor + gain * max(image, 0). The image depends on c,
    so the conditional is no longer Gaussian: the proposal is the Gaussian
    above with the weights of the current state, and the acceptance carries
    everything explicitly, per image: the likelihood ratio with each state's
    own variances (and the ln variance term), the prior ratio (the sky's
    Gaussian prior included), the Jacobian, and the ratio of the reverse
    proposal (built with the weights of the proposed state) to the forward
    one. `weight` then only marks the usable pixels.

    The proposal's mean and covariance are then not the conditional's: its
    weights are those of the state the chain happens to be in, and the
    conditional is skewed. c_mean and c_cov are the conditional's own,
    integrated by Gauss-Hermite quadrature about the proposal: `quad_nodes`
    nodes along each of an image's linear coordinates in the proposal's
    whitened frame (a tensor grid over the groups, quad_nodes^groups
    evaluations of the conditional likelihood, which needs no new render:
    the image is linear in these coordinates), each weighted by the ratio of
    the conditional to the proposal there.
    """
    if noise is not None:
        n_floor, n_gain, n_vmin = (jnp.asarray(noise[k], data.dtype) for k in ("floor", "gain", "vmin"))
        valid = (weight > 0).astype(data.dtype)
        # Gauss-Hermite nodes for the conditional's moments: a tensor grid over the groups (an image has at most
        # one coordinate of each group), with the log weights of the standard normal
        gh_z, gh_w = np.polynomial.hermite_e.hermegauss(int(quad_nodes))
        n_g = int(np.asarray(lin["group"]).max()) + 1
        pick = np.stack(np.meshgrid(*[np.arange(len(gh_z))] * n_g, indexing="ij"), axis=-1).reshape(-1, n_g)
        quad_z = jnp.asarray(gh_z[pick], data.dtype)  # (Q, G)
        quad_logw = jnp.asarray(np.log(gh_w / gh_w.sum())[pick], data.dtype)  # (Q, G)
    lin_idx = jnp.asarray(lin["idx"])
    lin_group = np.asarray(lin["group"])
    lin_image = jnp.asarray(lin["image"])
    lin_is_log = jnp.asarray(lin["is_log"])
    prior_mean = jnp.asarray(lin["prior_mean"])
    prior_prec = jnp.asarray(lin["prior_prec"])
    prior_slope = jnp.asarray(lin.get("prior_slope", np.zeros(len(lin["idx"]))))
    pix_image = jnp.asarray(lin["pix_image"])
    n_images = int(lin["n_images"])
    n_groups = int(lin_group.max()) + 1
    group_of = jnp.asarray(lin_group)
    K = len(lin["idx"])

    def columns(x):
        """Phi (K, n_data): the image response per unit physical value, and c (K,)."""
        c = jnp.where(lin_is_log, jnp.exp(x[lin_idx]), x[lin_idx])
        dcdx = jnp.where(lin_is_log, c, 1.0)
        rows = []
        for g in range(n_groups):
            v = jnp.zeros_like(x).at[lin_idx].add(jnp.where(group_of == g, 1.0, 0.0).astype(x.dtype))
            rows.append(jax.jvp(images, (x,), (v,))[1])
        J = jnp.stack(rows)  # (G, n_data), d image / d x along each group
        same_image = (pix_image[None, :] == lin_image[:, None]).astype(x.dtype)
        phi = J[group_of] * same_image / dcdx[:, None]
        return phi, c

    def solve(phi_a, w, r, c, active):
        """The Gaussian of the linear coordinates under the weights w: the Cholesky factor of its precision (ridge
        and conjugate sky prior included, see the docstring) and its mean."""
        pw = phi_a * w[None, :]
        A = pw @ phi_a.T
        support = jnp.diagonal(A)
        jitter = active * jnp.where(support > 0, extra_jitter * support, 1.0)
        conj = jnp.where(lin_is_log, 0.0, prior_prec) * active
        A = A + jnp.diag(1.0 - active + jitter + conj)
        b = pw @ r + (1.0 - active) * c + conj * prior_mean
        L = jnp.linalg.cholesky(A)
        return L, jax.scipy.linalg.cho_solve((L, True), b)

    def conditional_moments(phi_a, img, var, extra_var, L, c_mean, c_cov, c, active):
        """Mean and covariance of the conditional of the linear coordinates under the noise model (likelihood and
        the sky's Gaussian prior), by quadrature about the Gaussian proposal N(c_mean, (L L^T)^-1) built at the
        state with image `img` and variances `var`. Per image: the proposal's precision is block diagonal across
        images and its Cholesky factor has no fill between them, so a node z of the whitened frame moves each
        image's coordinates by that image's z alone."""
        conj = jnp.where(lin_is_log, 0.0, prior_prec) * active
        img_0 = img + phi_a.T @ (c_mean - c)  # the proposal's centre: every node is compared with it pixel by pixel (float32)
        var_0 = jnp.maximum(n_floor + n_gain * jnp.maximum(img_0, 0.0), n_vmin) + extra_var

        def node(zg):
            zk = zg[group_of] * active
            dc = jax.scipy.linalg.solve_triangular(L, zk, trans=1, lower=True)
            img_j = img_0 + phi_a.T @ dc
            var_j = jnp.maximum(n_floor + n_gain * jnp.maximum(img_j, 0.0), n_vmin) + extra_var
            d_lik = -0.5 * valid * ((data - img_j) ** 2 / var_j - (data - img_0) ** 2 / var_0 + jnp.log(var_j / var_0))
            d_prior = -0.5 * conj * ((c_mean + dc - prior_mean) ** 2 - (c_mean - prior_mean) ** 2)
            # ln(conditional / proposal) per image, up to a constant: the proposal is exp(-|z|^2 / 2) in this frame
            return dc, jax.ops.segment_sum(d_lik, pix_image, n_images) + jax.ops.segment_sum(d_prior + 0.5 * zk**2, lin_image, n_images)

        dc, log_ratio = jax.vmap(node)(quad_z)  # (Q, K), (Q, n_images)
        log_w = jnp.sum(quad_logw, axis=1)[:, None] + log_ratio
        w = jnp.exp(log_w - jnp.max(log_w, axis=0, keepdims=True))
        w = (w / jnp.sum(w, axis=0, keepdims=True))[:, lin_image]  # (Q, K): the weights of each coordinate's image
        shift = jnp.sum(w * dc, axis=0)
        dev = dc - shift[None, :]
        same_image = lin_image[:, None] == lin_image[None, :]
        cov = jnp.where(same_image, (w * dev).T @ dev, 0.0)
        # a frozen coordinate, or one without support in the data, keeps the proposal's (placeholder) entries
        support = jnp.sum(phi_a**2 * (valid / var)[None, :], axis=1)
        ok = (active > 0) & (support > 0) & jnp.isfinite(shift)
        both = ok[:, None] & ok[None, :] & jnp.all(jnp.isfinite(cov))
        return jnp.where(ok, c_mean + shift, c_mean), jnp.where(both, cov, c_cov)

    def single_noise(key, x, extra_var, active):
        """The refresh under the noise model: a Metropolis-Hastings move per image whose proposal depends on the
        current state through the weights."""
        key_z, key_u = jax.random.split(key)
        phi, c = columns(x)
        phi_a = phi * active[:, None]
        img = images(x)
        r = data - img + phi_a.T @ c  # data minus the base image
        var = jnp.maximum(n_floor + n_gain * jnp.maximum(img, 0.0), n_vmin) + extra_var
        L, c_mean = solve(phi_a, valid / var, r, c, active)
        c_cov = jax.scipy.linalg.cho_solve((L, True), jnp.eye(K, dtype=x.dtype))
        z = jax.random.normal(key_z, (K,), x.dtype) * active
        c_new = c_mean + jax.scipy.linalg.solve_triangular(L, z, trans=1, lower=True)
        q_mean, q_cov = conditional_moments(phi_a, img, var, extra_var, L, c_mean, c_cov, c, active)
        x_lin = x[lin_idx]
        x_lin_new = jnp.where(lin_is_log, jnp.log(jnp.where(c_new > 0, c_new, 1.0)), c_new)
        x_lin_new = jnp.where(active > 0, x_lin_new, x_lin)
        # the proposed state's image, variances and its own Gaussian (the reverse proposal)
        img_new = img + phi_a.T @ (c_new - c)
        var_new = jnp.maximum(n_floor + n_gain * jnp.maximum(img_new, 0.0), n_vmin) + extra_var
        L_new, c_mean_new = solve(phi_a, valid / var_new, r, c_new, active)
        # likelihood ratio per image, pixel by pixel before the sum (float32)
        d_lik = -0.5 * valid * ((data - img_new) ** 2 / var_new - (data - img) ** 2 / var + jnp.log(var_new / var))
        log_alpha = jax.ops.segment_sum(d_lik, pix_image, n_images)
        # proposal ratio ln q(c | c') - ln q(c' | c): each precision is block diagonal across images, so the
        # quadratic form (d_k (A d)_k summed over an image's coordinates) and the log determinant (ln L_kk summed
        # over them: a Cholesky factor has no fill between unconnected blocks) both split per image
        fwd, rev = c_new - c_mean, c - c_mean_new
        A_fwd, A_rev = L @ (L.T @ fwd), L_new @ (L_new.T @ rev)
        per_coord = (
            -0.5 * rev * A_rev + jnp.log(jnp.diagonal(L_new))
            + 0.5 * fwd * A_fwd - jnp.log(jnp.diagonal(L))
            # priors: Gaussian on the unconstrained coordinate (a sky level's is on its physical value, the same thing) and the flux slope
            - 0.5 * prior_prec * ((x_lin_new - prior_mean) ** 2 - (x_lin - prior_mean) ** 2)
            + prior_slope * (x_lin_new - x_lin)
            + jnp.where(lin_is_log & (active > 0), x_lin - x_lin_new, 0.0)  # Jacobian of c = exp(x)
        )  # fmt: skip
        per_coord = jnp.where(active > 0, per_coord, 0.0)
        bad = (active > 0) & ((lin_is_log & (c_new <= 0)) | ~jnp.isfinite(c_new) | ~jnp.isfinite(per_coord))
        log_alpha = log_alpha + jax.ops.segment_sum(jnp.where(bad, 0.0, per_coord), lin_image, n_images)
        n_bad = jax.ops.segment_sum(bad.astype(x.dtype), lin_image, n_images)
        n_active = jax.ops.segment_sum(active, lin_image, n_images)
        log_alpha = jnp.where((n_bad > 0) | ~jnp.isfinite(log_alpha), -jnp.inf, log_alpha)
        u = jax.random.uniform(key_u, (n_images,), dtype=x.dtype)
        accept_image = (jnp.log(u) < log_alpha) & (n_active > 0)
        x_out = x.at[lin_idx].set(jnp.where(accept_image[lin_image], x_lin_new, x_lin))
        frac = jnp.sum(accept_image) / jnp.maximum(jnp.sum(n_active > 0), 1.0)
        return x_out, frac, q_mean, q_cov

    def single(key, x, extra_var, active):
        """The refresh with a fixed variance plane: an independence proposal from the Gaussian conditional."""
        key_z, key_u = jax.random.split(key)
        phi, c = columns(x)
        w = weight / (1.0 + extra_var * weight)  # 1 / (var + extra_var); masked pixels stay 0
        phi_a = phi * active[:, None]
        r = data - images(x) + phi_a.T @ c  # data minus the base image
        pw = phi_a * w[None, :]
        A = pw @ phi_a.T
        support = jnp.diagonal(A)
        jitter = active * jnp.where(support > 0, extra_jitter * support, 1.0)  # a column without support stays solvable
        A = A + jnp.diag(1.0 - active + jitter)
        b = pw @ r + (1.0 - active) * c
        # the Gaussian prior of an identity coordinate (a sky level) is conjugate: it goes into the proposal
        conj = jnp.where(lin_is_log, 0.0, prior_prec) * active
        A = A + jnp.diag(conj)
        b = b + conj * prior_mean
        L = jnp.linalg.cholesky(A)
        c_mean = jax.scipy.linalg.cho_solve((L, True), b)
        c_cov = jax.scipy.linalg.cho_solve((L, True), jnp.eye(K, dtype=x.dtype))
        z = jax.random.normal(key_z, (K,), x.dtype) * active
        c_new = c_mean + jax.scipy.linalg.solve_triangular(L, z, trans=1, lower=True)  # L^{-T} z ~ N(0, A^{-1})
        x_lin = x[lin_idx]
        x_lin_new = jnp.where(lin_is_log, jnp.log(jnp.where(c_new > 0, c_new, 1.0)), c_new)
        x_lin_new = jnp.where(active > 0, x_lin_new, x_lin)
        # Metropolis-Hastings test per image: the conditional is block diagonal
        # across images, so the joint draw is a set of independent per-image
        # proposals, and one epoch whose flux is consistent with zero (a
        # negative draw) must not veto every other epoch's refresh.
        per_coord = (
            -0.5 * jnp.where(lin_is_log, prior_prec, 0.0) * ((x_lin_new - prior_mean) ** 2 - (x_lin - prior_mean) ** 2)
            + prior_slope * (x_lin_new - x_lin)
            + jnp.where(lin_is_log & (active > 0), x_lin - x_lin_new, 0.0)  # Jacobian of c = exp(x)
            + 0.5 * jitter * (c_new**2 - c**2)  # likelihood / proposal mismatch from the ridge
        )
        bad = (active > 0) & ((lin_is_log & (c_new <= 0)) | ~jnp.isfinite(c_new) | ~jnp.isfinite(per_coord))
        log_alpha = jax.ops.segment_sum(jnp.where(bad, 0.0, per_coord), lin_image, n_images)
        n_bad = jax.ops.segment_sum(bad.astype(x.dtype), lin_image, n_images)
        n_active = jax.ops.segment_sum(active, lin_image, n_images)
        log_alpha = jnp.where(n_bad > 0, -jnp.inf, log_alpha)
        u = jax.random.uniform(key_u, (n_images,), dtype=x.dtype)
        accept_image = (jnp.log(u) < log_alpha) & (n_active > 0)
        accept_coord = accept_image[lin_image]
        x_out = x.at[lin_idx].set(jnp.where(accept_coord, x_lin_new, x_lin))
        # fraction of the images with a free coordinate whose refresh was accepted
        frac = jnp.sum(accept_image) / jnp.maximum(jnp.sum(n_active > 0), 1.0)
        return x_out, frac, c_mean, c_cov

    return jax.jit(jax.vmap(single if noise is None else single_noise, in_axes=(0, 0, 0, None)))
