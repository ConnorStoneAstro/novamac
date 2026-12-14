"""
Predictor-corrector annealed sampling of the novamac posterior with a
diffusion (VE-SDE) host prior.

The idea
--------
The host-galaxy prior is a score/energy model trained at noise levels
sigma(t), t in [0, 1]. The annealed target at time t is

    log pi_t(theta) = log L_t(theta) + log p_t(theta),

with the prior at noise level sigma(t) and the likelihood broadened
consistently: a Gaussian perturbation of the scene's log-pixels x by sigma_t
is a log-normal perturbation of the fluxes, so data pixel i gets the extra
variance (exp(sigma_t^2) - 1) * jj_i with jj = diag(J_x J_x^T), J_x =
d(images)/dx, estimated once with Hutchinson probes at the initial scene (the
sensible linearisation point; the annealed state at large t is mostly noise).
For sigma_t << 1 that is the familiar sigma_t^2 * jj; for sigma_t >~ 1 it
saturates and the likelihood goes flat. The log-normal mean shift
exp(sigma_t^2 / 2) is ignored; it vanishes as t -> 0.

Each step from t_prev to t is a predictor-corrector pair:
  * predictor: one Heun step of the reverse VE diffusion of the scene from
    sigma(t_prev) to sigma(t) driven by the PRIOR score alone, with a tunable
    noise fraction (0 = probability-flow ODE, 1 = reverse SDE). Only the
    diffused coordinates (the scene) move. The likelihood enters through the
    corrector only (see make_chunk_runner for why).
  * corrector: one exact Metropolis-corrected HMC transition for pi_t.
A predictor-only runner (make_predictor_runner) does the first half alone, for
anneal segments run as plain prior diffusion between two noise levels.
Only the final state is meant to be a sample of the t = 0 posterior.

Mechanics
---------
* Chain-vmapped, jitted chunks of `chunk_steps` steps (`make_chunk_runner`).
* An exact Gibbs-type refresh of the linear parameters, sky levels and point
  source fluxes (`make_linear_gibbs_fn`), run once per chunk.
* The annealed target itself (`Target` / `make_target`): with Tweedie on, the
  likelihood is evaluated on the denoised scene x + sigma_t^2 * score.
  Step size and the schedule are plain arguments; the host loop adapts the
  step size between chunks without recompiling.
* Diagonal mass matrix, fixed in shape: inv_mass(t) = inv_mass0 +
  mass_sigma_frac * sigma(t)^2 on the scene, where inv_mass0 is a
  Gauss-Newton estimate of the t = 0 posterior variance made once at setup
  (`make_gauss_newton_fn`). Nothing about the mass is learned from the chain,
  so it cannot drift; a bad mass only shows up as a small step size.
* Every coordinate has a release time t_release and is frozen (zero
  velocity, zero kinetic energy, masked out of the kicks) while t > t_release;
  +inf = always free, -inf = always frozen.
* `make_score_fn` returns the norms of the likelihood and prior scores (full
  vector, scene block, metric-weighted scene block) and their cosine on the
  scene block, to see whether one term is annealing out before the other.

Everything here works in caskade's unconstrained (ValidContext) space; the
scene block there is exactly log(I), the prior's own coordinate.
"""

import caskade as ck
import jax
import jax.numpy as jnp
import numpy as np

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
    group-0 parameter vector in caskade's unconstrained space.

    The ValidContext is entered *inside* each function on purpose: caskade's
    valid_context is a plain Python flag read when the forward methods are
    traced, so this guarantees every trace works in unconstrained space no
    matter where the function is first called from.
    """

    def call(method, x, **kwargs):
        with ck.ValidContext(model):
            return method(params=(x, group1), **kwargs)

    log_lik = jax.jit(lambda x, extra_var: call(model.log_likelihood, x, extra_var=extra_var))
    log_prior = jax.jit(lambda x, t: call(model.log_prior, x, t=t))
    images = jax.jit(lambda x: call(model.model_image_flat, x))
    return log_lik, log_prior, images


def make_nuisance_log_prior(model, group1):
    """Jitted log_prior_nuisance(x): every prior term except the host prior
    on the scene (Gaussian, no network), or None if the model has no such
    method. Used by the non-scene HMC sub-step, which holds the scene fixed."""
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
    afterwards would compute and throw away (the non-scene sub-step runs
    nuisance_integration_steps of those per step). Not jitted: it is traced
    inside the chunk runner. Only valid while the scene is in group 0 and is
    the model's only group-2 candidate (checked)."""
    if scene_param.group != 0:
        raise ValueError(f"the scene parameter {scene_param.name} is in group {scene_param.group}, expected 0")

    def log_lik_nuisance(x_nuis, scene, extra_var):
        scene_param.group = 2
        try:
            if model.dynamic_param_groups != (0, 1, 2):
                raise ValueError(f"unexpected parameter groups {model.dynamic_param_groups} with the scene in group 2")
            with ck.ValidContext(model):
                return model.log_likelihood(params=(x_nuis, group1, scene), extra_var=extra_var)
        finally:
            scene_param.group = 0

    return log_lik_nuisance


def make_scene_log_lik(model, group1, scene_param):
    """
    Jitted log_lik_scene(x_scene, x_nuis, extra_var): the likelihood with the
    scene coordinates as the differentiated argument and every other group-0
    parameter (x_nuis, their entries in group-0 order with the scene removed,
    i.e. x[nuisance_idx]) as a non-differentiated one. The scene HMC step only
    ever uses the scene part of the gradient (the non-scene coordinates move in
    their own sub-step), so differentiating with respect to the scene alone
    spares the renderer the PSF and alignment adjoints. Same mechanism as
    make_nuisance_log_lik: at trace time the other parameters are moved to
    caskade group 2 and the model called with params=(x_scene, group1, x_nuis).
    """
    if scene_param.group != 0:
        raise ValueError("the scene parameter must be in group 0")
    others = [p for p in model.dynamic_params if p.group == 0 and p is not scene_param]

    def log_lik_scene(x_scene, x_nuis, extra_var):
        for p in others:
            p.group = 2
        try:
            if model.dynamic_param_groups != (0, 1, 2):
                raise ValueError(f"unexpected parameter groups {model.dynamic_param_groups}")
            with ck.ValidContext(model):
                return model.log_likelihood(params=(x_scene, group1, x_nuis), extra_var=extra_var)
        finally:
            for p in others:
                p.group = 0

    return jax.jit(log_lik_scene)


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


# exp(sigma^2) - 1 is capped at exp(MAX_LOG_BROADENING) so float32 never
# overflows to inf (inf * 0 = nan on data pixels with jj = 0).
MAX_LOG_BROADENING = 60.0


def make_broadening_fn(sde, data_std=None, table=None):
    """
    broaden(t) = exp(v(t)) - 1: the factor multiplying jj in the likelihood's
    extra variance (see the module docstring), the second moment of a
    log-normal pixel factor with log variance v(t).

    v(t) = sigma(t)^2 when the likelihood is evaluated on the noisy x_t
    itself. With `data_std` given, the likelihood is evaluated on the
    Tweedie-denoised scene (see make_target) and what is left is the
    denoiser's residual uncertainty, approximated as in PiGDM by
    v(t) = sigma^2 s^2 / (sigma^2 + s^2) with s the prior's data scale;
    v -> sigma^2 at small sigma and saturates at s^2. With `table`
    (sigmas, v) the tabulated v is used instead (make_log_variance_fn).
    """
    log_variance = make_log_variance_fn(sde, data_std, table)
    # zero at t = 0: the hold samples the plain likelihood (the Tweedie shift
    # and the mean correction switch off there too), not one broadened by
    # the residual sigma_min noise
    return lambda t: jnp.where(t > 0, jnp.expm1(jnp.minimum(log_variance(t), MAX_LOG_BROADENING)), 0.0)


def make_log_variance_fn(sde, data_std=None, table=None):
    """v(t): the residual log-variance of the scene the likelihood sees
    (see make_broadening_fn): sigma(t)^2, or the Tweedie residual
    sigma^2 s^2 / (sigma^2 + s^2) with `data_std` given, or a measured one
    with `table` = (sigmas, v) (sampler.calibrate_tweedie_variance),
    interpolated in log sigma - log v and held constant beyond its ends."""
    sigma_fn = make_sigma_fn(sde)
    if table is not None:
        log_sig, log_v = (jnp.asarray(np.log(np.asarray(a, dtype=np.float64)), dtype=jnp.float32) for a in table)
        return lambda t: jnp.exp(jnp.interp(jnp.log(sigma_fn(t)), log_sig, log_v))

    def log_variance(t):
        s2 = sigma_fn(t) ** 2
        if data_std is None:
            return s2
        return s2 * data_std**2 / (s2 + data_std**2)

    return log_variance


def make_jacobian_factor_fn(sde, table):
    """The scalar denoiser Jacobian that goes with a tabulated residual
    variance: v(t) / sigma_t^2, at most 1. The denoiser's Jacobian is the
    covariance of the clean scene given the noisy one over sigma^2, so this is
    what s_a^2 / (sigma_t^2 + s_a^2) is for a Gaussian prior, with the
    variance measured instead of assumed."""
    sigma_fn, log_variance = make_sigma_fn(sde), make_log_variance_fn(sde, None, table)
    return lambda t: jnp.minimum(1.0, log_variance(t) / sigma_fn(t) ** 2)


# The annealing target
#####################################################################
JACOBIANS = ("identity", "scalar", "exact")


class Target:
    """
    The annealed log density pi_t(x) = log p_t(x) + log L(y | x_hat(x)) and
    its force, built by make_target. With `tweedie` on, the likelihood is
    evaluated on the Tweedie estimate of the clean scene,

        x_hat = x + sigma_t^2 * grad log p_t(x)   (scene coordinates, t > 0),

    rather than on the noisy x_t itself (PiGDM-style). Evaluating the
    likelihood on x_t forces the sigma_t noise out of the scene wherever the
    data constrain it and leaves it in the PSF margin, which is not a noised
    version of the t = 0 posterior; through the denoiser the likelihood is
    insensitive to the noise directions, so the noise stays everywhere. At
    t = 0 (the hold) the plain likelihood is used, so the reported states are
    draws from the true posterior.

    The force is score + J^T grad_x_hat log L with J the denoiser's
    Jacobian d x_hat / d x, chosen by `jacobian`:
      "identity"  J = I. Costs nothing: the score is the prior's gradient
                  the corrector needs anyway.
      "scalar"    J = s_a^2 / (sigma_t^2 + s_a^2) on the scene, the Jacobian
                  of the denoiser of a Gaussian prior of scale s_a
                  (`jacobian_sigma`; PiGDM's assumption, the one the
                  broadening makes too), or `jacobian_fn`(t) when given
                  (make_jacobian_factor_fn: the factor that goes with a
                  measured residual variance). Also free. Suppresses the
                  likelihood force at large sigma_t, where the identity
                  overstates it by sigma_t^2 / s_a^2.
      "exact"     adds the missing term sigma^2 * H v, one Hessian-vector
                  product of the prior per evaluation (a few times the cost).
    None of this costs correctness: the Metropolis test uses the exact log
    density, and a leapfrog with any position-dependent force is reversible
    and volume preserving, so HMC remains exact for pi_t; only the
    acceptance suffers where the force is far from the true gradient.

    Mean correction (`log_var_fn` given): the scene the likelihood renders is
    shifted by -v(t)/2 in log I, v the residual log-variance of the scene it
    sees (the broadening's log variance: sigma_t^2, or the Tweedie residual).
    The data constrain the local average of exp(x) over the scene pixels and
    the PSF under each data pixel, and for a field with log-mean mu and
    residual pixel scatter v that average is exp(mu + v/2); without the
    shift, matching the data pushes mu down by v/2 wherever the data have a
    say and leaves the PSF margin alone, which is the dark box the size of
    the cutout seen in annealed scenes. With it the rendered flux is the mean
    over the residual scatter and the log-level is unbiased. Zero at t = 0.
    """

    def __init__(self, log_lik, log_prior, sigma_fn, scene_mask, tweedie=True, jacobian="identity", log_var_fn=None, jacobian_sigma=None,
                 lik_scene=None, scene_idx=None, nuisance_idx=None, jacobian_fn=None):
        self.log_lik, self.log_prior, self.sigma_fn = log_lik, log_prior, sigma_fn
        # with lik_scene (make_scene_log_lik) the likelihood force is taken with
        # respect to the scene coordinates only (zero elsewhere): for the scene
        # HMC step when the other coordinates have their own sub-step
        self.lik_scene = lik_scene
        self.scene_idx = None if scene_idx is None else jnp.asarray(scene_idx)
        self.nuisance_idx = None if nuisance_idx is None else jnp.asarray(nuisance_idx)
        self.scene_mask = jnp.asarray(scene_mask)
        self.tweedie = bool(tweedie)
        if isinstance(jacobian, (bool, np.bool_)):  # the old exact_jacobian flag
            jacobian = "exact" if jacobian else "identity"
        if jacobian not in JACOBIANS:
            raise ValueError(f"jacobian must be one of {JACOBIANS}, got {jacobian!r}")
        if jacobian == "scalar" and jacobian_fn is None and not (jacobian_sigma is not None and float(jacobian_sigma) > 0):
            raise ValueError("the scalar Jacobian needs jacobian_sigma > 0 or a jacobian_fn")
        self.jacobian, self.jacobian_sigma = jacobian, None if jacobian_sigma is None else float(jacobian_sigma)
        self.jacobian_fn = jacobian_fn
        self.log_var_fn = log_var_fn
        self.prior_vg = jax.value_and_grad(log_prior)
        self.lik_vg = jax.value_and_grad(log_lik)
        self.prior_grad = jax.grad(log_prior)

    def shift(self, t, score):
        """(scene the likelihood sees) - x: the Tweedie step sigma_t^2 * score
        and the log-normal mean correction -v(t)/2, on the scene for t > 0."""
        out = jnp.zeros_like(score)
        if self.tweedie:
            out = out + self.sigma_fn(t) ** 2 * score
        if self.log_var_fn is not None:
            out = out - 0.5 * self.log_var_fn(t)
        return jnp.where(t > 0, out * self.scene_mask, 0.0)

    def denoise(self, x, t):
        """The scene the likelihood sees at time t."""
        if not self.tweedie and self.log_var_fn is None:
            return x
        score = self.prior_grad(x, t) if self.tweedie else jnp.zeros_like(x)
        return x + self.shift(t, score)

    def lik_force(self, x_hat, extra_var):
        """(log L, its gradient at x_hat): with respect to every coordinate, or
        to the scene coordinates only (zero elsewhere) when lik_scene is set."""
        if self.lik_scene is None:
            return self.lik_vg(x_hat, extra_var)
        sidx, nidx = self.scene_idx, self.nuisance_idx
        ll, g_s = jax.value_and_grad(lambda s: self.lik_scene(s, x_hat[nidx], extra_var))(x_hat[sidx])
        return ll, jnp.zeros_like(x_hat).at[sidx].set(g_s)

    def parts(self, x, t, extra_var):
        """(log L, log p_t, grad log L wrt x (force part), score)."""
        lp, score = self.prior_vg(x, t)
        return self._parts_from_prior(x, t, extra_var, lp, score)

    def parts_cached(self, x, t, extra_var, lp, score):
        """parts() with the prior's value and score at (x, t) supplied: for a
        state whose scene and t are unchanged since they were computed (the
        non-scene coordinates may have moved: `lp` is then the prior with its
        non-scene part updated, and `score` is used on the scene only). The
        exact Jacobian needs the prior anyway and evaluates it."""
        if self.tweedie and self.jacobian == "exact":
            return self.parts(x, t, extra_var)
        return self._parts_from_prior(x, t, extra_var, lp, score)

    def _parts_from_prior(self, x, t, extra_var, lp, score):
        x_hat = x + self.shift(t, score)
        ll, g_ll = self.lik_force(x_hat, extra_var)
        if self.tweedie and self.jacobian == "exact":
            # (d x_hat / d x)^T g = g + sigma^2 H (M g) on the scene, H the prior's Hessian
            v = g_ll * self.scene_mask
            hvp = jax.jvp(lambda y: self.prior_grad(y, t), (x,), (v,))[1]
            g_ll = g_ll + jnp.where(t > 0, self.sigma_fn(t) ** 2 * hvp * self.scene_mask, 0.0)
        elif self.tweedie and self.jacobian == "scalar":
            g_ll = g_ll * jnp.where((t > 0) & (self.scene_mask > 0), self.jacobian_factor(t), 1.0)
        return ll, lp, g_ll, score

    def jacobian_factor(self, t):
        """s_a^2 / (sigma_t^2 + s_a^2): the scalar Jacobian of the denoiser of a
        Gaussian prior of scale s_a, or jacobian_fn(t) when that was given
        (1 for the other choices)."""
        if self.jacobian != "scalar":
            return jnp.ones_like(jnp.asarray(t, dtype=jnp.float32))
        if self.jacobian_fn is not None:
            return self.jacobian_fn(t)
        s2 = self.jacobian_sigma**2
        return s2 / (self.sigma_fn(t) ** 2 + s2)

    def value_and_grad(self, x, t, extra_var):
        """((log pi_t, (log L, log p_t, prior score)), force), the shape
        jax.value_and_grad(has_aux=True) gives; the score is kept so the
        non-scene sub-step can form x_hat without another prior evaluation."""
        ll, lp, g_ll, score = self.parts(x, t, extra_var)
        return (ll + lp, (ll, lp, score)), g_ll + score

    def value_and_grad_cached(self, x, t, extra_var, lp, score):
        """value_and_grad with the prior's (value, score) supplied (parts_cached)."""
        ll, lp, g_ll, score = self.parts_cached(x, t, extra_var, lp, score)
        return (ll + lp, (ll, lp, score)), g_ll + score


def make_target(log_lik, log_prior, sigma_fn, scene_mask, tweedie=True, jacobian="identity", log_var_fn=None, jacobian_sigma=None,
                lik_scene=None, scene_idx=None, nuisance_idx=None, jacobian_fn=None):
    return Target(log_lik, log_prior, sigma_fn, scene_mask, tweedie, jacobian, log_var_fn, jacobian_sigma, lik_scene, scene_idx, nuisance_idx,
                  jacobian_fn)  # fmt: skip


# Jacobian diagonal
#####################################################################
def hutchinson_jj_diag(images, x0, scene_idx, rng_key, num_probes=256, batch=32):
    """
    diag(J J^T) with J = d images / d x[scene_idx], evaluated at x0, from
    Rademacher probe JVPs: E[(J z)^2] = diag(J J^T) for z with iid +-1 entries.
    Relative error per pixel ~ sqrt(2 / num_probes).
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


# Curvature groups for a pixel grid
#####################################################################
def strided_pixel_groups(scene_idx, shape, stride):
    """
    Partition the flat indices of a (rows, cols) pixel grid (row-major, as
    caskade flattens it) into stride^2 groups of pixels that are at least
    `stride` pixels apart in both directions. Pixels that far apart share no
    data pixels (up to PSF wings), so each group can be probed at once;
    residual coupling biases the estimated curvature up, i.e. the implied
    variance down, which for a mass matrix is the safe direction.
    """
    scene_idx = np.asarray(scene_idx)
    rows, cols = np.divmod(np.arange(len(scene_idx)), shape[1])
    return [
        scene_idx[(rows % stride == a) & (cols % stride == b)]
        for a in range(stride) for b in range(stride)
        if np.any((rows % stride == a) & (cols % stride == b))
    ]  # fmt: skip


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


# Curvature of the log density for a block (release criterion)
#####################################################################
def make_block_curvature_fn(target, broaden_fn, groups):
    """
    curvature(x, t, jj) -> negative diagonal Hessian of the log density at x
    (one chain, x of shape (dim,)) for the coordinates in `groups`, returned
    in the order of np.concatenate(groups). The groups are non-scene
    coordinates, which enter the likelihood directly, so the Hessian is taken
    at the denoised scene (target.denoise) with the scene held fixed.

    Each group must be a set of coordinates that are mutually decoupled in the
    Hessian (zero off-diagonal entries between them), because the whole group
    is probed with ONE Hessian-vector product: with a probe that is 1 on every
    coordinate of the group, (H z)_i = sum_j H_ij = H_ii for i in the group.
    For the novamac model this holds for "the PSF parameter n of every
    image", "Rd of every image", etc.: the likelihood is a sum over images and
    each image's PSF only enters its own term. Probing coordinate by
    coordinate instead (hundreds of HVPs batched together) needs hundreds of
    model passes' worth of memory and was what ran the GPU out of memory.

    The groups are evaluated one at a time, each HVP a separate jitted call,
    so the peak memory is that of a single forward-over-reverse pass.
    """
    groups = [jnp.asarray(g) for g in groups]
    log_lik, log_prior = target.log_lik, target.log_prior

    def logp(x, t, extra_var):
        return log_lik(x, extra_var) + log_prior(x, t)

    @jax.jit
    def hvp_diag(x, t, jj, probe):
        extra_var = broaden_fn(t) * jj
        x_hat = jax.lax.stop_gradient(target.denoise(x, t))
        grad = lambda y: jax.grad(logp)(y, t, extra_var)
        return -jax.jvp(grad, (x_hat,), (probe,))[1]

    def curvature(x, t, jj):
        out = []
        for g in groups:
            probe = jnp.zeros_like(x).at[g].set(1.0)
            out.append(hvp_diag(x, t, jj, probe)[g])
        return jnp.concatenate(out)

    return curvature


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


# Predictor step and predictor-only chunk
#####################################################################
def make_predictor_step(prior_grad, sigma_fn, predictor_noise, bound):
    """predictor_step(key, x, t_prev, t, scene_mask, g_cur=None) -> (x_new, rms
    displacement over the scene): one Heun step of the prior's reverse VE diffusion of the
    scene coordinates from sigma(t_prev) to sigma(t),
        dx = -(1 + eta)/2 * d(sigma^2) * score + sqrt(eta * |d(sigma^2)|) * z,
    eta = predictor_noise (1: reverse SDE, 0: probability-flow ODE), reflected
    into |x| <= bound; a no-op when sigma(t) >= sigma(t_prev) and when the
    step is non-finite. g_cur is the prior score at (x, t_prev) when the
    caller has it (the first Heun stage), else it is evaluated."""

    def predictor_step(key, x, t_prev, t, scene_mask, g_cur=None):
        n_scene = jnp.maximum(jnp.sum(scene_mask), 1.0)
        s_cur, s_new = sigma_fn(t_prev), sigma_fn(t)
        dvar = jnp.maximum(s_cur**2 - s_new**2, 0.0)  # decrease of the noise variance
        drift_coef = 0.5 * (1.0 + predictor_noise) * dvar
        noise = jnp.sqrt(predictor_noise * dvar) * jax.random.normal(key, x.shape, x.dtype) * scene_mask
        if g_cur is None:  # the score at (x, t_prev); the corrector that produced x already has it
            g_cur = prior_grad(x, t_prev)
        x_euler, _ = fold_into_box(x + drift_coef * g_cur * scene_mask + noise, bound, scene_mask)
        g_new = prior_grad(x_euler, t)
        x_new, _ = fold_into_box(x + 0.5 * drift_coef * (g_cur + g_new) * scene_mask + noise, bound, scene_mask)
        # a non-finite predictor step is dropped rather than propagated
        ok = jnp.all(jnp.isfinite(x_new))
        x_new = jnp.where(ok, x_new, x)
        return x_new, jnp.sqrt(jnp.sum(((x_new - x) * scene_mask) ** 2) / n_scene)

    return predictor_step


def make_predictor_runner(target, broaden_fn, sigma_fn, chunk_steps, predictor_noise=1.0, max_abs_scene=jnp.inf):
    """
    The predictor half of make_chunk_runner on its own: `chunk_steps` Heun
    steps of the prior's reverse diffusion of the scene, no corrector, no
    non-scene move. Same call signature and trace keys as the chunk runner
    (the step sizes, inverse mass and t_release are accepted and ignored),
    so the host loop can swap it in for a chunk. The likelihood plays no part
    in the move and is not evaluated: the trace's logprior is log p_t at the
    state each step ends on (its score is carried into the next step's first
    Heun stage, so each step costs two prior evaluations), and logdensity,
    loglik, accept_prob, log_alpha and the *_nuis keys are nan / False.
    """
    predictor_step = make_predictor_step(target.prior_grad, sigma_fn, predictor_noise, jnp.asarray(max_abs_scene))

    def single_chain(key, x, step_size, step_size_nuis, inv_mass0, ts, ts_prev, jj, t_release, scene_mask):
        def step(carry, inputs):
            x, score = carry
            key, t, t_prev = inputs
            x, pred_rms = predictor_step(key, x, t_prev, t, scene_mask, g_cur=score)
            lpr, score = target.prior_vg(x, t)  # log p_t at the new state; the score seeds the next step
            nan = jnp.asarray(jnp.nan, x.dtype)
            return (x, score), (nan, nan, lpr, nan, nan, False, pred_rms, nan, nan, False)

        keys = jax.random.split(key, chunk_steps)
        _, score0 = target.prior_vg(x, ts_prev[0])
        (x, _), (lp, ll, lpr, acc, la, div, prms, acc_n, la_n, div_n) = jax.lax.scan(step, (x, score0), (keys, ts, ts_prev))
        trace = {
            "logdensity": lp, "loglik": ll, "logprior": lpr,
            "accept_prob": acc, "log_alpha": la, "divergent": div, "predictor_rms": prms,
            "accept_prob_nuis": acc_n, "log_alpha_nuis": la_n, "divergent_nuis": div_n,
        }  # fmt: skip
        return x, trace

    return jax.jit(jax.vmap(single_chain, in_axes=(0, 0, 0, 0, None, None, None, None, None, None)))


# Predictor-corrector chunk
#####################################################################
def make_chunk_runner(
    target,
    broaden_fn,
    sigma_fn,
    num_integration_steps,
    chunk_steps,
    mass_sigma_frac=0.5,
    predictor_noise=1.0,
    max_abs_scene=jnp.inf,
    predictor=True,
    nuisance_log_prior=None,
    nuisance_steps=10,
    nuisance_log_lik=None,
    nuisance_idx=None,
    scene_idx=None,
    reuse_prior=False,
    carry_score=True,
    wall_idx=None,
    wall_center=None,
    wall_half=None,
):
    """
    Build the jitted, chain-vmapped function that advances every chain by
    `chunk_steps` predictor-corrector steps on `target` (a Target: the
    annealed log density, its force and the Tweedie map).

        run(keys, x, step_size, step_size_nuis, inv_mass0, ts, ts_prev, jj, t_release, scene_mask)
            -> (x, trace)

    keys, x, step_size, step_size_nuis carry a leading chain axis; inv_mass0 (dim,) is the
    t = 0 variance estimate shared by the chains, ts / ts_prev (chunk_steps,)
    are the diffusion time of each step and of the step before it (equal
    where the target does not move), jj is diag(J J^T) over the flattened
    data, t_release (dim,) is the time each coordinate becomes free, and
    scene_mask (dim,) is 1 on the diffused (scene) coordinates.

    Per step, with sigma_cur = sigma(t_prev) and sigma_new = sigma(t):
      predictor (scene only, skipped when sigma_new >= sigma_cur): a Heun
        step of dx = -(1 + eta)/2 * d(sigma^2) * score + sqrt(eta * |d(sigma^2)|) * z
        with eta = predictor_noise and the PRIOR score at the current noise
        level, i.e. exactly the prior's reverse VE diffusion (eta = 1) or
        probability-flow ODE (eta = 0). The likelihood enters only through
        the corrector: its score in log I is proportional to exp(x), so an
        unadjusted explicit step with it sends a pixel that is a few e-folds
        too bright straight into float32 overflow, whereas the Metropolis
        step just rejects such a move;
      corrector: one HMC transition for pi_t with inverse mass
        inv_mass0 + mass_sigma_frac * sigma_new^2 * scene_mask.

    trace is a dict of per-step arrays with shape (chains, chunk_steps):
        logdensity, loglik, logprior, accept_prob, log_alpha (log Metropolis
        ratio, -inf if non-finite), divergent, predictor_rms (rms predictor
        displacement over the scene).

    predictor=False skips the predictor altogether (corrector-only annealing).

    The prior's score at the state a corrector ends on is carried to the next
    step: the predictor's first Heun stage uses it instead of evaluating the
    prior again (carry_score; False re-evaluates, for testing). With
    reuse_prior (t constant within the chunk, so predictor must be False) the
    next corrector's initial evaluation reuses the carried prior value and
    score as well and only renders the likelihood (Target.parts_cached): the
    scene and t are unchanged, and the non-scene sub-step's change of the
    prior value is accounted for exactly, provided nuisance_log_prior is the
    non-scene part of the target's log prior (novamac's model: both are its
    _nuisance_log_prior). Either way one prior evaluation at the chunk's
    first state seeds the carry.

    With `nuisance_log_prior` given (the Gaussian prior on everything but the
    scene), each step is predictor -> HMC on the scene coordinates -> HMC on
    the released non-scene coordinates with the scene held fixed, the latter
    with its own step size `step_size_nuis` and `nuisance_steps` leapfrog
    steps and its own acceptance (trace keys *_nuis). With `nuisance_log_lik`
    (make_nuisance_log_lik) and the index arrays `nuisance_idx` / `scene_idx`
    (numpy, complementary), that sub-step differentiates the likelihood with
    respect to the non-scene coordinates only; without them it takes the
    full gradient and masks the scene part (the renderer's scene adjoint is
    then computed for nothing). Each sub-step is a
    valid kernel for the joint target with the other block fixed. The
    non-scene step sees the same scene the scene step does, x_hat (Tweedie
    + mean correction), formed from the score the scene step already
    computed, and its leapfrog needs only likelihood renders. Without it
    (None) one HMC moves every released coordinate, as before.

    max_abs_scene truncates the target to |x| <= max_abs_scene on the scene
    coordinates: the leapfrog reflects at the box (fold the coordinate back
    across however many walls it crossed, flip its momentum for an odd
    number, which keeps the integrator volume preserving and reversible, so
    no rejections at the wall; fold_into_box), the predictor reflects too,
    and the density is -inf outside as a backstop. The scene is stored as
    exp(x) in float32, which overflows at |x| ~ 88, so this keeps the chain
    on representable values when the noise level is large (sigma ~ 27 at
    t = 1 puts pixels beyond 88 at only 3.3 sigma). A hard wall without
    reflection would not do: with many pixels near the wall almost every
    proposal crosses it somewhere. Leave it at inf where the scene stays small.

    wall_idx / wall_center / wall_half put the same reflecting walls on other
    coordinates: x[wall_idx] stays within wall_center +- wall_half (arrays of
    one length; the target is truncated to that range). The leapfrog of
    whichever sub-step moves those coordinates reflects there as it does at
    the scene's box, so the density and its gradient agree everywhere the
    chain can be, which a clipped coordinate (caskade's two-sided `valid`,
    clip with a straight-through gradient) does not give: beyond the clip the
    density is flat while the gradient is not, and a chain that gets there
    loses its acceptance. A coordinate that starts inside never leaves, so no
    backstop in the density is needed.
    """
    L = num_integration_steps
    bound = jnp.asarray(max_abs_scene)
    walls = wall_idx is not None and len(wall_idx) > 0
    if walls:
        wall_idx = jnp.asarray(wall_idx)
        wall_center, wall_half = jnp.asarray(wall_center), jnp.asarray(wall_half)
    if reuse_prior and predictor:
        raise ValueError("reuse_prior needs predictor=False (t constant within the chunk)")
    seed_carry = reuse_prior or (predictor and carry_score)

    def _inside(val, x, scene_mask):
        return jnp.where(jnp.all(jnp.abs(x) * scene_mask <= bound), val, -jnp.inf)

    def _value_and_grad(x, t, extra_var, scene_mask):
        (val, aux), g = target.value_and_grad(x, t, extra_var)
        return (_inside(val, x, scene_mask), aux), g

    def _value_and_grad_cached(x, t, extra_var, scene_mask, lp, score):
        (val, aux), g = target.value_and_grad_cached(x, t, extra_var, lp, score)
        return (_inside(val, x, scene_mask), aux), g

    predictor_step = make_predictor_step(target.prior_grad, sigma_fn, predictor_noise, bound)

    def single_chain(key, x, step_size, step_size_nuis, inv_mass0, ts, ts_prev, jj, t_release, scene_mask):
        value_and_grad = lambda x, t, ev: _value_and_grad(x, t, ev, scene_mask)  # noqa: E731
        if nuisance_log_prior is not None:
            # the non-scene sub-step's target: likelihood at the (fixed) denoised
            # scene + the Gaussian nuisance prior; no host prior evaluation
            if nuisance_log_lik is None:
                def _nuis_logp(y, t, ev):
                    ll = target.log_lik(y, ev)
                    lpn = nuisance_log_prior(y)
                    return ll + lpn, (ll, lpn, jnp.zeros_like(y))
                nuis_value_and_grad = jax.value_and_grad(_nuis_logp, has_aux=True)
            else:
                nidx = jnp.asarray(nuisance_idx)
                sidx = jnp.asarray(scene_idx)

                def nuis_value_and_grad(y, t, ev):
                    # gradient with respect to the non-scene entries only; the
                    # scene enters as a non-differentiated argument (see
                    # make_nuisance_log_lik), the returned gradient is zero there
                    def logp(y_nuis):
                        ll = nuisance_log_lik(y_nuis, y[sidx], ev)
                        lpn = nuisance_log_prior(y.at[nidx].set(y_nuis))
                        return ll + lpn, (ll, lpn, jnp.zeros_like(y))

                    (val, aux), g_nuis = jax.value_and_grad(logp, has_aux=True)(y[nidx])
                    return (val, aux), jnp.zeros_like(y).at[nidx].set(g_nuis)

        def reflect_scene(x):
            # scene coordinates folded back into the box (no-op when bound = inf),
            # walled coordinates into their range; also returns which
            # coordinates need their momentum flipped
            x, flip = fold_into_box(x, bound, scene_mask)
            if walls:
                inside, flip_w = fold_into_box(x[wall_idx] - wall_center, wall_half, jnp.ones_like(wall_half))
                x, flip = x.at[wall_idx].set(inside + wall_center), flip.at[wall_idx].set(flip_w)
            return x, flip

        def corrector(key, x, t, extra_var, inv_mass, active, step_size, n_leap, vg, vg0=None):
            """One HMC transition on the coordinates in `active` with step size
            `step_size`, `n_leap` leapfrog steps and target value_and_grad `vg`
            (`vg0`, when given, evaluates the initial state instead)."""
            velocity_scale = inv_mass * active

            def kinetic(p):
                return 0.5 * jnp.sum(velocity_scale * p * p)

            (lp0, aux0), g0 = (vg if vg0 is None else vg0)(x, t, extra_var)
            key_momentum, key_accept = jax.random.split(key)
            p = jax.random.normal(key_momentum, x.shape, x.dtype) / jnp.sqrt(inv_mass) * active
            ke0 = kinetic(p)

            # Leapfrog: initial half kick, then n_leap x (drift, kick) with the
            # final kick halved so consecutive half kicks are merged.
            p = p + 0.5 * step_size * g0 * active

            def leap(i, state):
                x, p, _, _ = state
                x, reflected = reflect_scene(x + step_size * velocity_scale * p)
                p = jnp.where(reflected, -p, p)
                (lp, aux), g = vg(x, t, extra_var)
                p = p + step_size * g * active * jnp.where(i == n_leap - 1, 0.5, 1.0)
                return x, p, lp, aux

            x1, p1, lp1, aux1 = jax.lax.fori_loop(0, n_leap, leap, (x, p, lp0, aux0))
            ke1 = kinetic(p1)

            # lp is the log density with the prior's typical per-pixel energy
            # level subtracted inside its sum (the sampler calibrates it per
            # sigma), so the float32 totals stay small enough for this
            # difference to be meaningful; the raw totals are ~1e7.
            log_alpha = (lp1 - ke1) - (lp0 - ke0)
            log_alpha = jnp.where(jnp.isfinite(log_alpha), log_alpha, -jnp.inf)
            # Recovery, not a Metropolis move: a chain whose current density
            # is non-finite (which no valid state has) takes the first finite
            # proposal instead of rejecting forever.
            log_alpha = jnp.where(jnp.isfinite(lp0) | ~jnp.isfinite(lp1 - ke1), log_alpha, jnp.inf)
            accept_prob = jnp.minimum(1.0, jnp.exp(log_alpha))
            accept = jax.random.uniform(key_accept, dtype=x.dtype) < accept_prob
            divergent = log_alpha < -1000.0

            x = jnp.where(accept, x1, x)
            lp = jnp.where(accept, lp1, lp0)
            ll = jnp.where(accept, aux1[0], aux0[0])
            lpr = jnp.where(accept, aux1[1], aux0[1])
            score = jnp.where(accept, aux1[2], aux0[2])
            return x, (lp, ll, lpr, accept_prob, log_alpha, divergent), score, aux0

        def step(carry, inputs):
            # carry: the state, and the prior's value and score at it (the
            # score on the scene is what the next step can reuse; see above)
            x, lpr_c, score_c = carry
            key, t, t_prev = inputs
            key_pred, key_corr, key_nuis = jax.random.split(key, 3)
            if predictor:
                x, pred_rms = predictor_step(key_pred, x, t_prev, t, scene_mask, score_c if carry_score else None)
            else:
                pred_rms = jnp.zeros((), x.dtype)  # corrector only: HMC tracks the moving target by itself
            extra_var = broaden_fn(t) * jj
            # Frozen coordinates get no momentum, no velocity and no kicks,
            # which is HMC restricted to the active subspace.
            active = (t <= t_release).astype(x.dtype)
            inv_mass = inv_mass0 + mass_sigma_frac * sigma_fn(t) ** 2 * scene_mask
            vg0 = (lambda y, tt, ev: _value_and_grad_cached(y, tt, ev, scene_mask, lpr_c, score_c)) if reuse_prior else None
            if nuisance_log_prior is None:
                x, out, score, _ = corrector(key_corr, x, t, extra_var, inv_mass, active, step_size, L, value_and_grad, vg0)
                out_n = (jnp.nan, jnp.nan, False)
            else:
                # scene sub-step on the scene coordinates only ...
                x, out, score, _ = corrector(key_corr, x, t, extra_var, inv_mass, active * scene_mask, step_size, L, value_and_grad, vg0)
                # ... then the released non-scene coordinates with the scene held
                # at x_hat, the scene the likelihood sees (free: the score is the
                # one the scene step ended on)
                x_hat = x + target.shift(t, score)
                y, out_n6, _, aux0_n = corrector(
                    key_nuis, x_hat, t, extra_var, inv_mass, active * (1.0 - scene_mask), step_size_nuis, nuisance_steps,
                    nuis_value_and_grad,
                )
                x = jnp.where(scene_mask > 0, x, y)  # scene coordinates keep their raw values
                # the logged density describes the state returned: the likelihood
                # after the non-scene move, and the prior with its nuisance part
                # swapped (the host prior term is the scene step's, unchanged)
                ll_new, lpn_new, lpn_old = out_n6[1], out_n6[2], aux0_n[1]
                lpr_new = out[2] - lpn_old + lpn_new
                out = (ll_new + lpr_new, ll_new, lpr_new) + out[3:]
                out_n = (out_n6[3], out_n6[4], out_n6[5])
            return (x, out[2], score), out + (pred_rms,) + out_n

        keys = jax.random.split(key, chunk_steps)
        if seed_carry:
            lpr0, score0 = target.prior_vg(x, ts_prev[0])
        else:
            lpr0, score0 = jnp.zeros((), x.dtype), jnp.zeros_like(x)
        (x, _, _), (lp, ll, lpr, acc, la, div, prms, acc_n, la_n, div_n) = jax.lax.scan(step, (x, lpr0, score0), (keys, ts, ts_prev))
        trace = {
            "logdensity": lp, "loglik": ll, "logprior": lpr,
            "accept_prob": acc, "log_alpha": la, "divergent": div, "predictor_rms": prms,
            "accept_prob_nuis": acc_n, "log_alpha_nuis": la_n, "divergent_nuis": div_n,
        }  # fmt: skip
        return x, trace

    return jax.jit(jax.vmap(single_chain, in_axes=(0, 0, 0, 0, None, None, None, None, None, None)))


# Re-noise move
#####################################################################
def make_renoise_fn(target, broaden_fn, sigma_fn, scene_mask, residual_var_fn=None, max_abs_scene=jnp.inf):
    """
    Jitted, chain-vmapped Metropolis move that redraws the scene's noise:

        renoise(keys, x, t, jj) -> (x, accepted, log_alpha, logdensity, parts)

    parts (chains, 3) splits log_alpha into the likelihood change, the prior
    change and the proposal-density ratio log q(x|x') - log q(x'|x).

    The proposal takes the Tweedie estimate of the clean scene at the
    current state, D(x) = x + sigma_t^2 * score(x), and noises it back up
    to the current level, x' = D(x) + w_t * eps on the scene coordinates
    (the others unchanged), with w_t^2 = sigma_t^2 + residual_var_fn(t). It
    is accepted with the exact Metropolis ratio

        pi_t(x') q(x | x') / (pi_t(x) q(x' | x)),

    q(. | y) the Gaussian of width w_t about D(y), so the reverse density is
    evaluated at D(x').

    residual_var_fn(t) is the denoiser's residual variance, the scatter of
    the clean scene about its Tweedie estimate (the broadening's log
    variance, sigma^2 s^2 / (sigma^2 + s^2) with s the prior's data scale;
    None = 0). With it the proposal is, for a Gaussian prior, exactly the
    Gibbs move "draw the clean scene given x_t, then noise it to sigma_t",
    accepted always; without it the proposal contracts onto D(x) and the
    ratio rejects it once sigma_t is small against the number of pixels.
    The point of the move is a chain stuck with a poor noise realisation:
    the proposal depends on x only through D(x), so the noise is replaced
    wholesale instead of being diffused away pixel by pixel by HMC steps
    that are tiny at large sigma_t. The scene is clipped to
    |x| <= max_abs_scene like the leapfrog's box; the proposal densities
    use the clipped values.
    """
    scene_mask = jnp.asarray(scene_mask)
    bound = jnp.asarray(max_abs_scene)

    def single(key, x, t, jj):
        extra_var = broaden_fn(t) * jj
        s = sigma_fn(t)
        w = jnp.sqrt(s**2 + (residual_var_fn(t) if residual_var_fn is not None else 0.0))
        ll0, lp0, _, score0 = target.parts(x, t, extra_var)
        d0 = x + s**2 * score0 * scene_mask
        key_eps, key_u = jax.random.split(key)
        eps = jax.random.normal(key_eps, x.shape, x.dtype)
        x1 = jnp.where(scene_mask > 0, jnp.clip(d0 + w * eps, -bound, bound), x)
        ll1, lp1, _, score1 = target.parts(x1, t, extra_var)
        d1 = x1 + s**2 * score1 * scene_mask
        log_q_fwd = -0.5 * jnp.sum((((x1 - d0) * scene_mask) / w) ** 2)
        log_q_rev = -0.5 * jnp.sum((((x - d1) * scene_mask) / w) ** 2)
        log_alpha = (ll1 + lp1) - (ll0 + lp0) + log_q_rev - log_q_fwd
        log_alpha = jnp.where(jnp.isfinite(log_alpha), log_alpha, -jnp.inf)
        accept = jnp.log(jax.random.uniform(key_u, dtype=x.dtype)) < log_alpha
        x = jnp.where(accept, x1, x)
        parts = jnp.stack([ll1 - ll0, lp1 - lp0, log_q_rev - log_q_fwd])
        return x, accept, log_alpha, jnp.where(accept, ll1 + lp1, ll0 + lp0), parts

    return jax.jit(jax.vmap(single, in_axes=(0, 0, None, None)))


# Score diagnostics
#####################################################################
def make_score_fn(target, broaden_fn, scene_idx):
    """
    Jitted, chain-vmapped: score(x, t, jj, inv_mass) -> (scores, logdensity)
    with scores (chains, len(SCORE_FIELDS)) and logdensity (chains,) the
    target's value at x (the states handed in, e.g. after the Gibbs refresh).
    The likelihood part is the force the corrector uses (at the denoised scene).
    """
    scene_idx = jnp.asarray(scene_idx)

    def single(x, t, jj, inv_mass):
        ll, lp, gl, gp = target.parts(x, t, broaden_fn(t) * jj)
        gls, gps, ms = gl[scene_idx], gp[scene_idx], inv_mass[scene_idx]
        norm = lambda v: jnp.sqrt(jnp.sum(v * v))
        mnorm = lambda v: jnp.sqrt(jnp.sum(ms * v * v))
        cos = jnp.sum(gls * gps) / (norm(gls) * norm(gps) + jnp.finfo(x.dtype).tiny)
        return jnp.stack([norm(gl), norm(gp), norm(gls), norm(gps), mnorm(gls), mnorm(gps), cos]), ll + lp

    return jax.jit(jax.vmap(single, in_axes=(0, None, None, None)))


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


def release_inverse_mass(curvature, fallback):
    """Inverse mass for a block from its curvature: 1 / curvature where the
    curvature is positive, the fallback elsewhere."""
    curvature = np.asarray(curvature, dtype=np.float64)
    return np.where(curvature > 0, 1.0 / np.maximum(curvature, 1e-30), fallback)


# Exact refresh of the linear parameters (sky levels, point source fluxes)
#####################################################################
def make_linear_gibbs_fn(images, data, weight, broaden_fn, lin, denoise=None, extra_jitter=1e-6, per_chain_jj=False, noise=None):
    """
    Build the jitted, chain-vmapped Gibbs-type refresh of the coordinates
    that enter the model image linearly in their physical value: the per-image
    sky level (identity transform) and the point source fluxes (log transform
    in the unconstrained vector).

        gibbs(keys, x, t, jj, active) -> (x_new, accepted_fraction, c_mean, c_cov)

    `lin` is a dict of per-coordinate arrays (K,): idx (flat index in x),
    group (coordinates in one group have disjoint image support, e.g. the sky
    of every image, or source p's flux in every image), image (which image
    the coordinate belongs to), is_log (True for log-transformed values),
    prior_mean / prior_prec (Gaussian prior in the unconstrained coordinate,
    precision 0 where there is none), optionally prior_slope (a term slope x
    the unconstrained coordinate in the log prior: 1 for a log coordinate
    whose prior is flat in the physical value); plus pix_image (NHW,), the image index
    of every flattened data pixel, and n_images. The Metropolis-Hastings test
    is made per image (the conditional is block diagonal across images), and
    accepted_fraction is the fraction of images with a released coordinate
    whose refresh was accepted. `active` (K,) is 1 for coordinates that
    are currently free; the others stay put and act as part of the base.

    With everything else fixed, image = base + Phi c, so the likelihood is
    exactly Gaussian in the physical values c: precision A = Phi^T W Phi,
    mean c_hat = A^{-1} Phi^T W r with r the data minus the base and W the
    (broadened) inverse variance. Phi comes from one JVP per group (the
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
    1 must not set the scale: a ridge of 1e-6 x the mean diagonal was 3 to
    15% of the flux precisions with the sky frozen, which pulled the
    proposals that much toward zero. The proposal differs from the
    likelihood conditional by exp(-sum(jitter c^2) / 2), and the acceptance
    ratio carries the matching term, so the move stays exact. A Gaussian
    prior on an identity coordinate (a sky level) is conjugate and is part
    of the proposal; one on a log coordinate enters the acceptance ratio.
    c_mean and c_cov are the mean and covariance of that Gaussian proposal
    (the conditional of the physical values given the rest of the state
    under the likelihood and the sky prior, before the flux prior and the
    positivity constraint), not posterior moments. `denoise(x, t)` (Target.denoise) gives the scene the likelihood
    sees; the base image and the columns are rendered there. per_chain_jj:
    jj carries the chain axis (chains, data), for chains that read the data
    with different variances (tether_pt).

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
    """
    if noise is not None:
        n_floor, n_gain, n_vmin = (jnp.asarray(noise[k], data.dtype) for k in ("floor", "gain", "vmin"))
        valid = (weight > 0).astype(data.dtype)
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

    def columns(x_hat):
        """Phi (K, NHW): the image response per unit physical value, and c (K,)."""
        c = jnp.where(lin_is_log, jnp.exp(x_hat[lin_idx]), x_hat[lin_idx])
        dcdx = jnp.where(lin_is_log, c, 1.0)
        rows = []
        for g in range(n_groups):
            v = jnp.zeros_like(x_hat).at[lin_idx].add(jnp.where(group_of == g, 1.0, 0.0).astype(x_hat.dtype))
            rows.append(jax.jvp(images, (x_hat,), (v,))[1])
        J = jnp.stack(rows)  # (G, NHW), d image / d x along each group
        same_image = (pix_image[None, :] == lin_image[:, None]).astype(x_hat.dtype)
        phi = J[group_of] * same_image / dcdx[:, None]
        return phi, c

    def solve(phi_a, w, r, c, active):
        """The Gaussian of the linear coordinates under the weights w: the Cholesky factor of its precision, its
        mean and the ridge (see the docstring)."""
        pw = phi_a * w[None, :]
        A = pw @ phi_a.T
        support = jnp.diagonal(A)
        jitter = active * jnp.where(support > 0, extra_jitter * support, 1.0)
        conj = jnp.where(lin_is_log, 0.0, prior_prec) * active
        A = A + jnp.diag(1.0 - active + jitter + conj)
        b = pw @ r + (1.0 - active) * c + conj * prior_mean
        L = jnp.linalg.cholesky(A)
        return L, jax.scipy.linalg.cho_solve((L, True), b)

    def single_noise(key, x, t, jj, active):
        """The refresh under the noise model: a Metropolis-Hastings move per image whose proposal depends on the
        current state through the weights."""
        key_z, key_u = jax.random.split(key)
        x_hat = jax.lax.stop_gradient(denoise(x, t)) if denoise is not None else x
        phi, c = columns(x_hat)
        extra = broaden_fn(t) * jj
        phi_a = phi * active[:, None]
        img = images(x_hat)
        r = data - img + phi_a.T @ c  # data minus the base image
        var = jnp.maximum(n_floor + n_gain * jnp.maximum(img, 0.0), n_vmin) + extra
        L, c_mean = solve(phi_a, valid / var, r, c, active)
        c_cov = jax.scipy.linalg.cho_solve((L, True), jnp.eye(K, dtype=x.dtype))
        z = jax.random.normal(key_z, (K,), x.dtype) * active
        c_new = c_mean + jax.scipy.linalg.solve_triangular(L, z, trans=1, lower=True)
        x_lin = x[lin_idx]
        x_lin_new = jnp.where(lin_is_log, jnp.log(jnp.where(c_new > 0, c_new, 1.0)), c_new)
        x_lin_new = jnp.where(active > 0, x_lin_new, x_lin)
        # the proposed state's image, variances and its own Gaussian (the reverse proposal)
        img_new = img + phi_a.T @ (c_new - c)
        var_new = jnp.maximum(n_floor + n_gain * jnp.maximum(img_new, 0.0), n_vmin) + extra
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
        return x_out, frac, c_mean, c_cov

    def single(key, x, t, jj, active):
        key_z, key_u = jax.random.split(key)
        # the linear coordinates are not scene coordinates, so x_hat differs from x only on the scene
        x_hat = jax.lax.stop_gradient(denoise(x, t)) if denoise is not None else x
        phi, c = columns(x_hat)
        w = weight / (1.0 + broaden_fn(t) * jj * weight)  # 1 / (var + extra_var); masked pixels stay 0
        phi_a = phi * active[:, None]
        r = data - images(x_hat) + phi_a.T @ c  # data minus the base image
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
        # fraction of the images with a released coordinate whose refresh was accepted
        frac = jnp.sum(accept_image) / jnp.maximum(jnp.sum(n_active > 0), 1.0)
        return x_out, frac, c_mean, c_cov

    return jax.jit(jax.vmap(single if noise is None else single_noise, in_axes=(0, 0, None, 0 if per_chain_jj else None, None)))
