"""The fallback Gaussian-field prior (novamac.grf_prior): its spectrum on a
grid, the closed-form energy, score and denoiser, the free mean level, and
its use by Novamac with and without an explicit prior."""

import jax
import jax.numpy as jnp
import numpy as np

from novamac import Novamac, grf_prior
from novamac.build_prior import host_log_prob_pair
from novamac.grf_prior import GRF_AMPLITUDE, grf_power

from conftest import FAST_SETTINGS as FAST


def test_spectrum_is_fixed_on_the_sky():
    power = grf_power(128, 0.1)
    assert power[0, 0] == 0 and np.all(power.ravel()[1:] > 0)
    # one cycle per 12.8 arcsec: amplitude * kappa^-4 / pixel area
    assert np.isclose(power[0, 1], GRF_AMPLITUDE * 12.8**4 / 0.1**2) and np.isclose(power[0, 1], power[1, 0])
    assert np.isclose(power[1, 1], power[0, 1] / 4) and np.isclose(power[0, 2], power[0, 1] / 16)
    # the same mode of the same field on a coarser grid: equal power per unit area of sky
    assert np.isclose(grf_power(64, 0.2)[0, 1] * 0.2**2, power[0, 1] * 0.1**2)
    prior = grf_prior(size=128, pixel_scale=0.1)
    assert prior.transform is None and prior.size == 128 and prior.config["pixel_scale"] == 0.1
    assert np.isclose(prior.config["sde"]["data_std"], np.sqrt(power.mean())) and abs(prior.config["sde"]["data_std"] - 1.72) < 0.01
    # the scale of the field grows with the side of the scene
    assert np.isclose(grf_prior(size=64, pixel_scale=0.1).config["sde"]["data_std"], prior.config["sde"]["data_std"] / 2, rtol=0.02)


def test_energy_score_denoiser_and_free_mean():
    prior = grf_prior(size=16, pixel_scale=0.25, softening=1.0)
    x = jnp.asarray(np.random.default_rng(0).normal(size=(16, 16)), jnp.float32)
    for sigma in (0.05, 0.7, 30.0):
        energy = lambda a: prior.energy(a, sigma)  # noqa: E731
        score = np.asarray(prior.score(x, sigma))
        assert np.allclose(score, -np.asarray(jax.grad(energy)(x)), rtol=2e-3, atol=2e-5 * np.abs(score).max())
        # the mean level is free: no energy and no force
        assert np.isclose(float(energy(x + 3.0)), float(energy(x)), rtol=1e-4) and abs(score.sum()) < 1e-3 * np.abs(score).sum()
        hi, lo = host_log_prob_pair(prior, x, sigma, 0.1)
        assert np.isclose(float(hi) + float(lo), float(prior.log_prob(x, sigma, 0.1)), rtol=1e-5)
        # the denoiser is the Wiener filter: a single mode comes back scaled by P / (P + sigma^2)
        row = np.arange(16)
        mode = jnp.asarray(np.cos(2 * np.pi * 3 * row / 16)[None, :] * np.ones((16, 1)), jnp.float32)
        p = float(prior.model.power[0, 3])
        denoised = np.asarray(mode + sigma**2 * prior.score(mode, sigma))
        assert np.allclose(denoised, p / (p + sigma**2) * np.asarray(mode), atol=1e-4)


def test_default_prior_is_the_field(synthetic, tmp_path):
    """Without a prior: 128 x 128 scene pixels of half the data's pixel, and a
    softening for the initial scene taken from the data's noise."""
    inputs, _ = synthetic
    free = {k: v for k, v in inputs.items() if k != "scene_pixel_scale"}
    nm = Novamac(out_dir=tmp_path, name="default", **free, **FAST)
    assert nm.prior.architecture == "grf" and nm.scene_shape == (128, 128)
    assert np.isclose(nm.scene_pixel_scale, nm.data_pixel_scale / 2) and np.isclose(nm.prior_pixel_scale, nm.scene_pixel_scale)
    n_templates = int(np.sum(inputs["is_template"]))
    noise = np.sqrt(np.median(1.0 / inputs["weight"]) / n_templates) / nm.data_pixel_scale**2
    assert np.isclose(nm.prior.transform.softening, noise / nm.scene_scale0)
    assert nm.prior.config["transform"]["softening"] == nm.prior.transform.softening
    # with a scene pixel given, the field is built on it
    coarse = Novamac(out_dir=tmp_path, name="coarse", **inputs, **FAST)
    assert np.isclose(coarse.prior_pixel_scale, nm.data_pixel_scale) and coarse.prior.config["sde"]["data_std"] > nm.prior.config["sde"]["data_std"]


def test_run_with_the_field(synthetic, tmp_path):
    """A tiny run on a 16 x 16 field with the schedule of the test settings."""
    inputs, _ = synthetic
    prior = grf_prior(size=16, pixel_scale=0.2628, sigma_min=0.01, sigma_max=10.0)
    nm = Novamac(prior=prior, out_dir=tmp_path, name="grf", variance_model="plane", **inputs, **FAST)
    assert nm.prior.transform.softening > 0
    trace = nm.sample()
    tether, total = int(trace["anneal_steps"]), int(trace["steps_done"])
    assert 3 * 2 * 8 <= tether <= 3 * 48 and total == tether + FAST["hold_steps"]
    for k in ("loglik", "logdensity", "logprior", "accept_prob"):
        assert len(trace[k]) == total and np.all(np.isfinite(trace[k])), k
    assert np.all(np.isfinite(trace["logtie"][:tether])) and np.all(np.isfinite(trace["cond_mean"]))
    assert nm.likelihood_fluxes()["mean"].shape == (1, nm.n_images)
