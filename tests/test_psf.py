"""Moffat parameters from PSF images, and Novamac taking PSF images directly."""

import astrophot as ap
import numpy as np
import pytest

from novamac import Novamac, fit_moffat_psf, fit_moffat_psfs
from novamac.testing import make_synthetic_inputs


def render_moffat(n, Rd, q, PA, size=31, upsample=1):
    target = ap.PSFImage(data=np.zeros((size * upsample, size * upsample)), upsample=upsample)
    model = ap.Model(name="truth", model_type="moffat ellipse psf model", target=target, n=n, Rd=Rd, q=q, PA=PA)
    return np.asarray(model().data)


def test_fit_moffat_psf_recovers_the_parameters():
    truth = dict(n=2.5, Rd=2.0, q=0.8, PA=0.7)
    img = render_moffat(**truth)
    rng = np.random.default_rng(0)
    noisy = img + rng.normal(0, 1e-4 * img.max(), img.shape)
    fit = fit_moffat_psf(noisy)
    assert abs(fit["n"] / truth["n"] - 1) < 0.05
    assert abs(fit["Rd"] / truth["Rd"] - 1) < 0.05
    assert abs(fit["q"] - truth["q"]) < 0.03
    assert min(abs(fit["PA"] - truth["PA"]), np.pi - abs(fit["PA"] - truth["PA"])) < 0.05
    assert fit["fwhm"] > 0 and np.isfinite(fit["chi2"])
    assert fit["residual"].shape == img.shape and np.abs(fit["residual"]).max() < 0.02 * img.max()


def test_fit_moffat_psf_circular_and_upsampled():
    img = render_moffat(n=3.0, Rd=1.5, q=1.0, PA=0.0, size=21, upsample=3)  # 63 px: PSF images must be odd
    fit = fit_moffat_psf(img, upsample=3, ellipse=False)
    assert abs(fit["Rd"] / 1.5 - 1) < 0.05 and abs(fit["n"] / 3.0 - 1) < 0.05
    assert fit["q"] == 1.0 and fit["PA"] == 0.0


def test_novamac_takes_psf_images(prior_dir, tmp_path):
    inputs, _ = make_synthetic_inputs(size=16, n_template=2, n_sn=1)  # three epochs: each PSF fit takes seconds
    psf_images = np.stack([render_moffat(inputs["psf_n"][i], inputs["psf_Rd"][i], inputs["psf_q"][i], inputs["psf_PA"][i], size=9)
                           for i in range(len(inputs["data"]))])  # fmt: skip
    fitted = fit_moffat_psfs(psf_images[:2])  # the batch helper's arrays (Novamac below fits every epoch itself)
    assert fitted["psf_Rd"].shape == (2,) and np.allclose(fitted["psf_Rd"], inputs["psf_Rd"][:2], rtol=0.1)
    kwargs = {k: v for k, v in inputs.items() if not k.startswith("psf_")}
    nm = Novamac(prior=prior_dir, out_dir=tmp_path, verbose=False, psf_images=psf_images, psf_upsample=1, **kwargs)
    assert nm.psf_shape == (9, 9)
    assert np.allclose(nm.psf_Rd, inputs["psf_Rd"], rtol=0.1) and np.allclose(nm.psf_n, inputs["psf_n"], rtol=0.1)
    nm.build_model()


def test_moffat_shape_round_trip_and_area_preserving_size():
    """moffat_to_shape / shape_to_moffat are inverses (PA modulo pi, any PA
    at q = 1), and the size they define is the FWHM of the circular Moffat
    with the same area: Rd sqrt(q) is what stays fixed under the ellipticity."""
    from novamac import moffat_to_shape, shape_to_moffat

    rng = np.random.default_rng(0)
    n, Rd, q, PA = rng.uniform(2, 5, 50), rng.uniform(0.8, 3, 50), rng.uniform(0.5, 1, 50), rng.uniform(0, np.pi, 50)
    q[:3], PA[:3] = 1.0, [0.0, 1.0, 3.0]  # round: PA is not defined, it comes back as 0
    fwhm, e1, e2 = moffat_to_shape(n, Rd, q, PA)
    assert np.allclose(np.hypot(e1, e2), (1 - q) / (1 + q)) and np.all(e1[:3] == 0) and np.allclose(e2[:3], 0, atol=1e-15)
    assert np.allclose(fwhm, 2 * Rd * np.sqrt(q) * np.sqrt(2 ** (1 / n) - 1))
    Rd2, q2, PA2 = shape_to_moffat(n, fwhm, e1, e2)
    assert np.allclose(Rd2, Rd) and np.allclose(q2, q)
    assert np.allclose(PA2[3:], PA[3:]) and np.all((PA2 >= 0) & (PA2 < np.pi))
    Rd0, q0, PA0 = shape_to_moffat(3.0, 2.0, 0.0, 0.0)
    assert q0 == 1.0 and PA0 == 0.0 and np.isclose(Rd0, 2.0 / (2 * np.sqrt(2 ** (1 / 3.0) - 1)))


def test_psf_is_sampled_in_n_fwhm_e1_e2(prior_dir, tmp_path):
    """The model's Moffat Rd, q, PA are functions of the sampled (n, fwhm,
    e1, e2): they start at the values given, a round PSF (q = 1) has finite
    gradients, crossing it in e1 is smooth for prior and likelihood, and the
    prior is the Gaussian in n, ln fwhm, e1 and e2."""
    import caskade as ck
    import jax
    import jax.numpy as jnp
    from conftest import FAST_SETTINGS
    from novamac._backend import DTYPE
    from novamac.hmc import block_indices, flat_index, make_log_parts

    inputs, _ = make_synthetic_inputs()
    N = len(inputs["psf_q"])
    inputs["psf_q"], inputs["psf_PA"] = np.linspace(0.85, 1.0, N), np.linspace(0.0, 3.0, N)  # the last image is round
    nm = Novamac(prior=prior_dir, out_dir=tmp_path / "out", name="syn_psf", **FAST_SETTINGS, **inputs)
    model = nm.build_model()
    psf = model.models.pixelated_batch_model.model.psf
    sampled = {p.name for p, _ in flat_index(model)}
    assert {"n", "fwhm", "e1", "e2"} <= sampled and not {"Rd", "q", "PA"} & sampled
    assert np.allclose(np.asarray(psf.q.value), inputs["psf_q"], atol=1e-6) and np.allclose(np.asarray(psf.Rd.value), inputs["psf_Rd"], rtol=1e-5)
    assert np.allclose(np.asarray(psf.PA.value)[:-1], inputs["psf_PA"][:-1], atol=1e-5)
    with ck.ValidContext(model):
        x0, group1 = model.get_values()
    x, group1 = jnp.asarray(x0, DTYPE), jnp.asarray(group1, DTYPE)
    log_lik, log_prior = make_log_parts(model, group1)[:2]
    ev = jnp.zeros(())
    grad = np.asarray(jax.grad(log_lik)(x, ev))
    assert np.all(np.isfinite(grad))
    i_n, i_f, i_e1, i_e2 = (block_indices(model, [p]) for p in (psf.n, psf.Rd.fwhm, psf.q.e1, psf.q.e2))
    # smooth across the round PSF: the likelihood's change is odd in a small step, with no kink or wall
    up, down = (float(log_lik(x.at[i_e1[-1]].add(s), ev)) - float(log_lik(x, ev)) for s in (2e-3, -2e-3))
    assert abs(up + down) < 0.1 * abs(up - down) + 1e-3
    # the prior: Gaussian in n, ln fwhm (the sampled coordinate) and each ellipticity component
    w = model.meta.prior_widths
    lp0 = float(log_prior(x, 0.0))
    for idx, step, width in ((i_n, 0.1, w["psf_n"]), (i_f, 0.03, w["psf_fwhm"]), (i_e1, 0.02, w["psf_e"]), (i_e2, -0.015, w["psf_e"])):
        for j in (0, N - 1):
            assert float(log_prior(x.at[idx[j]].add(step), 0.0)) - lp0 == pytest.approx(-0.5 * (step / width) ** 2, rel=2e-2, abs=2e-2)
