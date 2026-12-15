"""Moffat parameters from PSF images, Novamac taking PSF images directly, and the basis PSF."""

import astrophot as ap
import numpy as np
import pytest

from novamac import Novamac, fit_moffat_psf, fit_moffat_psfs
from novamac.testing import make_psf_basis, make_synthetic_inputs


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


def test_ps_upsample_places_the_point_source_more_accurately():
    """A point source is placed by interpolating the PSF image, which
    flattens its peak. ps_upsample renders that image finer for the point
    source alone: the source approaches the pixel-integrated Moffat, with the
    same parameters and the same scene render."""
    from novamac import build_likelihood

    N, size, P = 2, 15, 9
    n, Rd, q, PA = 3.0, 1.5, 0.9, 0.4  # FWHM 3.1 px
    center = np.array([[0.31, -0.17]])  # data pixels are 1 arcsec: 0.31 px right, 0.17 px down of the central pixel
    r, c = np.mgrid[:size, :size]
    scene = 5.0 * np.exp(-np.hypot(c - 7.0, r - 7.0) / 2.0)

    def render(ps_upsample, flux):
        m = build_likelihood(
            band="g", psf_upsample=1, ps_upsample=ps_upsample, Hp=P, Wp=P, pix_scale=1.0, data=np.zeros((N, size, size)),
            weight=np.ones((N, size, size)), mask=np.zeros((N, size, size), bool), is_template=np.zeros(N, bool),
            crpix=np.full((N, 2), (size - 1) / 2), crtan=np.zeros((N, 2)), crval=np.zeros(2), CD=np.stack([np.eye(2)] * N),
            psf_n=np.full(N, n), psf_Rd=np.full(N, Rd), psf_q=np.full(N, q), psf_PA=np.full(N, PA), ps_center0=center,
            ps_flux0=np.full((1, N), flux), sky_I0=np.zeros(N), pix_init=scene, var=None, zp=22.5,
        )  # fmt: skip
        m.models.ps_batch_model_0.model.flux.allflux.value = np.full(N, flux)
        return np.asarray(m().flatten("data")).reshape(N, size, size)[0], sorted(p.name for p in m.dynamic_params)

    # the Moffat integrated over each pixel on a fine midpoint grid, cut off at the PSF stamp and of unit sum over it
    s = 41
    off = (np.arange(size * s) + 0.5) / s - 0.5
    dc, dr = np.meshgrid(off - (size - 1) / 2 - center[0, 0], off - (size - 1) / 2 - center[0, 1])
    u, v = dc * np.sin(PA) - dr * np.cos(PA), dc * np.cos(PA) + dr * np.sin(PA)
    fine = (1 + (u**2 + (v / q) ** 2) / Rd**2) ** -n * ((np.abs(dc) <= P / 2) & (np.abs(dr) <= P / 2))
    exact = fine.reshape(size, s, size, s).sum(axis=(1, 3))
    exact /= exact.sum()

    host, names = render(None, 1e-9)
    error = {}
    for up in (None, 1, 5, 15):
        image, names_up = render(up, 1e3)
        assert names_up == names  # the finer PSF image shares the PSF parameters
        point = (image - host) / 1e3
        core = exact > 0.05 * exact.max()
        error[up] = np.abs(point - exact)[core].max() / exact.max()
    assert error[None] == error[1]  # the default is the scene's resolution
    assert error[1] > 0.01  # at the data resolution the peak is visibly flattened
    assert error[5] < 0.3 * error[1] and error[15] < 0.3 * error[5]
    assert error[15] < 4e-3


def fourier_shift(image, dx, dy, pad=8):
    """The image interpolated (band limited) for a source moved by (dx, dy) pixels."""
    g = np.pad(image, pad)
    fy, fx = np.fft.fftfreq(g.shape[0])[:, None], np.fft.fftfreq(g.shape[1])[None, :]
    return np.fft.ifft2(np.fft.fft2(g) * np.exp(-2j * np.pi * (fy * dy + fx * dx))).real[pad:-pad, pad:-pad]


def test_fine_psf_images_sum_back_to_the_given_image():
    """The fine images AstroPhot renders with: summing upsample x upsample
    fine pixels returns the effective PSF it was made from (the mean and
    every mode: the conversion is linear), also for a source a fine pixel off
    the pixel centre, through AstroPhot's own convolution and binning. Plain
    interpolation to the fine grid, summed the same way, is a pixel broader."""
    import jax.numpy as jnp
    from astrophot.models import func
    from novamac import basis_psf_images, fine_psf_images

    basis = make_psf_basis(size=15, fwhm=4.0)
    stack = np.concatenate([basis["mean"][None], basis["modes"]])
    n = stack.shape[-1]
    assert np.array_equal(fine_psf_images(stack, 1), stack)
    for bad in (2, 0):
        with pytest.raises(ValueError, match="odd"):
            fine_psf_images(stack, bad)
    for u in (3, 5):
        fine = fine_psf_images(stack, u)
        assert fine.shape == (len(stack), n * u, n * u)
        assert np.abs(fine.reshape(len(stack), n, u, n, u).sum(axis=(2, 4)) - stack).max() < 1e-12
    # the scene's path: one lit fine pixel, convolved with the fine PSF and summed into data pixels
    u, size = 3, 21
    psf = basis_psf_images(basis, [0.02, -0.01, 0.015])
    fine = fine_psf_images(psf, u)
    pad, lo = fine.shape[0] // 2, (size - n) // 2
    inner = (slice(lo + 2, lo + n - 2), slice(lo + 2, lo + n - 2))  # the stamp's edge moves with the source
    for ox, oy in ((0, 0), (1, 0), (-1, 1)):
        lit = np.zeros((size * u + 2 * pad, size * u + 2 * pad))
        lit[pad + (size * u) // 2 + oy, pad + (size * u) // 2 + ox] = 1.0
        z = func.convolve(jnp.asarray(lit), jnp.asarray(fine))
        z = np.asarray(func.downsample(z[pad : z.shape[0] - pad, pad : z.shape[1] - pad], u), dtype=float)
        expected = np.zeros((size, size))
        expected[lo : lo + n, lo : lo + n] = fourier_shift(psf, ox / u, oy / u)
        assert np.abs(z - expected)[inner].max() < 1e-5 * psf.max()
    plain = np.stack([[fourier_shift(psf, -(a - 1) / u, -(b - 1) / u) for a in range(u)] for b in range(u)])  # (b, a, n, n)
    plain = plain.transpose(2, 0, 3, 1).reshape(n * u, n * u) / u**2
    assert np.abs(plain.reshape(n, u, n, u).sum(axis=(1, 3)) - psf).max() > 5e-3 * psf.max()


def test_psf_basis_loading_and_projection(tmp_path):
    from novamac import basis_psf_images, load_psf_basis, project_psf

    made = make_psf_basis()
    np.savez(tmp_path / "basis.npz", mean=3.0 * made["mean"], modes=made["modes"], other=np.zeros(2))
    basis = load_psf_basis(tmp_path / "basis.npz")
    assert set(basis) == {"mean", "modes"} and basis["mean"].sum() == pytest.approx(1.0) and basis["modes"].shape == (3, 9, 9)
    assert load_psf_basis(made, n_modes=2)["modes"].shape == (2, 9, 9)
    with pytest.raises(ValueError, match="orthonormal"):
        load_psf_basis({"mean": made["mean"], "modes": 2.0 * made["modes"]})
    with pytest.raises(ValueError, match="zero sum"):
        load_psf_basis({"mean": made["mean"], "modes": (made["mean"] / np.sqrt(np.sum(made["mean"] ** 2)))[None]})
    coef = np.array([[0.02, -0.01, 0.005], [0.0, 0.0, 0.0]])
    images = basis_psf_images(basis, coef)
    assert images.shape == (2, 9, 9) and np.allclose(images.sum(axis=(1, 2)), 1.0)
    assert np.allclose(project_psf(7.0 * images, basis), coef, atol=1e-12)  # any normalisation
    assert np.allclose(project_psf([np.pad(im, 2) for im in images], basis), coef, atol=1e-12)  # a larger stamp is cropped


def test_basis_psf_in_the_model(prior_dir, tmp_path):
    """Novamac with psf_basis: the supplied PSF images are projected onto
    the basis, the model's PSF is the basis PSF with those coefficients
    (sampled, one group per mode), the render returns the effective PSF, the
    prior is the Gaussian about the projection with one width per mode, and
    the masses read those widths."""
    import caskade as ck
    import jax
    import jax.numpy as jnp
    from conftest import FAST_SETTINGS
    from novamac import basis_psf_images, build_likelihood
    from novamac._backend import DTYPE
    from novamac.hmc import flat_index, make_log_parts
    from novamac.sampler import parameter_blocks

    basis = make_psf_basis()
    inputs, truth = make_synthetic_inputs(n_template=2, n_sn=2, psf_basis=basis)  # four epochs: each setup Moffat fit takes seconds
    N, K = truth["psf_coef"].shape
    widths = np.array([0.02, 0.01, 0.005])
    settings = dict(FAST_SETTINGS, prior_widths={"wcs": None, "psf_basis": widths})
    with pytest.raises(ValueError, match="psf_basis"):
        Novamac(prior=prior_dir, out_dir=tmp_path / "none", **FAST_SETTINGS, **inputs)  # no width given
    nm = Novamac(prior=prior_dir, out_dir=tmp_path / "out", name="syn_basis", **settings, **inputs)
    assert nm.psf_shape == (9, 9) and np.allclose(nm.psf_coef, truth["psf_coef"], atol=1e-10)
    assert nm.psf_n.shape == (N,) and np.all(nm.psf_Rd > 0)  # the Moffat of the setup
    model = nm.build_model()
    assert model.meta.psf_kind == "basis"
    coef = model.models.pixelated_batch_model.model.psf.weights.coef
    index = [(i, tuple(ix)) for i, (p, ix) in enumerate(flat_index(model)) if p is coef]
    assert [ix for _, ix in index] == [(n, k) for n in range(N) for k in range(K)]
    psf_block = {b.name: b for b in parameter_blocks(model, nm.release_t)}["psf"]
    assert len(psf_block.groups) == K and all(len(g) == N for g in psf_block.groups)
    assert sorted(np.concatenate(psf_block.groups)) == [i for i, _ in index]

    with ck.ValidContext(model):
        x0, group1 = model.get_values()
    x, group1 = jnp.asarray(x0, DTYPE), jnp.asarray(group1, DTYPE)
    log_lik, log_prior = make_log_parts(model, group1)[:2]
    assert np.all(np.isfinite(np.asarray(jax.grad(log_lik)(x, jnp.zeros(())))))
    lp0 = float(log_prior(x, 0.0))
    for (i, (n, k)), step in zip(index[:: N + 1], (0.01, -0.004, 0.002)):
        assert float(log_prior(x.at[i].add(step), 0.0)) - lp0 == pytest.approx(-0.5 * (step / widths[k]) ** 2, rel=2e-2, abs=2e-2)

    # the render: a point source on a pixel centre is the effective PSF of each image (finer for the point source: closer)
    size, c = 21, 10.0

    def render(ps_upsample):
        m = build_likelihood(
            band="g", psf_upsample=3, ps_upsample=ps_upsample, Hp=9, Wp=9, pix_scale=1.0, data=np.zeros((N, size, size)),
            weight=np.ones((N, size, size)), mask=np.zeros((N, size, size), bool), is_template=np.zeros(N, bool),
            crpix=np.full((N, 2), c), crtan=np.zeros((N, 2)), crval=np.zeros(2), CD=np.stack([np.eye(2)] * N),
            psf_n=None, psf_Rd=None, psf_q=None, psf_PA=None, psf_basis=basis, psf_coef=truth["psf_coef"],
            ps_center0=np.zeros((1, 2)), ps_flux0=np.full((1, N), 1e3), sky_I0=np.zeros(N), pix_init=np.full((16, 16), 1e-12), var=None, zp=22.5,
        )  # fmt: skip
        return np.asarray(m().flatten("data")).reshape(N, size, size)[:, 6:15, 6:15] / 1e3

    native = basis_psf_images(basis, truth["psf_coef"])
    error = {up: np.abs(render(up) - native).max() / native.max() for up in (None, 9)}
    assert error[None] < 0.03 and error[9] < 0.3 * error[None] and error[9] < 4e-3
