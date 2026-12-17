"""The Rubin wrapper's parts that need no Rubin software: the PSF basis that ships with the package, the choice of
epochs, the local WCS, the cutout file and the inputs handed to Novamac."""

import numpy as np
import pytest

from novamac import Novamac
from novamac.psf import basis_psf_images
from novamac.rubin import (
    RUBIN_PSF_PRIOR_WIDTH,
    load_rubin_cutouts,
    local_wcs,
    rubin_inputs,
    rubin_psf_basis,
    sample_rubin_lightcurve,
    save_rubin_cutouts,
    select_epochs,
)


def make_cutouts(n=8, size=17, seed=0):
    """A dict like collect_rubin_cutouts returns, of noise images with PSFs drawn from the Rubin basis."""
    rng = np.random.default_rng(seed)
    basis = rubin_psf_basis()
    coef = rng.normal(0, 1e-3, (n, len(basis["modes"])))
    angle = rng.uniform(0, 2 * np.pi, n)
    rot = np.stack([np.stack([np.cos(angle), -np.sin(angle)], -1), np.stack([np.sin(angle), np.cos(angle)], -1)], -2)
    mask = np.zeros((n, size, size), bool)
    mask[1, 2:4, 5:7] = True
    variance = np.full((n, size, size), 100.0)
    return dict(
        data=rng.normal(0, 10.0, (n, size, size)), variance=np.where(mask, np.inf, variance), mask=mask,
        psf=np.pad(basis_psf_images(basis, coef), ((0, 0), (1, 1), (1, 1))), crpix=size // 2 + rng.uniform(-0.5, 0.5, (n, 2)),
        CD=0.2 * rot, mjd=60000.0 + 5.0 * np.arange(n), visit=np.arange(n), detector=np.arange(n) % 3,
        psf_fwhm=np.linspace(0.7, 1.4, n)[::-1].copy(), mag_lim=np.linspace(23.5, 24.5, n), sky_level=np.full(n, 500.0), ra=150.0, dec=2.0, band="r",
    ), coef  # fmt: skip


def test_rubin_psf_basis_ships_with_the_package():
    basis = rubin_psf_basis()
    assert basis["mean"].shape == (25, 25) and basis["modes"].shape == (40, 25, 25)
    assert rubin_psf_basis(5)["modes"].shape == (5, 25, 25)
    assert abs(basis["mean"].sum() - 1) < 1e-12


def test_select_epochs():
    mjd = np.array([10.0, 30.0, 20.0, 40.0, 50.0, 60.0])
    fwhm = np.array([1.0, 0.9, 0.8, 0.7, 1.2, 0.6])
    index, is_template = select_epochs(mjd, (25, 45))
    assert list(index) == [0, 2, 1, 3, 4, 5] and list(is_template) == [True, True, False, False, True, True]  # in time order
    index, is_template = select_epochs(mjd, (25, 45), psf_fwhm=fwhm, max_templates=2)  # the two sharpest templates
    assert list(index) == [2, 1, 3, 5] and list(is_template) == [True, False, False, True]
    # with the depth too, by the worse of the two ranks. The templates are epochs 0, 2, 4, 5 with seeing ranks 2, 1, 3, 0
    # and depth ranks 2, 1, 0, 3: the deepest (4) has the worst seeing and the sharpest (5) is the shallowest, so
    # neither is among the best two (the sum of the ranks would keep 2 and 4)
    depth = np.array([24.0, 24.0, 24.4, 24.0, 24.5, 23.0])
    index, _ = select_epochs(mjd, (25, 45), psf_fwhm=fwhm, mag_lim=depth, max_templates=2)
    assert list(index) == [0, 2, 1, 3]
    index, _ = select_epochs(mjd, (25, 45), psf_fwhm=fwhm, mag_lim=depth, max_templates=3)  # 4 and 5 tie: the earlier epoch
    assert list(index) == [0, 2, 1, 3, 4]
    index, _ = select_epochs(mjd, (25, 45), mag_lim=depth, max_templates=2)  # the two deepest
    assert list(index) == [2, 1, 3, 4]
    index, _ = select_epochs(mjd, (25, 45), max_templates=2)  # neither: the first two in time
    assert list(index) == [0, 2, 1, 3]
    index, is_template = select_epochs(mjd, (25, 45), templates=(0, 15))  # a template window: the rest is dropped
    assert list(index) == [0, 1, 3] and list(is_template) == [True, False, False]
    index, is_template = select_epochs(mjd, (25, 45), templates=None)
    assert list(index) == [1, 3] and not is_template.any()
    for bad in ((45, 25), (25, 25)):
        with pytest.raises(ValueError, match="time_window"):
            select_epochs(mjd, bad)
    with pytest.raises(ValueError, match="overlap"):
        select_epochs(mjd, (25, 45), templates=(40, 70))
    with pytest.raises(ValueError, match="outside"):
        select_epochs(mjd, (25, 45), templates="before")


def test_local_wcs_of_a_rotated_tangent_plane():
    """A tangent-plane image rotated by 30 degrees with 0.2 arcsec pixels and east to the left."""
    ra0, dec0, scale, a = 150.0, -40.0, 0.2 / 3600, np.radians(30.0)
    true = scale * 3600 * np.array([[-np.cos(a), np.sin(a)], [np.sin(a), np.cos(a)]])

    def pixel_to_sky(x, y):
        east, north = np.radians((true / 3600) @ np.stack([x - 100.0, y - 200.0]))
        rho, c = np.hypot(east, north), np.arctan(np.hypot(east, north))
        d0 = np.radians(dec0)
        dec = np.arcsin(np.cos(c) * np.sin(d0) + north * np.sin(c) * np.cos(d0) / np.where(rho > 0, rho, 1))
        ra = ra0 + np.degrees(np.arctan2(east * np.sin(c), rho * np.cos(d0) * np.cos(c) - north * np.sin(d0) * np.sin(c)))
        return ra, np.degrees(dec)

    assert np.allclose(local_wcs(pixel_to_sky, 100.0, 200.0, ra0, dec0), true, atol=1e-9)


def test_cutout_file_roundtrip(tmp_path):
    cutouts, _ = make_cutouts()
    back = load_rubin_cutouts(save_rubin_cutouts(tmp_path / "c.h5", cutouts))
    assert set(back) == set(cutouts)
    for k, v in cutouts.items():
        assert np.array_equal(back[k], v), k
    assert back["mask"].dtype == bool


def test_rubin_inputs_build_a_novamac(prior_dir, tmp_path):
    cutouts, coef = make_cutouts()
    inputs = rubin_inputs(cutouts, (60012.0, 60027.0), max_templates=3)
    assert list(inputs["mjd"]) == [60010.0, 60015.0, 60020.0, 60025.0, 60030.0, 60035.0]  # 3 transient epochs, 3 sharpest templates
    assert list(inputs["is_template"]) == [True, False, False, False, True, True]
    assert inputs["prior_widths"] == {"psf_basis": RUBIN_PSF_PRIOR_WIDTH}
    assert np.allclose(inputs["sky_err"], 0.01 * 500.0 / 0.04)  # 1% of the sky level, per arcsec^2
    assert np.allclose(inputs["crval"], [150.0, 2.0]) and not inputs["crtan"].any()
    with pytest.raises(ValueError, match="time window"):
        rubin_inputs(cutouts, (10.0, 20.0))
    assert np.isclose(inputs["scene_pixel_scale"], 0.2 / 3)  # three scene pixels per data pixel
    nm = Novamac(prior=prior_dir, out_dir=tmp_path, verbose=False, **{**inputs, "scene_pixel_scale": 0.2})
    assert nm.psf_coef.shape == (6, 40)
    assert np.allclose(nm.psf_coef, coef[[2, 3, 4, 5, 6, 7]], atol=1e-6)  # the PSF models projected onto the basis
    with pytest.raises(ValueError, match="exactly one"):
        sample_rubin_lightcurve(150.0, 2.0, "r", (60012.0, 60027.0), prior=prior_dir)
    with pytest.raises(ValueError, match="not this position"):
        sample_rubin_lightcurve(150.0, 2.1, "r", (60012.0, 60027.0), prior=prior_dir, cutouts=cutouts, out_dir=tmp_path)
