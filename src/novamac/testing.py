"""
Synthetic inputs for tests and for trying the package without data: a
random (untrained) host prior checkpoint in novamac's format, and a set of
cutouts generated with novamac's own forward model so that the data are
model-consistent. The prior's samples mean nothing; it exercises the code
paths (energy, score, Hessian-vector products, sampling, offset calibration) only.

    from novamac.testing import make_random_prior, make_synthetic_inputs
    prior_dir = make_random_prior("/tmp/prior")
    inputs, truth = make_synthetic_inputs()
    nm = Novamac(prior=prior_dir, out_dir="/tmp/out", **inputs)
"""

import json
from pathlib import Path

import equinox as eqx
import jax
import numpy as np

from .build_likelihood import build_likelihood
from .psf import basis_psf_images
from .host_prior._net import NCSNppEnergy
from .host_prior._prior import LogFluxTransform
from .host_prior._support import NCSNppConfig


def make_random_prior(directory, size=16, nf=8, softening=10.0, sigma_min=0.01, sigma_max=10.0, data_std=1.0, seed=0):
    """Write a random ncsnpp_energy ("dae") checkpoint on a size x size grid
    to `directory` (config.json, model.eqx, ema.eqx, state.json) and return
    the directory."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architecture": "ncsnpp_energy",
        "sde": {"sigma_min": sigma_min, "sigma_max": sigma_max, "data_mean": 0.0, "data_std": data_std},
        "transform": {"softening": softening},
        "patch": {"out_size": size, "pool_factor": 1},
        "ncsnpp": {"in_channels": 1, "nf": nf, "ch_mult": [1, 2], "num_blocks": 1, "attention": False, "energy_form": "dae"},
    }
    (d / "config.json").write_text(json.dumps(cfg, indent=1))
    net_cfg = NCSNppConfig.from_dict(cfg["ncsnpp"])
    net_cfg.check()
    transform = LogFluxTransform(softening=softening)
    model = NCSNppEnergy(
        net_cfg, sigma_min=sigma_min, sigma_max=sigma_max, data_std=data_std, input_offset=transform.sky_level,
        key=jax.random.key(seed),
    )  # fmt: skip
    eqx.tree_serialise_leaves(d / "model.eqx", model)
    eqx.tree_serialise_leaves(d / "ema.eqx", model)
    (d / "state.json").write_text(json.dumps({"step": 0}))
    return d


def make_psf_basis(size=9, fwhm=2.6, n=3.0):
    """A small PSF basis for tests, {"mean": (size, size), "modes": (3, size,
    size)} as psf.load_psf_basis takes it: the mean is a round Moffat
    (index n, `fwhm` in pixels) sampled at the pixel centres with unit sum;
    the modes are its changes with the size and with the two ellipticity
    components (finite differences), made orthonormal."""
    y, x = np.mgrid[:size, :size] - size // 2
    Rd = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / n) - 1.0))

    def moffat(scale=1.0, e1=0.0, e2=0.0):
        r2 = (x**2 * (1 - e1) + y**2 * (1 + e1) - 2 * e2 * x * y) / (Rd * scale) ** 2
        img = (1.0 + r2) ** -n
        return img / img.sum()

    mean = moffat()
    modes = []
    for change in (moffat(scale=1.05) - mean, moffat(e1=0.05) - mean, moffat(e2=0.05) - mean):
        for m in modes:
            change = change - np.sum(change * m) * m
        modes.append(change / np.sqrt(np.sum(change**2)))
    return {"mean": mean, "modes": np.array(modes)}


def make_synthetic_inputs(size=16, pix_scale=0.2628, n_template=5, n_sn=3, seed=0, zeropoint=27.5, noise=0.5,
                          residual_sky=0.3, fluxes=(150.0, 400.0, 80.0), ps_center=(0.4, -0.3), masked_blob=True,
                          psf_basis=None):
    """
    Model-consistent cutouts: a host (exponential profile on a flat floor)
    plus a point source in the n_sn transient epochs, rendered through
    novamac's forward model with a Moffat PSF, small random image offsets,
    a residual sky and Gaussian noise. The scene grid is size x size at
    pix_scale, the same as the data (no upsampling), so the random prior
    from make_random_prior(size=size) matches. With psf_basis (e.g.
    make_psf_basis()) the PSF of each image is the basis PSF with random
    coefficients instead, and `inputs` carry those PSFs as psf_images and
    the basis (Novamac then also needs prior_widths["psf_basis"]).

    Returns (inputs, truth): `inputs` are keyword arguments for Novamac
    (everything but the prior and the output location, including
    scene_pixel_scale), `truth` holds the scene (data units per arcsec^2),
    the point-source fluxes (P, N), the sky and the noise (and psf_coef
    (N, K) with psf_basis).
    """
    N = n_template + n_sn
    rng = np.random.default_rng(seed)
    is_template = np.array([True] * n_template + [False] * n_sn)
    r, c = np.mgrid[:size, :size]
    x = (c - (size - 1) / 2) * pix_scale
    y = (r - (size - 1) / 2) * pix_scale
    scene = 40.0 * np.exp(-np.hypot(x, y) / 1.2) + 1.0  # data units / arcsec^2
    ps_center = np.asarray(ps_center, dtype=float)[None, :]
    ps_flux = np.zeros((1, N))
    ps_flux[0, ~is_template] = np.asarray(fluxes, dtype=float)[:n_sn]
    crtan = rng.uniform(-0.1, 0.1, (N, 2))
    crpix = np.full((N, 2), (size - 1) / 2)
    CD = np.stack([np.diag([pix_scale, pix_scale])] * N)
    if psf_basis is None:
        psf = dict(psf_n=np.full(N, 3.0), psf_Rd=np.full(N, 1.2), psf_q=np.full(N, 0.95), psf_PA=np.zeros(N))
        psf_inputs, psf_shape = dict(psf, psf_shape=(9, 9)), (9, 9)
    else:
        psf_coef = np.random.default_rng(seed + 1).normal(0.0, 0.01, (N, len(psf_basis["modes"])))
        psf = dict(psf_n=None, psf_Rd=None, psf_q=None, psf_PA=None, psf_basis=psf_basis, psf_coef=psf_coef)
        psf_inputs, psf_shape = dict(psf_images=basis_psf_images(psf_basis, psf_coef), psf_basis=psf_basis), psf_basis["mean"].shape
    args = dict(
        band="g", psf_upsample=1, Hp=psf_shape[0], Wp=psf_shape[1], pix_scale=pix_scale,
        data=np.zeros((N, size, size)), weight=np.ones((N, size, size)), mask=np.zeros((N, size, size), bool),
        is_template=is_template, crpix=crpix, crtan=crtan, crval=np.array([10.0, -30.0]), CD=CD,
        **psf, ps_center0=ps_center, ps_flux0=np.maximum(ps_flux, 1.0), sky_I0=np.zeros(N), pix_init=scene, var=None,
        scene_scale0=1.0, zp=float(zeropoint),
    )  # fmt: skip
    m = build_likelihood(**args)
    m.models.ps_batch_model_0.model.flux.allflux.value = np.maximum(ps_flux[0], 1.0)
    clean = np.asarray(m().flatten("data")).reshape(N, size, size)
    data = clean + residual_sky + rng.normal(0, noise, clean.shape)
    weight = np.full(data.shape, 1 / noise**2)
    mask = np.zeros(data.shape, bool)
    if masked_blob:
        mask[min(2, N - 1), 3:5, 3:5] = True  # a masked blob in one image
    inputs = dict(
        data=data, weight=weight, mask=mask, is_template=is_template, crpix=crpix, crtan=crtan, crval=np.array([10.0, -30.0]),
        CD=CD, **psf_inputs, psf_upsample=1, zeropoint=float(zeropoint), ps_center=ps_center, band="g",
        scene_pixel_scale=pix_scale, mjd=56000 + np.arange(N) * 3.0, reference_flux=ps_flux[0],
    )  # fmt: skip
    truth = dict(scene=scene, fluxes=ps_flux, sky=residual_sky, noise=noise, clean=clean)
    if psf_basis is not None:
        truth["psf_coef"] = psf_coef
    return inputs, truth
