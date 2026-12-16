"""
The fallback host prior: a Gaussian random field, for when no trained prior
is at hand.

The field is stationary and Gaussian in x = ln(brightness), the coordinate
the trained priors work in, with an isotropic power spectrum of slope 4,

    P(kappa) = amplitude * kappa**-4      (x^2 arcsec^2, kappa in cycles per arcsec),

which is a penalty on curvature: the energy is
1/2 integral (laplacian x)^2 d^2r / (amplitude (2 pi)^4). The slope and the
default amplitude were fitted to the spectrum of scenes drawn from a prior
trained on Euclid galaxies (slope 3.99 with a 68% interval of 3.88 to 4.11;
the power law is within 0.1 dex of that spectrum for wavelengths of 0.6 to 3
arcsec).

The mean of x over the scene is free: the mode at kappa = 0 has no weight in
the energy, so the data set the level and the prior carries no flux units.

The amplitude is fixed on the sky. On a scene of size x size pixels of
pixel_scale arcsec the Fourier mode (i, j) has
kappa = hypot(i, j) / (size * pixel_scale) and variance
P(kappa) / pixel_scale^2 (grf_power), in the convention where white noise of
variance s^2 has s^2 in every mode. The standard deviation of the field on
that grid, without the mean, is the prior's data scale (sde.data_std in its
config), which sets the width of the sampler's tether; it grows with the
size of the scene.

Adding noise sigma keeps the field Gaussian, with spectrum P + sigma^2, so
every noise level a diffusion prior supplies exists in closed form: the
energy is 1/2 sum_k |x_k|^2 / (P_k + sigma^2), the score is its exact
gradient and the denoiser x + sigma^2 score is the Wiener filter. GRFEnergy
has the interface of the trained energy models and grf_prior returns a
host_prior.Prior around it, which the sampler takes wherever it takes a
trained prior.

    from novamac import Novamac, grf_prior
    nm = Novamac(prior=grf_prior(size=128, pixel_scale=0.1), ...)

Novamac(prior=None) builds one itself (128 x 128 scene pixels of half the
data's pixel).
"""

from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from .host_prior import LogFluxTransform, Prior, VESDE
from .host_prior._support import EnergyModel

GRF_AMPLITUDE = 0.003  # arcsec^-2, the fitted 0.0029 to 0.0030 rounded


def grf_power(size, pixel_scale, amplitude=GRF_AMPLITUDE):
    """The variance of every fft2 mode of the field on a size x size grid of
    pixel_scale arcsec, (size, size). 0 at the mean, which is free."""
    k = np.fft.fftfreq(int(size), d=float(pixel_scale))  # cycles per arcsec
    kappa = np.hypot(k[:, None], k[None, :])
    power = np.zeros_like(kappa)
    power[kappa > 0] = amplitude * kappa[kappa > 0] ** -4.0 / float(pixel_scale) ** 2
    return power


class GRFEnergy(EnergyModel):
    """E(x, sigma) = 1/2 sum_k |x_k|^2 / (P_k + sigma^2) over the modes with
    P_k > 0, x_k the unitary Fourier transform of the scene x, (1, H, W):
    minus the log density of the field with noise sigma added, up to a
    function of sigma. `power` is P on the fft2 layout, 0 for a mode that is
    free (the mean)."""

    power: jnp.ndarray
    in_channels: int = eqx.field(static=True, default=1)

    def _inverse_variance(self, sigma):
        return jnp.where(self.power > 0, 1.0 / (self.power + jnp.asarray(sigma) ** 2), 0.0)

    def mode_energy(self, x, sigma):
        """The energy of each mode, (H, W)."""
        # the mean has no weight; taking it off before the transform keeps its float32 rounding out of the other modes
        f = jnp.fft.fft2(x[0] - jnp.mean(x))
        return 0.5 * (f.real**2 + f.imag**2) * self._inverse_variance(sigma) / f.size

    def __call__(self, x, sigma, pixel_offset=0.0):
        return jnp.sum(self.mode_energy(x, sigma) - pixel_offset)

    def score(self, x, sigma):
        f = jnp.fft.fft2(x - jnp.mean(x))
        return -jnp.fft.ifft2(f * self._inverse_variance(sigma)).real.astype(x.dtype)


def grf_prior(size=128, pixel_scale=None, softening=None, amplitude=GRF_AMPLITUDE, sigma_min=0.05, sigma_max=500.0):
    """
    The Gaussian-field prior on a size x size scene of pixel_scale arcsec per
    pixel (required), as a host_prior.Prior.

    softening: of the flux transform the initial scene goes through
    (init_scene.py), nJy per scene pixel. None leaves the prior without a
    transform, and Novamac then sets the softening from the data (the sky
    noise of a stack of the templates). The prior's density does not depend
    on it.

    sigma_min, sigma_max: the range of noise levels of the schedule. The
    field exists at any noise level; the defaults are the range the sampler's
    default ladder and release times were set for.
    """
    if pixel_scale is None:
        raise ValueError("grf_prior needs pixel_scale, the scene pixel in arcsec")
    size, pixel_scale = int(size), float(pixel_scale)
    power = grf_power(size, pixel_scale, amplitude)
    config = {
        "architecture": "grf",
        "pixel_scale": pixel_scale,
        "sde": {"sigma_min": float(sigma_min), "sigma_max": float(sigma_max), "data_mean": 0.0, "data_std": float(np.sqrt(power.mean()))},
        "patch": {"out_size": size, "pool_factor": 1},
        "grf": {"amplitude": float(amplitude), "slope": 4},
    }
    transform = None
    if softening is not None:
        transform = LogFluxTransform(softening=float(softening))
        config["transform"] = {"softening": float(softening)}
    return Prior(
        model=GRFEnergy(power=jnp.asarray(power, dtype=jnp.float32)), sde=VESDE(float(sigma_min), float(sigma_max), 0.0), transform=transform,
        architecture="grf", size=size, pool_factor=1, step=0, source=Path("novamac.grf_prior"), config=config,
    )  # fmt: skip
