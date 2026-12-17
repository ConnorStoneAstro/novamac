# Novamac

Bayesian transient scene modelling: given cutouts of a transient's host
across epochs, a trained diffusion prior on host-galaxy scenes and the usual
calibrations (WCS, PSF, zero point, sky estimate, variance), `novamac`
samples the joint posterior over the static scene, the transient's light
curve and the nuisance parameters (image alignment, PSF shape, sky levels,
source position).

## Install

```bash
pip install -e .            # from a git checkout (the version comes from the git tags)
pip install -e ".[test]"    # with pytest
```

Python 3.12 or later. The dependencies (`jax`, `equinox`, `astrophot`,
`caskade`, `astropy`, `h5py`, `numpy`, `matplotlib`) are installed with the
package; for a GPU install the matching `jax[cuda]` build first. A trained
host prior is not part of the package: it is a checkpoint directory
(`config.json` and the weights) read by `novamac.host_prior.load_prior`.
Without one, `novamac` uses a built-in Gaussian-field prior (see "The
fallback prior").

Import `novamac` before anything that imports `caskade` or `astrophot`: the
package pins caskade's backend to jax and jax to float32 with full-precision
matmuls (`_backend.py`). The GPU runs so far were made with
`XLA_FLAGS=--xla_gpu_ftz=true` (denormals flushed to zero).

## Use

```python
from novamac import Novamac

nm = Novamac(
    data=data, variance=variance, mask=mask, is_template=is_template,   # (N, H, W), (N,)
    crpix=crpix, crtan=crtan, crval=crval, CD=CD,                        # WCS per image
    psf_n=psf_n, psf_Rd=psf_Rd, psf_q=psf_q, psf_PA=psf_PA,              # Moffat PSF per image
    zeropoint=27.5, ps_center=[[x, y]],                                  # units; transient position (arcsec)
    sky=sky, sky_err=sky_err,                                            # the pipeline's sky estimate and its error
    prior="path/to/host_prior/final",                                    # checkpoint directory; omit for the fallback prior
    out_dir="fits/01234567", name="01234567_g",
)
nm.sample()      # writes chain files, trace, Tweedie estimates, timings to out_dir
nm.plot_all()    # every diagnostic figure, from the products on disk
```

The data should hold the sky (not sky-subtracted), with `sky` the pipeline's
sky estimate per image and `sky_err` its uncertainty: the sky is part of the
model, and the likelihood takes each pixel's variance from the model image
(read noise and dark current plus the photon noise of everything in the
pixel) rather than from the variance plane, which is built from the noisy
pixel values and biases a fit that uses it as fixed weights. The two numbers
of that noise model per image are fitted from the variance plane, or given
(`noise_floor`, `noise_gain`). `variance_model="plane"` uses the plane as
it is.

PSF calibrations usually come as images rather than Moffat parameters:
`fit_moffat_psfs(psf_images)` fits AstroPhot's elliptical Moffat PSF model
to each (`novamac.psf`) and returns the four parameter arrays, or pass
`psf_images=` to `Novamac` directly. Rd is in pixels of the data, as
AstroPhot's PSF models have it.

The Moffat is one of two PSF representations. The other is a basis PSF,
for an instrument with a library of PSF models to build a basis from (a
mean image and a few modes, e.g. the leading principal components of
Rubin's Piff models): pass `psf_basis=` with `psf_images=`, the pipeline's
PSF model at the transient for each epoch on the data's pixel grid. Each
image is projected onto the basis and the PSF of an epoch is
`mean + sum_k c_k mode_k`, with the coefficients sampled under a Gaussian
prior centred on the projection (`prior_widths["psf_basis"]`, one width or
one per mode, which has no default). The images are effective PSFs (the
pixel's response included); `novamac.psf` describes how they are converted
for a render that works finer than the data. `psf_upsample` and
`ps_upsample` must be odd with a basis PSF.

Everything the inference needs is given at construction; reading a
particular survey's data and preparing it (cutting cutouts, calibrations,
units) stays outside the package. Optional inputs are estimated from the data
when not given: the initial scene (a WCS-based drizzled stack of the template
epochs, `novamac.init_scene`), the per-image sky (border median) and the
initial point-source fluxes (difference photometry against that stack).

The scene grid is the prior's training grid. If the prior's `config.json`
does not give its pixel scale, pass `prior_pixel_scale=` (arcsec per training
pixel); the default assumes 0.2.

Every sampler setting is a documented class attribute of `Novamac`
(`Novamac.setting_names()`); pass any as a keyword to override per instance,
or set it on the class for every instance. Two defaults are tied to the
prior's noise range and should be checked for a new prior: `tether_rho_end`
(the bottom of the ladder, which must not be below the prior's smallest
noise level) and `release_t["psf"]` (the diffusion time at which the PSF is
released).

## The fallback prior

Without a trained prior (`prior=None`, the default) the scene gets a
Gaussian random field in `x = ln(brightness)`, the coordinate the trained
priors work in, with an isotropic power spectrum of slope 4:

    P(kappa) = a * kappa**-4,    a = 0.003 arcsec^-2,    kappa in cycles per arcsec

(`P` in `x^2 arcsec^2`). This is a penalty on curvature, the thin-plate
prior: the energy is `1/2 * integral (laplacian x)^2 d^2r / (a * (2 pi)^4)`,
so the Laplacian of `x` is white noise with an rms of about 2.2 per arcsec^2
when averaged over one square arcsecond. A straight ramp in `x`, an
exponential profile in brightness, costs nothing.

The slope and amplitude were fitted to the spectrum of 62 scenes drawn from
a prior trained on Euclid galaxies. A form with a free slope gave 3.99 (3.88
to 4.11), and the power law agrees with the measured spectrum within 0.1 dex
for wavelengths of 0.6 to 3 arcsec. Two features of that spectrum are left
out on purpose:

- a white floor at the smallest scales, which is the pixel noise of the
  images the prior was trained on. The sampler evaluates any prior at a
  small noise level, which adds a floor of its own.
- less power than the power law above about 6 arcsec. That may be a
  property of the 12.8 arcsec training cutouts and their selection, and on
  those scales the data usually decide.

The mean level is free: the prior says nothing about the mean of `x` over
the scene (the mode at `kappa = 0` has no weight in the energy), so the data
set it, sampled along with the rest of the scene. The prior therefore
carries no flux units, and only the shape of the scene about its own level
is constrained. With no detected host the data bound that level only from
above, and whether it then needs a wide prior of its own is to be seen in
the first fits.

The amplitude is fixed on the sky, so it is the same field on any grid. On a
scene of `N x N` pixels of `p` arcsec, the Fourier mode `(i, j)` has
`kappa = hypot(i, j) / (N p)` and a variance of `P(kappa) / p^2`, in the
convention where white noise of variance `s^2` has `s^2` in every mode. The
standard deviation of the field on that grid (without the mean) is the
prior's scale, which sets the width of the tether; it grows with the size of
the scene and is 1.7 on 12.8 arcsec.

A Gaussian field stays Gaussian when noise is added, so every noise level
the sampler asks a prior for exists in closed form: the spectrum becomes
`P + sigma^2`, the score is exact and the denoiser is the Wiener filter
`P / (P + sigma^2)` mode by mode. Nothing is trained and nothing is loaded.

The field is not tied to a grid, so the scene grid is a choice. With
`prior=None` it is 128 x 128 scene pixels of half the data's pixel, or of
`scene_pixel_scale` if that is given. For another size build the prior
yourself:

```python
from novamac import Novamac, grf_prior

nm = Novamac(prior=grf_prior(size=64, pixel_scale=0.2), ...)
```

`nm.geometry_report()` says whether the cutouts and the PSF fit in the
scene. The initial scene (the stack of the templates) still goes through
the flux transform the trained priors use, which needs a brightness to
soften at: with this prior it is the sky noise of that stack, estimated
from the variance planes. The noise levels run from 0.05 to 500
(`sigma_min`, `sigma_max` of `grf_prior`), the range the sampler's default
ladder was set for.

What to expect is known only from two mock fits with a Gaussian field that
used the measured spectrum, not this power law: the transient fluxes were
almost the same as under the trained prior, and the scenes were worse (no
compact sources, dark patches in the faint regions, a wider posterior). It
is a prior for getting a light curve without a trained model, not for the
host's image.

## Rubin visit images

For Rubin (LSSTCam) data, `sample_rubin_lightcurve` does all of the above
from a position, a band and a time window:

```python
from novamac.rubin import rubin_butler, sample_rubin_lightcurve

butler = rubin_butler("~/.rsp_token")     # or any lsst.daf.butler.Butler that holds visit_image
nm = sample_rubin_lightcurve(
    ra, dec, "r", (60855.0, 60885.0),      # degrees (ICRS); MJD (TAI) window that holds the transient
    butler=butler, prior="path/to/host_prior/final", out_dir="fits/sn1",
)
```

It finds the visit images of that band that cover the position, cuts a
27 x 27 pixel cutout of each with its variance, mask, WCS and PSF model,
and runs `Novamac` with the basis PSF: the Piff model of each epoch at the
position, projected onto an eigen-basis of Rubin PSF models that ships with
the package (the mean and 40 modes of a principal component analysis of
Data Preview 2 Piff models, `rubin_psf_basis`). The epochs inside the
window hold the transient. `templates=` says which others are templates:
`"outside"` (the default: every other visit, at most `max_templates=20` of
them), a second `(start, end)` window, or `None` for no templates. When
there are more candidates than `max_templates`, they are ranked by seeing
and separately by limiting magnitude, and the ones whose worse rank of the
two is lowest are kept: a template has to be among the best in both. The
scene is modelled on three scene pixels per data pixel (0.067 arcsec),
whatever pixel the prior was trained on: a prior trained at another scale
sees structures that much larger or smaller. Any other keyword goes to
`Novamac` (`scene_pixel_scale=` for another scene pixel).

The Rubin pipelines are needed for the collection only, and novamac does
not depend on them. `rubin_butler(token)` connects to the Rubin Science
Platform's Butler server (Data Preview 2) from anywhere, with an RSP access
token of scope `read:image`. The cutouts are saved to
`<out_dir>/<name>_cutouts.h5`; pass that file as `cutouts=` in place of the
butler to sample again, or to collect where the pipelines are installed and
sample where the GPU is (`collect_rubin_cutouts`, `save_rubin_cutouts`).

The prior width of the PSF coefficients (`psf_prior_width`, 3e-4) is
provisional: it is three times the pixel noise of a Piff model, about
0.25% in PSF size, until fits of reserved stars measure how far the
pipeline's PSF models are from the truth.

## An example

A mock with a known answer: a host galaxy drawn from the host prior, a
transient on it, and 15 epochs of 27 x 27 pixel cutouts at 0.2 arcsec per
pixel in g, nine of them templates from before the transient. Every epoch
has its own pointing, rotation, seeing, sky level and noise, and the PSF
and WCS given to the fit carry calibration errors.

![Cutouts and PSFs of six epochs of the mock](docs/figures/mock_060_inputs.png)

*The inputs, for six of the 15 epochs. Top: the cutouts, with the sky
subtracted for display; the ticks point at the transient. Bottom: the PSF
of each epoch, given to this run as Moffat parameters. The other inputs
are a WCS, a variance plane and a sky estimate per epoch, and the
transient's position.*

`nm.sample()` ran 16 chains, about 12 minutes of sampling on one GPU (an
NVIDIA A100), and kept 80 draws of the posterior.

![Posterior scene, residuals and light curve of the mock](docs/figures/mock_060_outputs.png)

*The outputs. Left: the true scene, the mean of the 80 draws and two of
the draws, as ln of the surface brightness on the scene grid (128 x 128,
three scene pixels per data pixel); the dotted circle is the area every
cutout covers. The draws differ where the data do not decide: the fine
structure, and everything outside the circle. Top right: the posterior sd
of the scene, and the residuals of all data pixels in units of the noise
against a unit normal. Bottom right: the transient's flux at its six
epochs against the true light curve.*

## The sampler

Two phases (`tether.py` explains the method, `inference.py` the loop):

1. **Tether.** Each chain keeps two copies of the scene, a clean one the
   likelihood sees and one at the prior's noise level, tied through the
   prior's denoiser, and goes down a ladder of noise levels at its own
   pace: it leaves a level when its log likelihood has stopped rising.
2. **Hold.** Plain HMC on the posterior. The step sizes adapt for the first
   part and are then fixed; the states saved after that are the posterior
   draws.

`nm.describe_init()` reports where the initial scene sits relative to the
prior and `nm.diagnose_stall()` examines a chain whose acceptance has
collapsed. `old_experiments.md` lists the alternatives that were tried on
the way to this design and why they were dropped.

`novamac.testing` makes a random (untrained) prior checkpoint,
model-consistent synthetic cutouts and a small PSF basis, enough to run the
whole pipeline without data.

## Layout

| module | role |
|---|---|
| `inference.py` | the `Novamac` class: inputs, settings, model construction, the sampling loop, and the entry points to plots and diagnostics |
| `tether.py` | the tether's kernels: the joint move of the two scenes, the non-scene move, the lowering of the noise level, the ladder |
| `pace.py` | the rules by which a chain decides to leave a level |
| `hmc.py` | model wrappers, the hold's HMC kernel, the exact refresh of the sky levels and fluxes, step size adaptation |
| `sampler.py` | parameter blocks and their release, prior energy offset, mass matrix, chain-file writers |
| `ddsum.py` | double-float sums in float32, so the acceptance test of an HMC transition does not depend on how the log density's terms are added up |
| `jacobian.py` | the analytic curvature and Jacobian diagonal of the scene that the masses and the softened likelihood use |
| `psf.py` | the two PSF representations: Moffat parameters from PSF images; the basis PSF (loading a basis, projecting PSF images onto it, the fine images of the render) |
| `rubin.py`, `data/` | `sample_rubin_lightcurve`: cutouts of Rubin visit images through a Butler, the Rubin PSF basis, the inputs for `Novamac` |
| `init_scene.py` | the initial estimates from the data: drizzle stack, soft threshold, the prior's flux transform, border sky, initial fluxes; the AstroPhot array convention |
| `align.py` | resampling of a scene onto an image's pixel grid through its WCS, for the initial estimates |
| `products.py` | the files a run writes and their readers |
| `plots.py`, `diagnostics.py` | figures and post-mortems from the products |
| `build_likelihood.py`, `build_prior.py`, `build_posterior.py` | the AstroPhot model, its priors (the host prior from `host_prior`, Gaussian priors on the rest) and the log posterior density with its gradient |
| `host_prior/` | the vendored host-galaxy diffusion prior loader (`load_prior`, `Prior`) |
| `grf_prior.py` | the fallback prior: a Gaussian random field of slope 4 with a free mean level (`grf_prior`) |
| `testing.py` | synthetic prior, cutouts and PSF basis |
| `utils.py` | logging, timers, JSON output, the fit of the noise model to a variance plane |
| `_backend.py` | pins caskade to jax and jax to float32 with full-precision matmuls; imported first |

## Tests

```bash
pip install -e ".[test]"
pytest            # unit tests and short end-to-end runs on a CPU
```

CI (`.github/workflows/tests.yml`) runs them on a CPU.
