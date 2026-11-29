"""
Moffat PSF parameters from PSF images.

novamac's forward model uses AstroPhot's elliptical Moffat PSF (n, Rd, q,
PA per image), while most pipelines hand out PSF images. These helpers fit
that model to an image with AstroPhot's own PSF model and Levenberg-Marquardt
fitter, so the parameters mean exactly what the forward model takes:

    I(R) = I0 / (1 + (R / Rd)^2)^n   on an ellipse of axis ratio q at angle PA

with Rd in pixels of the image the PSF belongs to (AstroPhot PSF models work
in pixel space; an oversampled PSF image is declared with `upsample` and Rd
stays in the target image's pixels), PA in radians.

    from novamac import fit_moffat_psf, fit_moffat_psfs
    params = fit_moffat_psf(psf_image)                 # dict n, Rd, q, PA (+ the fit)
    psf = fit_moffat_psfs(psf_images)                  # arrays psf_n, psf_Rd, psf_q, psf_PA for Novamac
    nm = Novamac(..., **psf)                           # or Novamac(..., psf_images=psf_images)
"""

import astrophot as ap
import numpy as np

from .utils import log


def moffat_to_shape(n, Rd, q, PA, xp=np):
    """
    The PSF coordinates novamac samples, from the Moffat parameters it is
    given: (fwhm, e1, e2), with n kept as it is.

    fwhm   full width at half maximum of the circular Moffat of the same
           area, 2 Rd sqrt(q) sqrt(2^(1/n) - 1) (Rd is the scale along the
           major axis), in the units of Rd
    e1, e2 ellipticity components e cos(2 PA), e sin(2 PA) with
           e = (1 - q) / (1 + q)

    A round PSF is the ordinary point e1 = e2 = 0 (q has an edge at 1 there
    and PA is undefined), PA's wrap at 0 / pi disappears, and the size no
    longer changes with the ellipticity: the profile is an analytic function
    of (e1, e2), R^2 / Rd_circ^2 = r^2 [1 + e^2 - 2 (e1 cos 2t + e2 sin 2t)] / (1 - e^2).
    """
    e = (1.0 - q) / (1.0 + q)
    fwhm = 2.0 * Rd * xp.sqrt(q) * xp.sqrt(2.0 ** (1.0 / n) - 1.0)
    return fwhm, e * xp.cos(2.0 * PA), e * xp.sin(2.0 * PA)


def shape_to_moffat(n, fwhm, e1, e2, xp=np):
    """The inverse of moffat_to_shape: (Rd, q, PA), PA in [0, pi). At
    e1 = e2 = 0 the result is q = 1, PA = 0 with zero gradients (the image
    does not depend on PA there), so a round PSF is safe to differentiate."""
    ee = e1**2 + e2**2
    some = ee > 0
    e = xp.where(some, xp.sqrt(xp.where(some, ee, 1.0)), 0.0)
    q = (1.0 - e) / (1.0 + e)
    PA = xp.mod(0.5 * xp.arctan2(xp.where(some, e2, 0.0), xp.where(some, e1, 1.0)), np.pi)
    Rd = fwhm / (2.0 * xp.sqrt(q) * xp.sqrt(2.0 ** (1.0 / n) - 1.0))
    return Rd, q, PA


def fit_moffat_psf(psf, upsample=1, variance=None, ellipse=True, init=None, max_iter=100, relative_tolerance=1e-4, verbose=0):
    """
    Fit a Moffat PSF model to one PSF image.

    psf        (h, w) image of the PSF, any normalisation (it is normalised to
               unit sum), background-subtracted, the PSF centred (odd sizes
               are best)
    upsample   the image's oversampling relative to the target image: Rd is
               returned in target pixels
    variance   (h, w) per-pixel variance for the fit's weights; None uses a
               flat variance, i.e. a plain least-squares fit of the shape
    ellipse    elliptical (q, PA free) or circular (q = 1, PA = 0) Moffat
    init       dict of starting values (n, Rd, q, PA); AstroPhot initialises
               the rest from the image
    max_iter, relative_tolerance, verbose   passed to AstroPhot's LM fitter
    Returns a dict with n, Rd (target pixels), q, PA (rad), fwhm (target
    pixels, along the major axis), chi2 (reduced, of the fit), message (the
    fitter's), model (the fitted AstroPhot model) and residual (data minus
    model, normalised PSF units).
    """
    psf = np.asarray(psf, dtype=float)
    if psf.ndim != 2:
        raise ValueError(f"psf must be a 2D image, got shape {psf.shape}")
    if not np.all(np.isfinite(psf)):
        raise ValueError("psf has non-finite pixels")
    if variance is None:
        variance = np.full(psf.shape, (1e-3 * float(psf.max())) ** 2)
    target = ap.PSFImage(data=psf, upsample=int(upsample), variance=np.asarray(variance, dtype=float))
    target.normalize()
    model = ap.Model(
        name="psf", model_type="moffat ellipse psf model" if ellipse else "moffat psf model", target=target,
        **(init or {}),
    )  # fmt: skip
    model.initialize()
    result = ap.fit.LM(model, max_iter=max_iter, relative_tolerance=relative_tolerance, verbose=verbose).fit()
    out = {"n": float(model.n.npvalue), "Rd": float(model.Rd.npvalue)}
    if ellipse:
        out["q"] = float(model.q.npvalue)
        out["PA"] = float(np.mod(model.PA.npvalue, np.pi))
    else:
        out["q"], out["PA"] = 1.0, 0.0
    out["fwhm"] = 2.0 * out["Rd"] * np.sqrt(2.0 ** (1.0 / out["n"]) - 1.0)
    out["chi2"] = float(result.loss_history[-1]) if len(result.loss_history) else np.nan
    out["message"] = str(result.message)
    out["model"] = model
    out["residual"] = np.asarray(target.data) - np.asarray(model().data)
    return out


def fit_moffat_psfs(psf_images, upsample=1, variance=None, ellipse=True, init=None, max_iter=100, relative_tolerance=1e-4, verbose=0):
    """
    fit_moffat_psf for a stack of PSF images (N, h, w) (or a list of 2D
    images of any sizes), one per epoch. Returns the arrays Novamac takes:
    {"psf_n", "psf_Rd", "psf_q", "psf_PA"}, each (N,). `variance` may be
    None, one (h, w) array for all, or a list per image.
    """
    out = {k: [] for k in ("psf_n", "psf_Rd", "psf_q", "psf_PA")}
    for i, img in enumerate(psf_images):
        var = variance[i] if isinstance(variance, (list, tuple)) or (isinstance(variance, np.ndarray) and variance.ndim == 3) else variance
        fit = fit_moffat_psf(img, upsample=upsample, variance=var, ellipse=ellipse, init=init, max_iter=max_iter,
                             relative_tolerance=relative_tolerance, verbose=verbose)  # fmt: skip
        for k in ("n", "Rd", "q", "PA"):
            out[f"psf_{k}"].append(fit[k])
        log(f"PSF {i}: n {fit['n']:.3f}, Rd {fit['Rd']:.3f} px, q {fit['q']:.3f}, PA {fit['PA']:.3f} rad "
            f"(FWHM {fit['fwhm']:.2f} px, chi2 {fit['chi2']:.3g}; {fit['message']})")
    return {k: np.array(v) for k, v in out.items()}
