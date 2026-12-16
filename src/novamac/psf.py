"""
The two PSF representations of novamac's forward model, and the helpers
that turn PSF images into their parameters.

Moffat (the default; a good start for any instrument). AstroPhot's
elliptical Moffat PSF (n, Rd, q, PA per image), while most pipelines hand
out PSF images. fit_moffat_psf fits that model to an image with AstroPhot's
own PSF model and Levenberg-Marquardt fitter, so the parameters mean exactly
what the forward model takes:

    I(R) = I0 / (1 + (R / Rd)^2)^n   on an ellipse of axis ratio q at angle PA

with Rd in pixels of the image the PSF belongs to (AstroPhot PSF models work
in pixel space; an oversampled PSF image is declared with `upsample` and Rd
stays in the target image's pixels), PA in radians.

    from novamac import fit_moffat_psf, fit_moffat_psfs
    params = fit_moffat_psf(psf_image)                 # dict n, Rd, q, PA (+ the fit)
    psf = fit_moffat_psfs(psf_images)                  # arrays psf_n, psf_Rd, psf_q, psf_PA for Novamac
    nm = Novamac(..., **psf)                           # or Novamac(..., psf_images=psf_images)

Basis (for an instrument with a library of PSF models, e.g. Rubin's Piff
models). The PSF of an image is a mean image plus a few basis images,

    PSF = mean + sum_k c_k B_k

all on the data's pixel grid and all effective PSFs: the value at a pixel
is the fraction of a star's flux that pixel collects, the pixel's response
included, which is what a pipeline's PSF model gives. The supplied PSF image
of each epoch is projected onto the basis (project_psf); the coefficients
c_k are what novamac samples, under a Gaussian prior centred on that
projection. The mean has unit sum and the B_k zero sum, so the coefficients
cannot change the flux.

    basis = load_psf_basis("psf_basis.npz", n_modes=8)  # {"mean": (n, n), "modes": (K, n, n)}
    nm = Novamac(..., psf_images=psf_images, psf_basis=basis, prior_widths={"psf_basis": widths})

AstroPhot renders on a grid `upsample` times finer than the data and sums
the fine pixels into data pixels, which is a pixel integration; an effective
PSF has that integration in it already. fine_psf_images makes the fine
images for that render with the summing divided out, so the render returns
the effective PSF on the data pixels.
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
    init       dict of starting values (n, Rd, q, PA). The defaults are n = 3
               with the Rd (target pixels) at which such a Moffat has the
               image's peak, and AstroPhot's own for q and PA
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
    # AstroPhot's own starting n and Rd, from the image's radial profile, can be far off for a PSF that is broad for
    # its stamp (Rd of 0.1 pixel on 25-pixel Rubin PSF models with a FWHM above about 6 pixels), and the fit stalls
    # there. A unit-sum Moffat peaks at (n - 1) / (pi Rd^2), which gives an Rd close to the image's for any index.
    peak = float(psf.max() / psf.sum())
    start = {"n": 3.0, "Rd": np.sqrt(2.0 / (np.pi * peak)) / int(upsample)}
    model = ap.Model(
        name="psf", model_type="moffat ellipse psf model" if ellipse else "moffat psf model", target=target,
        **{**start, **(init or {})},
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


def fine_psf_images(images, upsample, pad=8):
    """
    Effective PSF images on the data's pixel grid, as the images `upsample`
    times finer that AstroPhot renders with.

    images    (..., n, n) effective PSFs sampled at the data pixels (pixel
              response included), n odd, the PSF centred on the middle pixel
    upsample  odd integer (AstroPhot's PSF images have odd sizes)
    pad       zero pixels added around each image for the Fourier transform
    Returns (..., n * upsample, n * upsample), each with the sum of its input.

    AstroPhot's render ends by summing upsample x upsample fine pixels into
    each data pixel. The result here is the band-limited (Fourier)
    interpolation of the image to the fine grid with that sum divided out:
    in Fourier space the sum multiplies by sin(pi u f) / sin(pi f) per axis
    (u = upsample, f in cycles per fine pixel), which has no zero below one
    cycle per data pixel, while the image holds nothing above half a cycle;
    the division there is by more than 2 / pi of its value at f = 0, so it
    is well conditioned. Summing the fine pixels of the result returns the
    given image exactly, and for a source a whole number of fine pixels off
    a pixel centre the given image interpolated to that position. Linear in
    the image, so a basis is converted image by image. Without the division (plain interpolation,
    then the sum) the PSF comes out one pixel-response broader: 1/12 pixel^2
    more second moment per axis, about 1% in size at 5 pixels FWHM.
    """
    images = np.asarray(images, dtype=float)
    u = int(upsample)
    ny, nx = images.shape[-2:]
    if u < 1 or u % 2 != 1:
        raise ValueError(f"upsample must be a positive odd integer, got {upsample}")
    if ny % 2 != 1 or nx % 2 != 1:
        raise ValueError(f"PSF images must have odd sizes, got {(ny, nx)}")
    if u == 1:
        return images.copy()
    pad = int(pad)
    width = [(0, 0)] * (images.ndim - 2) + [(pad, pad), (pad, pad)]
    spectrum = np.fft.fft2(np.pad(images, width))
    my, mx = ny + 2 * pad, nx + 2 * pad  # odd: no Nyquist frequency to split

    def axis(m):
        k = np.rint(np.fft.fftfreq(m) * m).astype(int)  # the image's frequencies, cycles per padded image
        with np.errstate(divide="ignore", invalid="ignore"):
            summed = np.where(k == 0, float(u), np.sin(np.pi * k / m) / np.sin(np.pi * k / (m * u)))
        return k % (m * u), summed  # where each frequency sits in the fine transform, and what the sum multiplies it by

    iy, sy = axis(my)
    ix, sx = axis(mx)
    fine = np.zeros(images.shape[:-2] + (my * u, mx * u), dtype=complex)
    fine[..., iy[:, None], ix[None, :]] = spectrum * u**2 / (sy[:, None] * sx[None, :])
    # the transform puts data pixel j at fine pixel u j; its u fine pixels are centred (u - 1) / 2 further on
    fine = np.roll(np.fft.ifft2(fine).real, ((u - 1) // 2, (u - 1) // 2), axis=(-2, -1))
    return fine[..., pad * u : (pad + ny) * u, pad * u : (pad + nx) * u]


def load_psf_basis(basis, n_modes=None):
    """
    A PSF basis as novamac takes it: {"mean": (n, n), "modes": (K, n, n)},
    from a dict with those keys or the path of an npz file holding them
    (any other entries are dropped). n_modes keeps the leading modes only.
    The mean is normalised to unit sum. The modes must have zero sum, so
    that a coefficient cannot change the PSF's flux, and be orthonormal as
    images (sum(B_j B_k) = 1 if j = k else 0), which makes the projection of
    a PSF image a plain inner product (project_psf). A principal component
    analysis of unit-sum PSF images gives both.
    """
    if not isinstance(basis, dict):
        with np.load(basis, allow_pickle=False) as z:
            basis = {k: z[k] for k in ("mean", "modes")}
    mean, modes = np.asarray(basis["mean"], dtype=float), np.asarray(basis["modes"], dtype=float)
    if mean.ndim != 2 or modes.ndim != 3 or modes.shape[1:] != mean.shape:
        raise ValueError(f"a PSF basis needs mean (n, n) and modes (K, n, n), got {mean.shape} and {modes.shape}")
    if mean.shape[0] % 2 != 1 or mean.shape[1] % 2 != 1:
        raise ValueError(f"PSF basis images must have odd sizes, got {mean.shape}")
    if n_modes is not None:
        if not 0 <= int(n_modes) <= len(modes):
            raise ValueError(f"n_modes must be between 0 and the basis's {len(modes)} modes, got {n_modes}")
        modes = modes[: int(n_modes)]
    if len(modes):
        if np.abs(np.einsum("jyx,kyx->jk", modes, modes) - np.eye(len(modes))).max() > 1e-6:
            raise ValueError("the modes of a PSF basis must be orthonormal as images")
        if np.abs(modes.sum(axis=(1, 2))).max() > 1e-6:
            raise ValueError("the modes of a PSF basis must have zero sum")
    return {"mean": mean / mean.sum(), "modes": modes}


def project_psf(images, basis):
    """
    The coefficients of PSF images in a basis: c_k = sum((image - mean) B_k)
    with the image normalised to unit sum, (N, K) for images (N, h, w) (or a
    list of 2D images). An image of another size than the basis is cropped
    or zero padded about its centre pixel (odd sizes). The images must be
    effective PSFs on the data's pixel grid, centred on the middle pixel, as
    the basis is.
    """
    mean, modes = basis["mean"], basis["modes"]
    ny, nx = mean.shape
    coef = np.zeros((len(images), len(modes)))
    for i, img in enumerate(images):
        img = np.asarray(img, dtype=float)
        if img.ndim != 2 or img.shape[0] % 2 != 1 or img.shape[1] % 2 != 1:
            raise ValueError(f"PSF image {i} must be 2D with odd sizes, got shape {img.shape}")
        if not np.all(np.isfinite(img)):
            raise ValueError(f"PSF image {i} has non-finite pixels")
        py, px = max(0, (ny - img.shape[0]) // 2), max(0, (nx - img.shape[1]) // 2)
        img = np.pad(img, ((py, py), (px, px)))
        cy, cx = (img.shape[0] - ny) // 2, (img.shape[1] - nx) // 2
        img = img[cy : cy + ny, cx : cx + nx]
        coef[i] = np.einsum("kyx,yx->k", modes, img / img.sum() - mean)
    return coef


def basis_psf_images(basis, coef):
    """The PSF images mean + sum_k c_k B_k on the data's pixel grid, (..., n, n) for coef (..., K)."""
    return basis["mean"] + np.einsum("...k,kyx->...yx", np.asarray(coef, dtype=float), basis["modes"])


def psf_params(model):
    """The sampled PSF parameters of a model from build_likelihood, by
    name: n, fwhm, e1, e2 (each one value per image) for the Moffat, coef
    (K values per image) for the basis PSF."""
    psf = model.models.pixelated_batch_model.model.psf
    if model.meta.psf_kind == "basis":
        return {"coef": psf.weights.coef}
    return {"n": psf.n, "fwhm": psf.Rd.fwhm, "e1": psf.q.e1, "e2": psf.q.e2}
