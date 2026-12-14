"""
Initial estimates from the data: the initial scene (a WCS-based stack of
the template visits on the scene grid), the per-image sky level, and
aperture point-source fluxes.

The initial scene
-----------------
Every chain starts at the initial scene (the prior-side copy at that scene
plus Gaussian noise of the first level, see tether.py). The prior's
denoiser removes Gaussian noise as the noise level falls, but anything in
the initial scene that is not Gaussian noise it keeps as structure. A single visit
interpolated to the scene grid is full of exactly that: its sky noise
becomes blocks, the softplus keeps the positive ones as compact bright
blocks in log space, and the denoiser reads them as faint sources that the
likelihood cannot remove (they sit below the stacked noise of all epochs).
So the init has to be a clean estimate of the static scene:

  1. stack_templates: inverse-variance-weighted mean of the template visits
     (no point source; all images if fewer than `min_templates`), drizzled
     onto the scene grid through each image's WCS. A data pixel's light is
     not put at its centre: the pixel is cut into sub x sub subpixels, fine
     enough that several fall into every scene pixel, each carrying its
     share of the pixel's flux, and each is deposited in the scene pixel its
     centre maps to. Masked pixels and subpixels landing outside the scene
     contribute nothing, and the number of images with a valid pixel under
     each scene pixel is kept (Rubin visits are rotated against each other,
     so the corners are covered by fewer images; DES cutouts share a grid
     and the count is flat inside the cutout). The PSF margin of the scene,
     outside every cutout, has count 0.
  2. soft_threshold: pixels below a few times the stack's own noise are
     blended toward zero flux, which the prior's transform then puts on its
     sky pedestal, so the sky starts with no texture at all and faint real
     sources below the threshold start absent (the data and the prior can
     create them). The noise is measured from the stack itself (robust
     scatter of its faint pixels, clipped), not from the variance maps, and
     scaled per pixel by the coverage.
  3. prior_transform: the scene goes through the prior's own flux transform
     with the sky floor and pedestal its training images were softened with
     (build_prior.training_floor): bright pixels are untouched, pixels below
     the floor land on the prior's pedestal (s * log 2 for a prior trained
     without a floor) and negative sky pixels compress smoothly toward it
     instead of becoming deep pits in log I that the prior has never seen.

Conventions (AstroPhot, established empirically by rendering a single bright
scene pixel through novamac's forward model while moving the model centre,
the image offset crtan and the CD matrix): in the data array data[row, col]
and in the scene array I[row, col] alike, the first tangent-plane coordinate
x runs along the COLUMN axis and y along the ROW axis. Pixel coordinates are
(i, j) = (col, row), crpix = (reference col, reference row), and
(x, y) = CD @ (col - crpix[0], row - crpix[1]) + crtan with CD in arcsec per
pixel. The scene element I[row, col] sits at x = (col - (W - 1) / 2) * pixscale + cx,
y = (row - (H - 1) / 2) * pixscale + cy with (cx, cy) the model centre and
PA = 0. Checks: a model centre x + 1" moves the rendered scene + 1" / pixscale
columns, an image crtan x + 1" moves it the same amount the other way, and
with aligned grids the rendered image equals the scene array element for
element. tests/test_init_scene.py has the round trip through the forward
model that catches a transposed axis.
"""

import numpy as np


def cd_arcsec(CD):
    """CD matrices in arcsec per pixel (cutout files may carry degrees)."""
    CD = np.asarray(CD, dtype=float)
    if np.sqrt(abs(np.linalg.det(CD[0]))) < 1e-2:  # degrees per pixel
        CD = CD * 3600.0
    return CD


def data_pixel_scale(CD):
    """Median data pixel scale in arcsec from the CD matrices."""
    CD = cd_arcsec(CD)
    return float(np.median(np.sqrt(np.abs(np.linalg.det(CD)))))


def border_sky(data, mask, width=4):
    """Per-image residual sky: median of the unmasked outer `width` pixels."""
    N, H, W = data.shape
    edge = np.ones((H, W), bool)
    if width > 0:
        edge[width:-width, width:-width] = False
    out = np.zeros(N)
    for n in range(N):
        sel = edge & ~mask[n]
        out[n] = np.median(data[n][sel]) if sel.any() else 0.0
    return out


def stack_templates(data, weight, mask, is_template, crpix, crtan, CD, scene_shape, pix_scale, center, sky=None,
                    min_templates=4, subsample=5):
    """
    Weighted mean of the template images on the scene grid, in data units
    per arcsec^2 (the pixelated model's surface-brightness convention), by
    drizzling: every data pixel is split into sub x sub subpixels with
    `subsample` subpixels per scene pixel across the data pixel (so sub =
    ceil(subsample * data_pixel / scene_pixel)), each carrying 1 / sub^2 of
    the pixel's flux and weight, and deposited in the scene pixel its centre
    maps to. Light therefore spreads over the pixel's true footprint,
    rotated or not, instead of sitting at its centre.

    Template images are used if there are at least `min_templates` of them,
    otherwise every image (the point source is then in the stack).

    Returns (stack, count, n_used, used_templates): stack (H, W), count
    (H, W) = number of images with a valid pixel under each scene pixel,
    n_used = number of images stacked, used_templates = whether only
    templates were used. Where count is 0 the stack is 0.
    """
    data = np.asarray(data, dtype=float)
    weight = np.asarray(weight, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    is_template = np.asarray(is_template, dtype=bool)
    crpix, crtan = np.asarray(crpix, dtype=float), np.asarray(crtan, dtype=float)
    CD = cd_arcsec(CD)
    used_templates = int(is_template.sum()) >= min_templates
    use = np.where(is_template)[0] if used_templates else np.arange(len(data))
    if sky is None:
        sky = np.zeros(len(data))

    H, W = scene_shape
    num = np.zeros(H * W)
    den = np.zeros(H * W)
    count = np.zeros(H * W, dtype=int)
    for n in use:
        area = abs(np.linalg.det(CD[n]))  # arcsec^2 per data pixel
        data_pixel = np.sqrt(area)
        sub = int(np.ceil(subsample * data_pixel / pix_scale))
        valid = (~mask[n]) & np.isfinite(data[n]) & np.isfinite(weight[n]) & (weight[n] > 0)
        if not valid.any():
            continue
        rows, cols = np.nonzero(valid)
        w = weight[n][valid] / sub**2
        d = (data[n][valid] - sky[n]) / area  # surface brightness
        # subpixel centres within a pixel: offsets in (-0.5, 0.5)
        off = (np.arange(sub) + 0.5) / sub - 0.5
        dr, dc = np.meshgrid(off, off, indexing="ij")
        row_sub = (rows[:, None] + dr.ravel()[None, :]).ravel()  # (n_valid * sub^2,)
        col_sub = (cols[:, None] + dc.ravel()[None, :]).ravel()
        # pixel coordinates are (col, row); see the module docstring
        xy = CD[n] @ np.stack([col_sub - crpix[n][0], row_sub - crpix[n][1]]) + crtan[n][:, None]  # tangent plane, arcsec
        # scene pixel containing each subpixel centre: x along columns, y along rows
        c = np.rint((xy[0] - center[0]) / pix_scale + (W - 1) / 2).astype(int)
        r = np.rint((xy[1] - center[1]) / pix_scale + (H - 1) / 2).astype(int)
        inside = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        flat = (r * W + c)[inside]
        w_sub = np.repeat(w, sub**2)[inside]
        d_sub = np.repeat(d, sub**2)[inside]
        num_n = np.bincount(flat, weights=w_sub * d_sub, minlength=H * W)
        den_n = np.bincount(flat, weights=w_sub, minlength=H * W)
        num += num_n
        den += den_n
        count += den_n > 0
    stack = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    return stack.reshape(H, W), count.reshape(H, W), len(use), used_templates


def robust_noise(values, n_iter=5, clip=3.0):
    """Robust scatter of `values` about their median, iterating a sigma clip
    so that sources do not inflate it (1.4826 x MAD)."""
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    sigma = 1.4826 * np.median(np.abs(v - np.median(v)))
    for _ in range(n_iter):
        keep = np.abs(v - np.median(v)) < clip * max(sigma, 1e-30)
        if keep.sum() < 10:
            break
        v = v[keep]
        sigma = 1.4826 * np.median(np.abs(v - np.median(v)))
    return float(sigma)


def soft_threshold(f, count, k=3.0, width=1.0):
    """
    Blend f toward 0 below the noise: f * w with w = sigmoid((f - k s_i) / (width s_i)),
    s_i the noise measured on the fully covered pixels scaled by
    sqrt(count_max / count_i); pixels with no coverage go to 0.

    Returns (f_clean, sigma_full, fraction_zeroed) where fraction_zeroed is
    the fraction of covered pixels with w < 0.5.
    """
    f = np.asarray(f, dtype=float)
    count = np.asarray(count)
    full = count == count.max()
    sigma = robust_noise(f[full]) if full.any() else robust_noise(f)
    if not np.isfinite(sigma) or sigma <= 0:
        return f, sigma, 0.0
    s_i = sigma * np.sqrt(count.max() / np.maximum(count, 1))
    w = 1.0 / (1.0 + np.exp(-np.clip((f - k * s_i) / (width * s_i), -50, 50)))
    w = np.where(count > 0, w, 0.0)
    covered = count > 0
    frac = float(np.mean(w[covered] < 0.5)) if covered.any() else 1.0
    return f * w, sigma, frac


def gaussian_smooth(img, sigma):
    """Separable Gaussian smoothing of a 2-d array with zero padding
    (kernel truncated at 4 sigma), numpy only."""
    r = max(int(np.ceil(4.0 * sigma)), 1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    # explicit zero padding + "valid" keeps the output the image's size even
    # when the kernel is longer than an axis ("same" would not)
    conv = lambda v: np.convolve(np.pad(v, r), k, mode="valid")  # noqa: E731
    out = np.apply_along_axis(conv, 1, np.asarray(img, dtype=float))
    return np.apply_along_axis(conv, 0, out)


def fill_uncovered(f, count, sigma, max_iter=500, tol=1e-4):
    """
    Fill the pixels no image covers (count == 0) with a smooth extension of
    the covered ones: the image is Gaussian-smoothed (zero padded), the
    uncovered pixels take the smoothed values and the covered pixels are put
    back, repeated to a fixed point. A single pass leaves a step at the
    coverage edge (half the kernel sees empty pixels there); the fixed point
    is continuous at the edge and decays toward the array border, so a
    source cut by the edge of the data tails off instead of ending in a
    cliff that the prior reads as structure. The covered pixels are
    untouched. Returns (filled, n_iter); a no-op when everything is covered.
    """
    f = np.asarray(f, dtype=float)
    covered = np.asarray(count) > 0
    if covered.all() or sigma <= 0:
        return f.copy(), 0
    scale = max(float(np.max(np.abs(f[covered]))), 1e-30)
    out = f.copy()
    out[~covered] = 0.0
    for it in range(1, max_iter + 1):
        smooth = gaussian_smooth(out, sigma)
        new = np.where(covered, f, smooth)
        change = float(np.max(np.abs(new - out)))
        out = new
        if change < tol * scale:
            break
    return out, it


def covered_edge(uncovered):
    """Covered pixels with an uncovered 4-neighbour (the edge of the coverage)."""
    u = np.asarray(uncovered, dtype=bool)
    near = np.zeros_like(u)
    near[1:, :] |= u[:-1, :]
    near[:-1, :] |= u[1:, :]
    near[:, 1:] |= u[:, :-1]
    near[:, :-1] |= u[:, 1:]
    return near & ~u


def prior_transform(scene, scene_scale, transform, floor=0.0, pedestal=None, prior_scene_factor=1.0):
    """
    The scene (data units per arcsec^2) through the prior's flux transform,
    transform.soften(f, floor, pedestal) with f = scene / scene_scale *
    prior_scene_factor in the prior's units (nJy per prior pixel, times the
    factor the prior is shown) and the floor and pedestal its training
    images were softened with (build_prior.training_floor; pedestal None =
    the floor), back in the scene's units. Returns (softened scene, number
    of negative input pixels).
    """
    if pedestal is None:
        pedestal = floor
    f_prior = np.asarray(scene, dtype=float) / scene_scale * prior_scene_factor
    softened = np.asarray(transform.soften(f_prior, floor, pedestal), dtype=float) / prior_scene_factor
    # without a pedestal softplus underflows to exactly 0 for f / s < -745, and
    # log(0) = -inf would poison the start: floor at a negligible fraction of
    # the sky level
    sky = float(transform.soften(np.zeros(()), floor, pedestal))
    softened = np.maximum(softened, 1e-12 * sky / prior_scene_factor)
    return softened * scene_scale, int(np.sum(f_prior < 0))


def moffat_fwhm(n, Rd):
    """FWHM of a Moffat profile with index n and scale radius Rd (same units as Rd;
    AstroPhot's PSF Rd is in pixels of the image the PSF belongs to)."""
    return 2.0 * np.asarray(Rd, dtype=float) * np.sqrt(2.0 ** (1.0 / np.asarray(n, dtype=float)) - 1.0)


def moffat_enclosed(r, n, Rd):
    """Fraction of a circular Moffat's flux inside radius r."""
    return 1.0 - (1.0 + (r / Rd) ** 2) ** (1.0 - n)


def source_pixel_position(crpix, crtan, CD, position):
    """(col, row) of a tangent-plane position (x, y) in each image: the
    inverse of (x, y) = CD @ (col - crpix[0], row - crpix[1]) + crtan."""
    CD = cd_arcsec(CD)
    crpix, crtan = np.asarray(crpix, dtype=float), np.asarray(crtan, dtype=float)
    out = np.zeros((len(CD), 2))
    for n in range(len(CD)):
        out[n] = np.linalg.solve(CD[n], np.asarray(position, dtype=float) - crtan[n]) + crpix[n]
    return out


def aperture_fluxes(residual, weight, mask, crpix, crtan, CD, position, psf_n, psf_Rd, radius_factor=1.5, min_radius=2.5):
    """
    Aperture flux of a point source at tangent-plane `position` in every
    image of `residual` (data with the static scene and sky removed), in the
    data's flux units: the sum of the unmasked pixels within
    radius_factor x the Moffat FWHM of the source (at least `min_radius`
    pixels, so a sharp PSF still gets a few pixels), corrected by the
    fraction of a circular Moffat enclosed in that radius. psf_Rd is in
    pixels, as AstroPhot's PSF models have it. Returns (flux, error) with
    the error from the weights (1 / variance). Pixels the likelihood ignores
    (masked, or with zero / non-finite weight) are left out, so an epoch
    without a detection is consistent with zero within its error.
    """
    residual = np.asarray(residual, dtype=float)
    weight = np.asarray(weight, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    N, H, W = residual.shape
    CD = cd_arcsec(CD)
    pos = source_pixel_position(crpix, crtan, CD, position)
    rows, cols = np.mgrid[:H, :W]
    flux = np.zeros(N)
    err = np.zeros(N)
    for n in range(N):
        fwhm = float(moffat_fwhm(psf_n[n], psf_Rd[n]))  # pixels
        r_pix = max(radius_factor * fwhm, min_radius)
        usable = ~mask[n] & np.isfinite(residual[n]) & np.isfinite(weight[n]) & (weight[n] > 0)  # as the likelihood counts them
        inside = ((cols - pos[n, 0]) ** 2 + (rows - pos[n, 1]) ** 2 <= r_pix**2) & usable
        if not inside.any():
            continue
        enclosed = float(moffat_enclosed(r_pix, psf_n[n], psf_Rd[n]))
        flux[n] = residual[n][inside].sum() / enclosed
        w = weight[n][inside]
        var = np.where(w > 0, 1.0 / np.where(w > 0, w, 1.0), 0.0)
        err[n] = np.sqrt(var.sum()) / enclosed
    return flux, err


def difference_fluxes(data, weight, mask, is_template, crpix, crtan, CD, stack, pix_scale, center, position, sky_px, psf_n, psf_Rd,
                      mjd=None, radius_factor=1.0, match_factor=1.1, sub=3, psf_sub=5):
    """
    Initial point-source fluxes the way a difference-imaging pipeline gets
    them: the template (the raw stack of the template epochs, surface
    brightness on the scene grid, sky subtracted) is resampled into every
    epoch's pixel grid through its WCS, both the epoch and the template are
    PSF-matched to a common, slightly broader Gaussian (sigma_T =
    match_factor x the broadest epoch's Gaussian-equivalent sigma; the
    template's own width is the quadrature mean of the template epochs'),
    and on the difference (data - sky_px - template) the epoch's matched PSF
    (its circular Moffat, psf_n / psf_Rd in data pixels, smoothed by the same
    kernel as the data, unit flux) plus a flat background is fitted by
    weighted least squares to the pixels within radius_factor x the matched
    FWHM (at least 2.5 px) of the source. Fitting the matched Moffat rather
    than a Gaussian keeps the wings' flux: for a broad-winged PSF a Gaussian
    core of the same FWHM holds only half of it. The background term matters: in a broad-seeing epoch the PSF
    scatters light from outside the cutout (bright neighbours, the host's
    outskirts) across the whole cutout, which the template, built from
    sharper epochs' cutouts, cannot contain; a plain aperture sum takes it
    as flux (thousands of nJy at FWHM ~ 10 px in the mocks). sky_px (N,) is
    the per-pixel sky.
    Masked pixels are left out of the fit (and replaced by the template
    before the smoothing so they do not bleed in).

    Returns (flux, err, diff) with flux (N,) (zero on the templates), err
    the fit's formal error from the weights (the smoothing correlates the
    noise, so it is an underestimate), and diff (N, H, W) the matched
    difference images. A transient epoch whose flux is not positive takes
    the value linearly interpolated in `mjd` from the positive epochs (the
    difference-imaging light-curve convention); without `mjd`, or without
    any positive epoch, it takes its error.
    """
    from .align import resample_scene  # here, not at the top: align imports this module

    data = np.asarray(data, dtype=float)
    weight = np.asarray(weight, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    is_template = np.asarray(is_template, dtype=bool)
    psf_n, psf_Rd = np.asarray(psf_n, dtype=float), np.asarray(psf_Rd, dtype=float)
    fwhm_px = moffat_fwhm(psf_n, psf_Rd)
    sky_px = np.asarray(sky_px, dtype=float)
    CD = cd_arcsec(CD)
    N, H, W = data.shape
    sig = fwhm_px / 2.3548  # Gaussian-equivalent sigma per epoch, data px
    sig_template = np.sqrt(np.mean(sig[is_template] ** 2)) if is_template.any() else np.sqrt(np.mean(sig**2))
    sig_T = match_factor * max(sig.max(), sig_template)
    r_fit = max(radius_factor * 2.3548 * sig_T, 2.5)
    pos = source_pixel_position(crpix, crtan, CD, position)
    rows, cols = np.mgrid[:H, :W]
    flux, err = np.zeros(N), np.zeros(N)
    diff = np.zeros((N, H, W))
    for n in range(N):
        template = np.asarray(resample_scene(stack, crpix[n], crtan[n], CD[n], center, float(pix_scale), (H, W), sub=sub), dtype=float)
        img = data[n] - sky_px[n]
        usable = ~mask[n] & np.isfinite(img) & np.isfinite(weight[n]) & (weight[n] > 0)
        img = np.where(usable, img, template)  # masked pixels take the template: no bleed into the smoothing
        k_img = np.sqrt(max(sig_T**2 - sig[n] ** 2, 0.0))
        k_tmp = np.sqrt(max(sig_T**2 - sig_template**2, 0.0))
        img_m = gaussian_smooth(img, k_img) if k_img > 1e-3 else img
        tmp_m = gaussian_smooth(template, k_tmp) if k_tmp > 1e-3 else template
        diff[n] = img_m - tmp_m
        d2 = (cols - pos[n, 0]) ** 2 + (rows - pos[n, 1]) ** 2
        inside = (d2 <= r_fit**2) & usable
        if is_template[n] or inside.sum() < 3:
            continue
        # the epoch's Moffat integrated over each pixel (psf_sub x psf_sub
        # samples: a PSF of ~1 px FWHM evaluated at pixel centres alone
        # overstates its peak and the fitted flux comes out low)
        off = (np.arange(psf_sub) + 0.5) / psf_sub - 0.5
        dr, dc = np.meshgrid(off, off, indexing="ij")
        d2_sub = (cols[..., None] + dc.ravel() - pos[n, 0]) ** 2 + (rows[..., None] + dr.ravel() - pos[n, 1]) ** 2
        moffat = ((1.0 + d2_sub / psf_Rd[n] ** 2) ** (-psf_n[n])).mean(axis=-1)
        psf = gaussian_smooth(moffat, k_img) if k_img > 1e-3 else moffat
        psf = psf / psf.sum()
        A = np.stack([psf[inside], np.ones(int(inside.sum()))], 1)
        w = weight[n][inside]
        try:
            cov = np.linalg.inv(A.T @ (w[:, None] * A))
        except np.linalg.LinAlgError:
            continue
        beta = cov @ (A.T @ (w * diff[n][inside]))
        flux[n], err[n] = beta[0], np.sqrt(max(cov[0, 0], 0.0))
    sn = ~is_template
    bad = sn & ~(flux > 0)
    good = sn & (flux > 0)
    if bad.any():
        if mjd is not None and good.sum() >= 1:
            mjd = np.asarray(mjd, dtype=float)
            order = np.argsort(mjd[good])
            flux[bad] = np.interp(mjd[bad], mjd[good][order], flux[good][order])
        else:
            flux[bad] = np.where(err[bad] > 0, err[bad], 1.0)
    return flux, err, diff


def prepare_initial_scene(data, weight, mask, is_template, crpix, crtan, CD, scene_shape, pix_scale, center, *,
                          scene_scale, transform, floor=0.0, pedestal=None, prior_scene_factor=1.0, init_image=None, sky=None,
                          threshold_sigma=3.0, fill_sigma=0.0, min_templates=4, subsample=5):
    """
    The sampler's initial scene: `init_image` (data units per arcsec^2 on
    the scene grid) if given, else the drizzled template stack; then the
    soft threshold (None disables) and the prior's transform.

    Returns (scene, info) with info holding `count` (coverage per scene
    pixel), `raw` (the scene before threshold and transform), `noise` (the
    threshold's noise estimate) and `report` (lines for the log).
    """
    H, W = scene_shape
    report = []
    if init_image is not None:
        raw = np.asarray(init_image, dtype=float)
        if raw.shape != (H, W):
            raise ValueError(f"init_image has shape {raw.shape}, the scene grid is {(H, W)}")
        count = np.ones((H, W), dtype=int)
        report.append("initial scene supplied by the caller")
    else:
        raw, count, n_used, used_templates = stack_templates(
            data, weight, mask, is_template, crpix, crtan, CD, (H, W), pix_scale, center, sky,
            min_templates=min_templates, subsample=subsample,
        )  # fmt: skip
        covered = count > 0
        report.append(
            f"initial scene drizzled from {n_used} {'template' if used_templates else 'image (fewer than ' + str(min_templates) + ' templates: all images, point source included)'}"
            f"{'s' if used_templates and n_used != 1 else ''} on the scene grid ({subsample} subpixels per scene pixel): "
            f"coverage {int(count.max())} images at most, "
            f"{100 * (1 - covered.mean()):.0f}% of the scene (the PSF margin) outside every image"
            + (f"; per-image border sky median {np.median(sky):.3g} (range [{np.min(sky):.3g}, {np.max(sky):.3g}]) subtracted" if sky is not None else "")
        )
    scene = raw.copy()
    noise = np.nan
    if threshold_sigma is not None:
        scene, noise, frac = soft_threshold(scene, count, threshold_sigma)
        report.append(
            f"soft threshold at {threshold_sigma:g} x the init's own noise ({noise:.3g} data units/arcsec^2 = "
            f"{noise / scene_scale:.3g} nJy/prior px): {100 * frac:.0f}% of the covered pixels start on the sky pedestal"
        )
    uncovered = count == 0
    if fill_sigma and uncovered.any():
        scene, n_iter = fill_uncovered(scene, count, fill_sigma)
        report.append(
            f"{int(uncovered.sum())} uncovered pixels filled by Gaussian relaxation (sigma {fill_sigma:g} scene px, "
            f"{n_iter} iterations): their median is {np.median(scene[uncovered]):.3g} data units/arcsec^2, "
            f"the covered edge's median {np.median(scene[covered_edge(uncovered)]):.3g}"
        )
    if pedestal is None:
        pedestal = floor
    scene, n_neg = prior_transform(scene, scene_scale, transform, floor, pedestal, prior_scene_factor)
    sky_level = float(transform.soften(np.zeros(()), floor, pedestal))
    report.append(
        f"initial scene through the prior's transform (softening {transform.softening:g} nJy/prior px, training sky floor "
        f"{floor:.3g}, pedestal {pedestal:.3g}: zero flux lands at {sky_level:.3g} nJy/prior px, log I {np.log(sky_level):.2f}"
        + (f", prior scene factor {prior_scene_factor:g}: {sky_level / prior_scene_factor:.3g} in scene units" if prior_scene_factor != 1 else "")
        + f"): {n_neg} of {scene.size} pixels were negative; log I now in [{np.log(scene.min() / scene_scale):.2f}, {np.log(scene.max() / scene_scale):.2f}]"
    )
    return scene, {"count": count, "raw": raw, "noise": noise, "report": report}
