"""
Rubin (LSSTCam) visit images for novamac.

    from novamac.rubin import rubin_butler, sample_rubin_lightcurve
    butler = rubin_butler(token)                    # or any lsst.daf.butler.Butler with visit_image
    nm = sample_rubin_lightcurve(ra, dec, "r", (60855.0, 60885.0), butler=butler,
                                 prior="path/to/host_prior", out_dir="fits/sn1")

`sample_rubin_lightcurve` finds the visit images of one band that cover a
position, cuts a small cutout of each with its variance, mask, PSF model and
WCS (`collect_rubin_cutouts`), and runs `Novamac` on them with the basis PSF:
each epoch's Piff model at the position is projected onto the eigen-basis of
Rubin PSF models that ships with the package (`rubin_psf_basis`). The epochs
inside `time_window` hold the transient; `templates` says which of the others
are templates.

The Rubin pipelines (`lsst.daf.butler`, `lsst.images`) are needed for the
collection only, and are imported there: novamac does not depend on them. The
cutouts are written to `<out_dir>/<name>_cutouts.h5`, and a later call can take
that file (`cutouts=`) in place of the butler, so the collection can run where
the pipelines are installed and the sampling where the GPU is.

Conventions of the data, as the pipeline delivers them: pixels in nJy (AB
zero point 31.4) with the sky subtracted, variance in nJy^2 including the
photon noise of the sources, times as MJD (TAI) at mid-exposure, pixel
centres at integer coordinates.
"""

import contextlib
import logging
import os
from pathlib import Path

import h5py
import numpy as np

from .inference import Novamac
from .init_scene import data_pixel_scale
from .psf import load_psf_basis
from .utils import enable_console_logging, log

RUBIN_ZEROPOINT = 31.4  # AB zero point of nJy
RUBIN_PSF_BASIS = Path(__file__).parent / "data" / "rubin_psf_basis.npz"
# Width of the Gaussian prior of each basis coefficient about the projection of the pipeline's PSF model. Provisional:
# three times the pixel noise of a Piff model (about 1e-4 per coefficient of this basis), i.e. about 0.25% in PSF size
# and 0.004 in ellipticity, until fits of reserved stars say how far the pipeline's models are from the true PSF.
RUBIN_PSF_PRIOR_WIDTH = 3e-4
DP2_REPO = "https://data.lsst.cloud/api/butler/repo/dp2/butler.yaml"
DP2_COLLECTION = "LSSTCam/runs/DRP/DP2"
# Mask planes of a visit image whose pixels are not used
BAD_MASK_PLANES = ("BAD", "SATURATED", "SUSPECT", "INTERPOLATED", "COSMIC_RAY", "NO_DATA", "VIGNETTED", "UNMASKED_NAN")


def rubin_psf_basis(n_modes=None):
    """The eigen-basis of Rubin PSF models that ships with novamac, as
    psf.load_psf_basis returns it: {"mean": (25, 25), "modes": (K, 25, 25)}
    with the 40 leading modes, or the n_modes leading ones. It is a principal
    component analysis of Piff models of Data Preview 2 (effective PSFs at
    the detector's pixel scale, all bands together)."""
    return load_psf_basis(RUBIN_PSF_BASIS, n_modes=n_modes)


def rubin_butler(token=None, repo=DP2_REPO, collections=DP2_COLLECTION):
    """A Butler on the Rubin Science Platform's Butler server (Data Preview 2
    by default), usable from outside the platform. `token` is an RSP access
    token with the read:image scope, or the path of a file holding one; None
    leaves the authentication to the environment (inside the RSP, or with
    BUTLER_RUBIN_ACCESS_TOKEN already set)."""
    from lsst.daf.butler import Butler

    if token is not None:
        token = str(token)
        if os.path.isfile(os.path.expanduser(token)):
            token = Path(token).expanduser().read_text().strip()
        os.environ["BUTLER_RUBIN_ACCESS_TOKEN"] = token
    return Butler.from_config(repo, collections=collections)


def select_epochs(mjd, time_window, templates="outside", psf_fwhm=None, mag_lim=None, max_templates=20):
    """
    Which epochs a fit uses and which of them are templates.

      time_window (t0, t1)  MJD: the epochs with t0 <= mjd <= t1 hold the transient
      templates             "outside": every other epoch is a template;
                            (t0, t1): the epochs in this second window are, the rest are dropped;
                            None: no templates (only the epochs of time_window are used)
      max_templates         at most this many templates; None for no limit. The candidates are
                            ranked by psf_fwhm (the sharpest first) and separately by mag_lim
                            (the deepest first), and those whose worse rank of the two is
                            lowest are kept, so that a template is among the best in both
                            (ties: the lower sum of the ranks, then the earlier epoch). With
                            one of the two, by that rank; with neither, the first ones in time

    Returns (index, is_template): the indices of the epochs to use, in time
    order, and whether each is a template.
    """
    mjd = np.asarray(mjd, dtype=float)
    t0, t1 = (float(t) for t in time_window)
    if not t0 < t1:
        raise ValueError(f"time_window must be (start, end) in MJD with start < end, got {time_window}")
    transient = (mjd >= t0) & (mjd <= t1)
    if templates is None:
        template = np.zeros(len(mjd), dtype=bool)
    elif isinstance(templates, str):
        if templates != "outside":
            raise ValueError(f'templates must be "outside", a (start, end) window in MJD or None, got {templates!r}')
        template = ~transient
    else:
        s0, s1 = (float(t) for t in templates)
        if not s0 < s1 or (s0 <= t1 and s1 >= t0):
            raise ValueError(f"the template window {templates} must be (start, end) and not overlap time_window {time_window}")
        template = (mjd >= s0) & (mjd <= s1)
    chosen = np.flatnonzero(template)
    chosen = chosen[np.argsort(mjd[chosen], kind="stable")]
    if max_templates is not None and len(chosen) > max_templates:
        # the rank of each candidate in each quality, 0 for the best (a NaN ranks last)
        ranks = np.zeros((1, len(chosen)), dtype=int)
        qualities = [q for q in (psf_fwhm, None if mag_lim is None else -np.asarray(mag_lim, dtype=float)) if q is not None]
        if qualities:
            ranks = np.array([np.argsort(np.argsort(np.asarray(q, dtype=float)[chosen], kind="stable"), kind="stable") for q in qualities])
        chosen = chosen[np.lexsort((ranks.sum(0), ranks.max(0)))[: int(max_templates)]]  # by the worse rank, then the sum, then time
    index = np.concatenate([np.flatnonzero(transient), chosen])
    index = index[np.argsort(mjd[index], kind="stable")]
    return index, template[index]


def local_wcs(pixel_to_sky, x, y, ra, dec, step=0.5):
    """The linear WCS of an image about the pixel position (x, y) of the
    target at (ra, dec) (degrees), in novamac's form with the tangent point
    at the target: the matrix CD (2, 2), arcsec per pixel, with
    (east, north) = CD @ (column offset, row offset). `pixel_to_sky(x, y)`
    maps arrays of pixel positions to (ra, dec) in degrees; the derivatives
    are central differences over +-step pixels."""
    xs = x + step * np.array([1.0, -1.0, 0.0, 0.0])
    ys = y + step * np.array([0.0, 0.0, 1.0, -1.0])
    r, d = (np.radians(np.asarray(v, dtype=float)) for v in pixel_to_sky(xs, ys))
    r0, d0 = np.radians(ra), np.radians(dec)
    cosc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(r - r0)  # gnomonic projection about the target
    east = np.cos(d) * np.sin(r - r0) / cosc
    north = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(r - r0)) / cosc
    arcsec = np.degrees(1.0) * 3600.0 / (2 * step)
    return arcsec * np.array([[east[0] - east[1], east[2] - east[3]], [north[0] - north[1], north[2] - north[3]]])


@contextlib.contextmanager
def _quiet_clients():
    """Hold the loggers of the HTTP clients under a remote Butler at WARNING:
    they log every request and block read at INFO, and AstroPhot's logging
    setup (INFO on the root logger, to stdout) prints those lines."""
    loggers = [logging.getLogger(name) for name in ("httpx", "fsspec")]
    levels = [lg.level for lg in loggers]
    for lg in loggers:
        lg.setLevel(logging.WARNING)
    try:
        yield
    finally:
        for lg, level in zip(loggers, levels):
            lg.setLevel(level)


@_quiet_clients()
def collect_rubin_cutouts(butler, ra, dec, band, time_window=None, templates="outside", *, size=27, max_templates=20,
                          max_masked=0.2, collections=None, verbose=True):
    """
    Cutouts of every visit image of `band` that covers (ra, dec) (degrees,
    ICRS), with what novamac needs of each: `size` x `size` pixels centred
    on the pixel that holds the position.

    With time_window (and templates, max_templates: see select_epochs) only
    the epochs a fit with that window would use are read; None reads every
    visit, and the selection can be made later on the result. A visit is
    left out, and the reason logged, when the cutout does not fit in the
    detector or more than max_masked of its pixels are masked (the
    BAD_MASK_PLANES, or a variance that is not finite and positive).

    `butler` is an lsst.daf.butler.Butler that holds `visit_image`
    (rubin_butler makes one for the RSP); `collections` defaults to the
    butler's own, or Data Preview 2's when it has none.

    Returns a dict (save_rubin_cutouts writes it): data, variance (N, size,
    size) in nJy and nJy^2, mask (N, size, size) True for unused pixels, psf
    (N, h, w) the PSF model at the position (effective PSF on the detector's
    pixels, unit sum), crpix (N, 2) the position in each cutout (column,
    row), CD (N, 2, 2) arcsec per pixel towards (east, north), mjd (N,) TAI
    at mid-exposure, visit, detector (N,), psf_fwhm (N,) arcsec, mag_lim (N,)
    the limiting magnitude of the pipeline's summary statistics, sky_level
    (N,) the subtracted sky in nJy per pixel, and ra, dec, band.
    """
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from lsst.images import Box, Interval

    if verbose:
        enable_console_logging()
    say = log if verbose else (lambda *a: None)
    if size % 2 != 1:
        raise ValueError(f"size must be odd, got {size}")
    if collections is None and not butler.collections.defaults:
        collections = DP2_COLLECTION
    if band not in tuple("ugrizy"):
        raise ValueError(f"band must be one of u, g, r, i, z, y, got {band!r}")
    refs = butler.query_datasets(
        "visit_image", collections=collections, limit=None, with_dimension_records=True, order_by=["visit.timespan.begin"],
        where=f"band = '{band}' AND visit_detector_region.region OVERLAPS POINT({float(ra)!r}, {float(dec)!r})", explain=False,
    )  # fmt: skip
    if not refs:
        raise ValueError(f"no {band} visit_image covers ra {ra}, dec {dec}")
    spans = [r.dataId.records["visit"].timespan for r in refs]
    mjd = np.array([0.5 * (s.begin.tai.mjd + s.end.tai.mjd) for s in spans])
    say(f"{len(refs)} {band} visit images cover ra {ra:.5f}, dec {dec:.5f} (MJD {mjd.min():.2f} to {mjd.max():.2f})")
    fwhm = depth = None
    if time_window is not None:
        capped = max_templates is not None and templates is not None
        if capped:  # the seeing and depth of each visit, to rank the templates
            stats = [butler.get(r.makeComponentRef("summary_stats")) for r in refs]
            fwhm, depth = np.array([_psf_fwhm(s) for s in stats]), np.array([float(s.magLim) for s in stats])
        index, _ = select_epochs(mjd, time_window, templates, psf_fwhm=fwhm, mag_lim=depth, max_templates=max_templates)
        refs, mjd = [refs[i] for i in index], mjd[index]
        say(f"{len(refs)} of them selected by the time window {tuple(time_window)} and templates = {templates!r}")

    target = SkyCoord(float(ra) * u.deg, float(dec) * u.deg, frame="icrs")
    half = size // 2
    rows = []
    for ref, t in zip(refs, mjd):
        visit, detector = int(ref.dataId["visit"]), int(ref.dataId["detector"])
        projection = butler.get(ref.makeComponentRef("sky_projection"))
        full = butler.get(ref.makeComponentRef("bbox"))
        xy = projection.sky_to_pixel(target)
        x, y = float(xy.x), float(xy.y)
        if not (np.isfinite(x) and np.isfinite(y)):
            say(f"  visit {visit} detector {detector}: left out, the position does not map onto the detector")
            continue
        ix, iy = int(np.round(x)), int(np.round(y))
        if ix - half < full.x.start or ix + half + 1 > full.x.stop or iy - half < full.y.start or iy + half + 1 > full.y.stop:
            say(f"  visit {visit} detector {detector}: left out, the cutout does not fit in the detector (pixel {x:.1f}, {y:.1f})")
            continue
        box = Box(x=Interval(ix - half, ix + half + 1), y=Interval(iy - half, iy + half + 1))
        cut = butler.get(ref, parameters={"bbox": box})
        data = np.array(cut.image.array, dtype=np.float32)
        variance = np.array(cut.variance.array, dtype=np.float32)
        mask = ~(np.isfinite(data) & np.isfinite(variance) & (variance > 0))
        for plane in BAD_MASK_PLANES:
            if plane in cut.mask.schema.names:
                mask |= np.asarray(cut.mask.get(plane), dtype=bool)
        if mask.mean() > max_masked:
            say(f"  visit {visit} detector {detector}: left out, {100 * mask.mean():.0f}% of the cutout is masked")
            continue

        def pixel_to_sky(xs, ys, projection=projection):
            sky = projection.pixel_to_sky(x=xs, y=ys)
            return sky.ra.deg, sky.dec.deg

        psf = np.array(cut.psf.compute_kernel_image(x=x, y=y).array, dtype=np.float64)
        stats = cut.summary_stats
        rows.append(dict(
            data=np.where(mask, 0.0, data), variance=np.where(mask, np.inf, variance), mask=mask, psf=psf / psf.sum(),
            crpix=(x - (ix - half), y - (iy - half)), CD=local_wcs(pixel_to_sky, x, y, float(ra), float(dec)), mjd=t,
            visit=visit, detector=detector, psf_fwhm=_psf_fwhm(stats), mag_lim=float(stats.magLim), sky_level=_sky_level(stats),
        ))  # fmt: skip
    if not rows:
        raise ValueError(f"no usable {band} cutout at ra {ra}, dec {dec}")
    out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    out.update(ra=float(ra), dec=float(dec), band=str(band))
    say(f"{len(rows)} cutouts of {size} x {size} pixels; PSF FWHM {out['psf_fwhm'].min():.2f} to {out['psf_fwhm'].max():.2f} arcsec, "
        f"limiting magnitude {np.nanmin(out['mag_lim']):.2f} to {np.nanmax(out['mag_lim']):.2f}")
    return out


def _psf_fwhm(stats):
    """FWHM (arcsec) of the PSF from a visit image's summary statistics."""
    return float(2 * np.sqrt(2 * np.log(2)) * stats.psfSigma * stats.pixelScale)


def _sky_level(stats):
    """The sky level (nJy per pixel) that the pipeline subtracted, from a
    visit image's summary statistics: skyBg is in the detector's counts and
    zeroPoint is the magnitude of one count."""
    return float(stats.skyBg * 10 ** (-0.4 * (stats.zeroPoint - RUBIN_ZEROPOINT)))


_ARRAYS = ("data", "variance", "mask", "psf", "crpix", "CD", "mjd", "visit", "detector", "psf_fwhm", "mag_lim", "sky_level")


def save_rubin_cutouts(path, cutouts):
    """Write the dict of collect_rubin_cutouts to an HDF5 file."""
    with h5py.File(path, "w") as h:
        for k in _ARRAYS:
            h.create_dataset(k, data=np.where(np.isfinite(cutouts[k]), cutouts[k], 0.0) if k == "variance" else cutouts[k])
        for k in ("ra", "dec", "band"):
            h.attrs[k] = cutouts[k]
        h.attrs["zeropoint_ab_mag"] = RUBIN_ZEROPOINT
        h.attrs["flux_unit"] = "nJy"
    return path


def load_rubin_cutouts(path):
    """Read a file of save_rubin_cutouts back as the dict of collect_rubin_cutouts."""
    with h5py.File(path, "r") as h:
        out = {k: h[k][()] for k in _ARRAYS}
        out.update(ra=float(h.attrs["ra"]), dec=float(h.attrs["dec"]), band=str(h.attrs["band"]))
    out["mask"] = out["mask"].astype(bool)
    out["variance"] = np.where(out["mask"], np.inf, out["variance"])
    return out


def rubin_inputs(cutouts, time_window, templates="outside", *, max_templates=20, n_modes=None, psf_prior_width=RUBIN_PSF_PRIOR_WIDTH,
                 sky_fraction=0.01):
    """
    The keyword arguments of `Novamac` for a set of Rubin cutouts (the dict
    of collect_rubin_cutouts), everything but the prior and the output
    location: the epochs chosen by time_window and templates (select_epochs),
    the WCS with its tangent point at the target, a scene grid of three scene
    pixels per data pixel (scene_pixel_scale, whatever pixel the prior was
    trained on), the basis PSF (rubin_psf_basis with n_modes modes, the
    coefficients under a Gaussian prior of width psf_prior_width about the
    projection of each epoch's PSF model) and, the images being
    sky-subtracted, a Gaussian prior on each epoch's residual sky centred on
    zero with a width of sky_fraction of the sky level the pipeline
    subtracted (None: no prior on the sky).
    """
    index, is_template = select_epochs(
        cutouts["mjd"], time_window, templates, psf_fwhm=cutouts["psf_fwhm"], mag_lim=cutouts["mag_lim"], max_templates=max_templates
    )
    if not (~is_template).any():
        raise ValueError(f"no epoch of the cutouts lies in the time window {tuple(time_window)}")
    N = len(index)
    CD = np.asarray(cutouts["CD"], dtype=float)[index]
    inputs = dict(
        data=cutouts["data"][index], variance=cutouts["variance"][index], mask=cutouts["mask"][index], is_template=is_template,
        crpix=np.asarray(cutouts["crpix"], dtype=float)[index], crtan=np.zeros((N, 2)), crval=np.array([cutouts["ra"], cutouts["dec"]]),
        CD=CD, psf_images=cutouts["psf"][index], psf_basis=rubin_psf_basis(n_modes), psf_upsample=3, ps_upsample=9,
        scene_pixel_scale=data_pixel_scale(CD) / 3, zeropoint=RUBIN_ZEROPOINT, ps_center=np.zeros((1, 2)), band=cutouts["band"],
        mjd=cutouts["mjd"][index],
        prior_widths={"psf_basis": psf_prior_width},
    )  # fmt: skip
    if sky_fraction is not None:
        pixel_area = np.abs(np.linalg.det(CD))  # arcsec^2
        inputs["sky_err"] = sky_fraction * np.asarray(cutouts["sky_level"], dtype=float)[index] / pixel_area
    return inputs


def sample_rubin_lightcurve(ra, dec, band, time_window, *, prior=None, butler=None, cutouts=None, templates="outside",
                            max_templates=20, size=27, collections=None, n_modes=None,
                            psf_prior_width=RUBIN_PSF_PRIOR_WIDTH, sky_fraction=0.01, out_dir=".", name=None, plot=True,
                            **novamac_args):
    """
    The light curve of a transient at (ra, dec) (degrees, ICRS) from Rubin
    visit images of one band: collects the cutouts, samples the posterior
    with `Novamac` and writes its products and plots.

      time_window (t0, t1)  MJD (TAI) of the epochs that hold the transient
      templates             the epochs without it: "outside" (every other visit, the default), a second
                            (t0, t1) window, or None for no templates (select_epochs)
      max_templates         at most this many templates, those among the best in both seeing and depth
                            (select_epochs; None: all)
      prior                 host prior checkpoint directory, or a loaded host_prior.Prior; None for the
                            fallback Gaussian-field prior (grf_prior.py)
      butler                an lsst.daf.butler.Butler that holds visit_image (rubin_butler makes one), or
      cutouts               the cutouts of an earlier collection in place of the butler: the path of a
                            <name>_cutouts.h5 file or the dict of collect_rubin_cutouts, for this
                            position and band
      size                  side of the cutouts, pixels (odd)
      n_modes               modes of the PSF basis (default: all 40 of rubin_psf_basis)
      psf_prior_width       prior width of each PSF coefficient about the pipeline's PSF model
      sky_fraction          prior width of the residual sky, as a fraction of the subtracted sky level
      out_dir, name         where the products go and their prefix (default rubin_<ra>_<dec>_<band>)
      plot                  write every diagnostic figure after sampling

    Any other keyword goes to `Novamac` (constructor arguments such as
    prior_pixel_scale, or sampler settings), and takes precedence over what
    rubin_inputs sets. Returns the `Novamac` object after sampling; the
    light curve is in its products (products.collect_fluxes) and plots.
    """
    name = name or f"rubin_{ra:.5f}_{dec:+.5f}_{band}"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (butler is None) == (cutouts is None):
        raise ValueError("give exactly one of butler and cutouts")
    if cutouts is None:
        cutouts = collect_rubin_cutouts(
            butler, ra, dec, band, time_window, templates, size=size, max_templates=max_templates, collections=collections,
            verbose=novamac_args.get("verbose", True),
        )  # fmt: skip
        save_rubin_cutouts(out_dir / f"{name}_cutouts.h5", cutouts)
    elif not isinstance(cutouts, dict):
        cutouts = load_rubin_cutouts(cutouts)
    offset = 3600 * np.hypot((cutouts["ra"] - ra) * np.cos(np.radians(dec)), cutouts["dec"] - dec)
    if offset > 0.01 or cutouts["band"] != band:
        raise ValueError(
            f"the cutouts are for ra {cutouts['ra']}, dec {cutouts['dec']}, band {cutouts['band']}: not this position and band"
        )
    inputs = rubin_inputs(
        cutouts, time_window, templates, max_templates=max_templates, n_modes=n_modes, psf_prior_width=psf_prior_width,
        sky_fraction=sky_fraction,
    )  # fmt: skip
    widths = {**inputs.pop("prior_widths"), **novamac_args.pop("prior_widths", {})}
    nm = Novamac(prior=prior, out_dir=out_dir, name=name, prior_widths=widths, **{**inputs, **novamac_args})
    nm.sample()
    if plot:
        nm.plot_all()
    return nm
