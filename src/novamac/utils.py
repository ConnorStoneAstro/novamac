import json
import logging
import sys
from pathlib import Path
from time import time

import numpy as np

logger = logging.getLogger("novamac")


def log(*args):
    """Log a line through the "novamac" logger (INFO). `enable_console_logging`
    turns the logger into timestamped, flushed prints, the right thing for
    SLURM logs (python buffers stdout when it is redirected to a file)."""
    logger.info(" ".join(str(a) for a in args))


def enable_console_logging(level=logging.INFO, stream=None):
    """Attach one timestamped stdout handler to the "novamac" logger (idempotent)."""
    logger.setLevel(level)
    for h in logger.handlers:
        if getattr(h, "_novamac_console", False):
            return
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S"))
    handler._novamac_console = True
    logger.addHandler(handler)
    logger.propagate = False


class Timer:
    """Context manager that times a block, logs the elapsed time and records
    it in `timings[name]` (a dict you can later dump to JSON).

        with Timer("warmup", timings):
            ...
    """

    def __init__(self, name: str, timings: dict | None = None, quiet: bool = False):
        self.name = name
        self.timings = timings
        self.quiet = quiet

    def __enter__(self):
        self.start = time()
        return self

    def __exit__(self, *exc):
        self.elapsed = time() - self.start
        if self.timings is not None:
            self.timings[self.name] = self.timings.get(self.name, 0.0) + self.elapsed
        if not self.quiet:
            log(f"{self.name}: {self.elapsed:.1f} s")


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=_json_default))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def get_fluxes(model):
    """
    Extract the fluxes for the point sources from a model as constructed with
    `build_likelihood_model`. The fluxes are organized in the same order
    as the input data, so that they can be directly compared to the observed
    fluxes.
    Returns:
      - fluxes: A numpy array of shape (P, N) containing the fluxes for each point source in each image.
    """
    return np.stack(
        tuple(
            model.models[f"ps_batch_model_{p}"].model.flux.npvalue
            for p in range(model.meta.shapes["P"])
        ),
        axis=0,
    )  # shape (P, N)


def _clipped_polyfit(x, y, keep, degree, n_iter, clip):
    """Least-squares polynomial of y against x over the pixels of `keep`, with
    iterated sigma clipping of the residuals. Returns (coefficients, highest
    order first, the residuals of every pixel, the pixels kept)."""
    keep = keep.copy()
    for it in range(n_iter + 1):
        coef = np.polyfit(x[keep], y[keep], degree)
        resid = y - np.polyval(coef, x)
        if it < n_iter:
            keep &= np.abs(resid) < clip * max(1.4826 * np.median(np.abs(resid[keep])), 1e-12 * np.median(y[keep]))
    return coef, resid, keep


def fit_noise_model(data, variance, mask=None, n_iter=3, clip=5.0):
    """
    The noise model of each image from its variance plane: the straight line
    variance = floor + gain * data over the usable pixels (least squares with
    iterated sigma clipping), for data that hold the sky. A pipeline variance
    plane built from the pixel values (read noise^2 + counts / gain) is this
    line exactly, pixel by pixel, so the fit returns the read-noise floor and
    the data units per electron whatever the noise in the pixels.

    data, variance (N, H, W), mask (N, H, W) True for pixels to leave out.
    Returns (floor (N,), gain (N,), scatter (N,), curvature (N,)).

    scatter is the rms of the kept pixels' variance about the line over their
    median variance. It is ~0 for a plane built from the pixel values with one
    read noise and gain, and a fraction of a percent for one with per-pixel
    calibrations; a plane that follows a smooth or noiseless image instead
    scatters about the line and its fitted slope is too shallow (the noise of
    the data is in the abscissa), so give that plane's floor and gain directly.

    curvature is the second-order term of a parabola fitted the same way, as
    the amount it moves the variance across the range of the data, over the
    median variance (signed). It is 0 for a response that is linear in the
    flux; in one image it is as noisy as the scatter, so judge it over the
    images.
    """
    data, variance = np.asarray(data, dtype=float), np.asarray(variance, dtype=float)
    N = data.shape[0]
    floor, gain, scatter, curvature = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
    for n in range(N):
        x, y = data[n].ravel(), variance[n].ravel()
        keep = np.isfinite(x) & np.isfinite(y) & (y > 0)
        if mask is not None:
            keep &= ~np.asarray(mask[n], dtype=bool).ravel()
        (b, a), resid, kept = _clipped_polyfit(x, y, keep, 1, n_iter, clip)
        floor[n], gain[n], scatter[n] = a, b, np.sqrt(np.mean(resid[kept] ** 2)) / np.median(y[kept])
        # the parabola about the data's median (the second-order coefficient does not depend on the origin)
        coef, _, kept = _clipped_polyfit(x - np.median(x[keep]), y, keep, 2, n_iter, clip)
        curvature[n] = coef[0] * np.ptp(x[kept]) ** 2 / np.median(y[kept])
    return floor, gain, scatter, curvature
