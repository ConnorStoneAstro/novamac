"""
Figures of a finished or still running run, made from the products on disk
(products.py). Every function takes the Novamac instance and writes its
files next to the products. Steps are counted through the whole run: the
tether phase (one step is one cycle; every chain walks down the ladder of
noise levels at its own pace) and then the hold (HMC on the posterior at
t = 0, whose states from draws_from_step on are the posterior draws).

  {name}_sample_progress.pdf   against step, with the tether levels, the
                               block releases, the hold and the first draw
                               marked: log density; log likelihood and log
                               prior; acceptance and step size; likelihood
                               against prior score on the scene; the level
                               of every chain and the mass matrix;
                               divergences
  {name}_sample_scene.pdf      the clean scene x (pixelated host, log scale)
                               at saved states through the run, one row per
                               chain, the point source position marked
  {name}_sample_tweedie.pdf    the prior's estimate of the clean scene at
                               the same states: exp(z + rho^2 score(z)) in
                               the tether phase, the denoised scene x is
                               tied to
  {name}_sample_fluxes.pdf     light curve from every saved state, the
                               reference light curve overlaid, the posterior
                               draws highlighted
  {name}_sample_flux_trace.pdf point-source flux of each non-template image
                               vs saved step
  {name}_sample_alignment_trace.pdf  image alignment offsets dx, dy (arcsec,
                               one line per image) and the point source
                               centre vs saved step
  {name}_sample_nuisance_trace.pdf   scene scale, per-image sky level and
                               PSF n, FWHM, e1, e2 vs saved step
and, at one saved state (the last of chain 0 by default), the image-level
fit diagnostics:
  {name}_fit_fluxes.pdf, {name}_fit_target_shifts.pdf, {name}_core_pix_{linear,log}.png,
  {name}_residual_histogram.pdf, {name}_target.pdf, {name}_fit_model.pdf, {name}_fit_residual.pdf,
  {name}_fit_psf.pdf (every epoch's PSF model in its upsampled space, one
  linear colour scale from zero, with the flux fraction in the outermost
  pixel ring: large values mean the PSF footprint clips the wings)
"""

import traceback

import astrophot as ap
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .products import (  # noqa: E402
    collect_fluxes,
    draw_states,
    load_chain_state,
    likelihood_flux_moments,
    read_param_history,
    read_psf_history,
    read_scene_history,
    summarize_draws,
)
from .utils import Timer, get_fluxes, log  # noqa: E402

CHAIN_COLORS = ["tab:red", "tab:blue", "tab:green", "tab:orange", "tab:purple"]


def chain_color(c, n_chains):
    """Colour of chain c: the five named colours for a few chains, tab20 (20
    distinct colours) beyond that so a 16-chain run still tells chains apart."""
    if n_chains <= len(CHAIN_COLORS):
        return CHAIN_COLORS[c]
    return plt.get_cmap("tab20")(c % 20)


def chain_key(fig, n_chains, **kw):
    """One colour key for the whole figure: a figure-level legend of the chain colours."""
    handles = [plt.Line2D([], [], color=chain_color(c, n_chains), lw=2, label=f"chain {c}") for c in range(n_chains)]
    return fig.legend(handles=handles, ncol=min(n_chains, 8), fontsize=7, frameon=False, **kw)


def running_mean(x, window):
    """Running mean that ignores nan (nan where the window holds no finite value)."""
    window = max(1, min(window, len(x)))
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    num = np.convolve(np.where(ok, x, 0.0), np.ones(window), mode="same")
    den = np.convolve(ok.astype(float), np.ones(window), mode="same")
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def phase_marks(trace):
    """(step, label) of the run's boundaries: the start of every tether level
    (as the median chain reached it; each chain's own path is the level panel
    of the progress figure), the block releases, the start of the hold and
    the first posterior draw."""
    hold_start = int(trace["anneal_steps"])  # the trace's name for the length of the tether phase
    marks = [(hold_start, "hold (t=0)")]
    levels = zip(np.atleast_1d(trace["plateau_step"]), np.atleast_1d(trace["plateau_steps"]), np.atleast_1d(trace["plateau_t"]))
    for k, (start, length, t) in enumerate(levels):
        if length > 0:
            marks.append((int(start), f"level {k + 1} (t={float(t):.2f})"))
    if int(trace["draws_from_step"]) > hold_start:
        marks.append((int(trace["draws_from_step"]), "step sizes fixed: draws"))
    # blocks released in the same chunk share one label
    released = {}
    for name, t_rel, step in zip(trace["block_names"], trace["block_release_t"], trace["block_release_step"]):
        if step >= 0:
            released.setdefault((int(step), f"{t_rel:.2f}"), []).append(str(name))
    for (step, t_rel), names in released.items():
        marks.append((step, f"{', '.join(names)} released (t={t_rel})"))
    return sorted(marks)


def plot_progress(nm, trace=None):
    """The run against step, one line per chain; see the module docstring for
    the panels. Per-step quantities are drawn as recorded, per-chunk ones at
    the chunk ends."""
    trace = nm.load_trace() if trace is None else trace
    done = int(trace["steps_done"])
    if done == 0:
        log("no steps recorded yet, skipping progress plot")
        return None
    steps = np.arange(1, done + 1)
    n_chains = int(trace["num_chains"])
    n_chunks = int(np.sum(trace["chunk_step"] <= done))
    chunk_step = trace["chunk_step"][:n_chunks]
    si = {str(f): i for i, f in enumerate(trace["score_fields"])}

    fig, axes = plt.subplots(6, 1, figsize=(11, 18), sharex=True)
    ax_lp, ax_parts, ax_acc, ax_score, ax_level, ax_div = axes
    ax_prior = ax_parts.twinx()
    ax_eps = ax_acc.twinx()
    ax_cos = ax_score.twinx()
    ax_mass = ax_level.twinx()

    ratio = lambda a, b: np.where((a > 0) & (b > 0), a / np.where(b > 0, b, 1.0), np.nan)  # noqa: E731
    offset_in = "prior_offset_value" in trace
    ll0 = float(np.nanmedian(trace["loglik"][0, :n_chains]))
    lp0 = float(np.nanmedian(trace["logprior"][0, :n_chains]))
    for c in range(n_chains):
        color = chain_color(c, n_chains)
        ax_lp.plot(steps, trace["logdensity"][:done, c], lw=0.8, color=color)
        # change since the first step (one baseline for all chains, the median
        # over chains at step 0, so the chains compare): the absolute values
        # are dominated by constants and the prior's 1/sigma scaling and tell
        # nothing by eye. The per-step log L is the one the kernel evaluates,
        # with the tether's extra variance until the hold, so it does not
        # compare between levels; the plain log L at the chunk ends (dash-dot)
        # does, and is the curve that shows the fit improving down the ladder.
        ax_parts.plot(steps, trace["loglik"][:done, c] - ll0, lw=0.8, color=color)
        ax_parts.plot(chunk_step, trace["chunk_loglik"][:n_chunks, c] - ll0, lw=0.6, ls="-.", color=color)
        ax_prior.plot(steps, trace["logprior"][:done, c] - (0.0 if offset_in else lp0), lw=0.8, ls="--", color=color)
        ax_acc.plot(steps, running_mean(trace["accept_prob"][:done, c], 64), lw=0.8, color=color)
        ax_eps.plot(chunk_step, trace["step_size"][:n_chunks, c], lw=0.8, ls=":", color=color)
        an = trace["accept_prob_nuis"][:done, c]
        if np.any(np.isfinite(an)):
            ax_acc.plot(steps, running_mean(an, 64), lw=0.8, ls="-.", color=color)
            ax_eps.plot(chunk_step, trace["step_size_nuis"][:n_chunks, c], lw=0.6, ls="--", color=color)
        if "gibbs_accept" in trace:
            ga = trace["gibbs_accept"][:n_chunks, c]
            ok = np.isfinite(ga)
            ax_acc.scatter(chunk_step[ok], ga[ok], s=6, marker="^", color=color, alpha=0.6)
        sc = trace["scores"][:n_chunks, c]
        # what drives the scene: |likelihood score| / |prior score| on the scene block
        ax_score.plot(chunk_step, ratio(sc[:, si["lik_mnorm_scene"]], sc[:, si["prior_mnorm_scene"]]), lw=0.8, color=color)
        ax_score.plot(chunk_step, ratio(sc[:, si["lik_norm_scene"]], sc[:, si["prior_norm_scene"]]), lw=0.8, ls="--", color=color)
        ax_cos.plot(chunk_step, sc[:, si["cos_scene"]], lw=0.6, ls=":", color=color)
        if "chunk_level" in trace:
            # the chains share levels, so each is drawn slightly off its level to stay visible
            level = trace["chunk_level"][:n_chunks, c].astype(float)
            level = np.where(level >= 0, level + 1 + 0.5 * (c / max(n_chains - 1, 1) - 0.5), np.nan)
            ax_level.step(chunk_step, level, where="pre", lw=0.8, color=color)
        div_steps = steps[trace["divergent"][:done, c]]
        ax_div.plot(div_steps, np.full(len(div_steps), c), "|", color=color, ms=10)

    # the labels that take three lines are set smaller so they stay within their panel
    ax_lp.set_ylabel("log density\ntether: of (x, z) at the chain's level\nhold: posterior", fontsize=8)
    ax_parts.set_ylabel("log L - median chains log L(step 0)\nsolid: as sampled (tether: softened)\ndash-dot: plain, at the chunk ends", fontsize=8)
    ax_prior.set_ylabel("log prior relative to a typical\nnoised scene (dashed)" if offset_in else "log prior - median chains log prior(step 0)\n(dashed)")
    ax_acc.set_ylabel("acceptance (running mean)\nscene solid, non-scene dash-dot,\nGibbs fraction of images triangles", fontsize=8)
    ax_acc.set_ylim(0, 1)
    ax_eps.set_ylabel("step size\nscene dotted, non-scene dashed")
    ax_eps.set_yscale("log")
    ax_score.axhline(1.0, color="k", lw=0.5)
    ax_score.set_ylabel("scene |score L| / |score prior|\nof the posterior at t = 0\nmetric-weighted solid, raw dashed", fontsize=8)
    ax_score.set_yscale("log")
    ax_cos.set_ylabel("cos(score_L, score_prior) (dotted)")
    ax_cos.set_ylim(-1, 1)
    # the level of every chain (solid, left; downwards = down the ladder) and
    # the mass matrix's block medians (dotted, right)
    n_levels = len(np.atleast_1d(trace["plateau_t"]))
    ax_level.set_ylim(n_levels + 0.5, 0.5)
    ax_level.set_yticks(range(1, n_levels + 1))
    ax_level.set_ylabel("tether level of each chain (solid)\n1 = largest noise level")
    for name in ["scene"] + [str(n) for n in trace["block_names"]]:
        idx = trace["scene_idx"] if name == "scene" else trace[f"block_idx_{name}"]
        med = np.full(n_chunks, float(np.median(trace["inv_mass0"][idx])))
        ax_mass.plot(chunk_step, med, lw=0.8, ls=":", label=name)
    ax_mass.set_yscale("log")
    ax_mass.set_ylabel("inv_mass0 block median (dotted)")
    ax_mass.legend(loc="upper right", fontsize=7, ncol=3)
    ax_div.set_ylabel("divergent transitions")
    ax_div.set_yticks(range(n_chains))
    ax_div.set_yticklabels([f"chain {c}" for c in range(n_chains)])
    ax_div.set_ylim(-0.5, n_chains - 0.5)
    ax_div.set_xlabel("step (tether cycles, then the hold's HMC steps)")

    for step, label in phase_marks(trace):
        for ax in axes:
            ax.axvline(step, color="k", ls=":", lw=0.6)
        ax_lp.text(step, ax_lp.get_ylim()[1], label, fontsize=7, va="top", ha="right", rotation=90)

    # title and the chain colour key sit right above the first panel
    ax_lp.set_title(f"{nm.name}: sampling progress", pad=24)
    chain_key(fig, n_chains, loc="lower center", bbox_to_anchor=(0.5, 1.0), bbox_transform=ax_lp.transAxes)
    path = nm.files.figure("sample_progress")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _trace_panel(ax, saved_step, series, n_chains, trace, ylabel, log_scale=False, band=None):
    """series[c]: (n_saved, k) lines for chain c, drawn like the flux traces
    (one line per image, chain colour, the run's boundaries marked); `band` =
    (lo, hi) shades a reference range."""
    if band is not None:
        ax.axhspan(band[0], band[1], color="0.9", zorder=0)
    for c in range(n_chains):
        color = chain_color(c, n_chains)
        arr = np.asarray(series[c])
        for k in range(arr.shape[1]):
            ax.plot(saved_step[: arr.shape[0]], arr[:, k], lw=0.6, color=color, alpha=0.5)
        ax.plot([], [], color=color, label=f"chain {c}")
    for step, _ in phase_marks(trace):
        ax.axvline(step, color="k", ls=":", lw=0.6)
    if log_scale:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)


def plot_lightcurve(nm, fluxes=None, trace=None):
    """Flux vs MJD (or image index) for every saved state; the posterior
    draws (products.draw_states) are highlighted, the states before them are
    grey. The reference light curve, if given, is overlaid."""
    trace = nm.load_trace() if trace is None else trace
    n_chains = int(trace["num_chains"])
    fluxes = collect_fluxes(nm.files, n_chains) if fluxes is None else fluxes
    n_chains, n_saved, P, N = fluxes.shape
    keep = ~nm.is_template
    final = draw_states(trace)[:n_saved]
    x = np.arange(N) if nm.mjd is None else nm.mjd
    paths = []
    for p in range(P):
        fig, ax = plt.subplots(figsize=(8, 5))
        for c in range(n_chains):
            color = chain_color(c, n_chains)
            for k in np.where(~final)[0]:
                ax.scatter(x[keep], fluxes[c, k, p, keep], s=4, c="0.6", alpha=0.3, lw=0)
            for k in np.where(final)[0]:
                ax.scatter(x[keep], fluxes[c, k, p, keep], s=12, color=color, alpha=0.8, lw=0)
            ax.scatter([], [], color=color, label=f"chain {c} (posterior draws)")
        ax.scatter([], [], c="0.6", label="earlier states")
        if nm.reference_flux is not None:
            ax.scatter(x[keep], nm.reference_flux[keep], c="k", marker="x", label="reference", zorder=5)
        ax.set_yscale("log")
        ax.set_xlabel("MJD" if nm.mjd is not None else "image")
        ax.set_ylabel("Flux")
        ax.set_title(f"{nm.name}: point source {p} light curve")
        ax.legend()
        path = nm.files.figure("sample_fluxes" + ("" if p == 0 else f"_ps{p}"))
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def plot_flux_traces(nm, fluxes=None, trace=None):
    """Flux of each non-template image against saved step, the run's
    boundaries marked."""
    trace = nm.load_trace() if trace is None else trace
    n_chains = int(trace["num_chains"])
    fluxes = collect_fluxes(nm.files, n_chains) if fluxes is None else fluxes
    n_chains, n_saved, P, N = fluxes.shape
    saved_step = trace["saved_step"][:n_saved]
    keep = np.where(~nm.is_template)[0]
    paths = []
    for p in range(P):
        fig, ax = plt.subplots(figsize=(10, 5))
        for c in range(n_chains):
            color = chain_color(c, n_chains)
            for n in keep:
                ax.plot(saved_step, fluxes[c, :, p, n], lw=0.6, color=color, alpha=0.5)
            ax.plot([], [], color=color, label=f"chain {c}")
        for step, label in phase_marks(trace):
            ax.axvline(step, color="k", ls=":", lw=0.6)
        ax.set_yscale("log")
        ax.set_xlabel("step")
        ax.set_ylabel("Flux (one line per non-template image)")
        ax.set_title(f"{nm.name}: point source {p} flux traces")
        ax.legend()
        path = nm.files.figure("sample_flux_trace" + ("" if p == 0 else f"_ps{p}"))
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def plot_parameter_traces(nm, trace=None):
    """
    Per-image nuisance parameters against saved step, one line per image per
    chain, in the style of the flux traces:
      {name}_sample_alignment_trace.pdf  image alignment offsets dx, dy (crtan minus
                                         the input WCS, arcsec; grey band = one
                                         data pixel) and the point source centre
      {name}_sample_nuisance_trace.pdf   scene scale, sky level and the PSF's sampled
                                         coordinates: n, FWHM, e1, e2 of the Moffat, or
                                         the first four coefficients of the basis PSF
    """
    trace = nm.load_trace() if trace is None else trace
    n_chains = int(trace["num_chains"])
    names = nm.target_names
    crtan0 = nm.crtan
    data_pix = nm.data_pixel_scale
    P = nm.n_sources
    with h5py.File(nm.files.chains, "r") as h5:
        rp = lambda suffix: read_param_history(h5, suffix, n_chains)  # (saved, chains, ...)  # noqa: E731
        crtan = np.stack([rp(f"images/{name}/crtan/value") for name in names], axis=2)  # (saved, chains, N, 2)
        centre_all = np.concatenate([rp(f"ps_batch_model_{p}/model/center/value") for p in range(P)], axis=2)
        sky_all = rp("sky_batch_model/model/I0/value")
        scale_all = rp("pixelated_batch_model/model/scale/value")[:, :, None]
        psf_all = read_psf_history(h5, n_chains)
    # per chain, as the trace panels take them
    align = [crtan[:, c] - crtan0[None] for c in range(n_chains)]
    centre = [centre_all[:, c] for c in range(n_chains)]
    sky = [sky_all[:, c] for c in range(n_chains)]
    scale = [scale_all[:, c] for c in range(n_chains)]
    psf = {k: [v[:, c] for c in range(n_chains)] for k, v in psf_all.items()}
    saved_step = trace["saved_step"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    _trace_panel(axes[0], saved_step, [a[:, :, 0] for a in align], n_chains, trace, "dx [arcsec]", band=(-data_pix / 2, data_pix / 2))
    _trace_panel(axes[1], saved_step, [a[:, :, 1] for a in align], n_chains, trace, "dy [arcsec]", band=(-data_pix / 2, data_pix / 2))
    _trace_panel(axes[2], saved_step, centre, n_chains, trace, "point source centre x, y [arcsec]")
    axes[0].set_title(f"{nm.name}: image alignment offsets (one line per image; grey = one data pixel) and point source centre")
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("step")
    p1 = nm.files.figure("sample_alignment_trace")
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(6, 1, figsize=(10, 16), sharex=True)
    _trace_panel(axes[0], saved_step, scale, n_chains, trace, "scene scale (model = scale x I)")
    _trace_panel(axes[1], saved_step, sky, n_chains, trace, "sky level [data units / arcsec^2]")
    if "coef" in psf:  # the basis PSF: (saved, N, K) per chain
        for k, ax in enumerate(axes[2:]):
            if k < psf["coef"][0].shape[-1]:
                _trace_panel(ax, saved_step, [v[:, :, k] for v in psf["coef"]], n_chains, trace, f"PSF coefficient {k}")
            else:
                ax.axis("off")
    else:
        _trace_panel(axes[2], saved_step, psf["n"], n_chains, trace, "PSF n")
        _trace_panel(axes[3], saved_step, psf["fwhm"], n_chains, trace, "PSF FWHM [data px]")
        _trace_panel(axes[4], saved_step, psf["e1"], n_chains, trace, "PSF e1")
        _trace_panel(axes[5], saved_step, psf["e2"], n_chains, trace, "PSF e2")
    axes[0].set_title(f"{nm.name}: scene scale, per-image sky and PSF traces (one line per image)")
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("step")
    p2 = nm.files.figure("sample_nuisance_trace")
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    return [p1, p2]


def _pick_states(n_saved, max_panels):
    return np.unique(np.round(np.linspace(0, n_saved - 1, min(max_panels, n_saved))).astype(int))


def _panel_grid(nm, images, pick, saved_step, saved_t, scales, vmin, vmax, title, what, marks=None):
    """images (chains, n_saved, H, W) in physical flux, shown at the picked
    states (log10, common colour scale), one row per chain. The column
    titles give the step and the median chain's diffusion time, and each
    panel's scene scale when `scales` (chains, n_saved) is given. `marks`
    (chains, n_saved, P, 2) are point-source positions in scene pixels (col,
    row) at each saved state, drawn as small open circles (thin, translucent,
    so the scene underneath stays visible)."""
    n_chains = images.shape[0]
    n_cols = len(pick)
    fig, axes = plt.subplots(n_chains, n_cols, figsize=(1.6 * n_cols, 1.8 * n_chains + 0.6), squeeze=False)
    for c in range(n_chains):
        for ax, k in zip(axes[c], pick):
            img = np.log10(np.clip(images[c, k], 1e-30, None))
            # interpolation="none": the PDF carries the array itself; any
            # resampling (matplotlib's default) adds moire at the beat period
            ax.imshow(img, cmap="inferno", origin="lower", vmin=vmin, vmax=vmax, interpolation="none")
            if marks is not None and k < marks.shape[1]:
                ax.plot(marks[c, k, :, 0], marks[c, k, :, 1], ls="none", marker="o", ms=3.5, mfc="none", mec="w", mew=0.4, alpha=0.7)
                ax.set_xlim(-0.5, img.shape[1] - 0.5)
                ax.set_ylim(-0.5, img.shape[0] - 0.5)
            ax.set_xticks([])
            ax.set_yticks([])
            label = f"step {int(saved_step[k])}\nt={saved_t[k]:.2f}\n" if c == 0 else ""
            if scales is not None:
                label += f"scale {float(scales[c][k]):.3g}"
            ax.set_title(label, fontsize=7)
        axes[c, 0].set_ylabel(f"chain {c}", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path = nm.files.figure(what)
    fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return path


def scene_pixel_marks(nm, centres, scene_shape):
    """Point-source centres (..., P, 2) in tangent-plane arcsec to scene
    pixel coordinates (..., P, 2) = (col, row): the pixelated model is
    centred on ps_center[0] with x along the columns and y along the rows
    (init_scene.py has the convention and its checks)."""
    H, W = scene_shape
    pix = nm.scene_pixel_scale
    cxy = nm.ps_center[0]
    col = (centres[..., 0] - cxy[0]) / pix + (W - 1) / 2
    row = (centres[..., 1] - cxy[1]) / pix + (H - 1) / 2
    return np.stack([col, row], axis=-1)


def _scene_states(nm, trace, max_panels):
    """The saved scenes, scales and point-source marks of every chain, the
    picked panels and the common colour scale shared by the scene and
    Tweedie figures."""
    n_chains = int(trace["num_chains"])
    P = nm.n_sources
    with h5py.File(nm.files.chains, "r") as h5:
        scenes = np.transpose(read_scene_history(h5), (1, 0, 2, 3))  # (chains, saved, H, W)
        scales = read_param_history(h5, "pixelated_batch_model/model/scale/value", n_chains).T  # (chains, saved)
        centres = np.stack([read_param_history(h5, f"ps_batch_model_{p}/model/center/value", n_chains) for p in range(P)], axis=2)
    n_saved = scenes.shape[1]
    marks = scene_pixel_marks(nm, np.transpose(centres, (1, 0, 2, 3)), scenes.shape[-2:])  # (chains, saved, P, 2)
    pick = _pick_states(n_saved, max_panels)
    # common log colour scale from the last saved states, so every state is
    # shown on the scale of the galaxy the run arrives at
    final = np.log10(np.clip(scenes[:, -1], 1e-30, None))
    vmin, vmax = np.percentile(final, [1, 99.8])
    return scenes, scales, marks, pick, vmin, vmax


def plot_scenes(nm, trace=None, max_panels=16):
    """The scene x, the clean scene the likelihood sees, at evenly spaced
    saved states (always the first and last), with the point-source
    position(s) at that state marked by a small open circle."""
    trace = nm.load_trace() if trace is None else trace
    scenes, scales, marks, pick, vmin, vmax = _scene_states(nm, trace, max_panels)
    n_saved = scenes.shape[1]
    return _panel_grid(
        nm, scenes, pick, trace["saved_step"][:n_saved], trace["saved_t"][:n_saved], scales, vmin, vmax,
        f"{nm.name}: scene I (log10, prior units, common colour scale) through the tether phase and the hold; model = scale x I; o = point source",
        "sample_scene", marks=marks,
    )  # fmt: skip


def plot_tweedie(nm, trace=None, max_panels=16):
    """
    The prior's estimate of the clean scene at the same saved states and on
    the same colour scale as the scene figure, read from the sampler's
    Tweedie file. In the tether phase it is exp(z + rho^2 score(z)) with z
    and rho those of the chain's own level: the denoised scene the tie pulls
    x towards, so next to the scene figure it shows whether x and the prior
    agree. In the hold it is the same estimate of x itself at the prior's
    smallest noise level, i.e. what the denoiser would still change.
    """
    trace = nm.load_trace() if trace is None else trace
    if not nm.files.tweedie.exists():
        log(f"{nm.name}: no Tweedie file, skipping the Tweedie figure")
        return None
    _, _, marks, pick, vmin, vmax = _scene_states(nm, trace, max_panels)
    images = np.transpose(np.load(nm.files.tweedie)["scene_hat"], (1, 0, 2, 3)).astype(np.float64)  # (chains, saved, H, W)
    pick = pick[pick < images.shape[1]]  # a run read while it saves can hold a state more in the chain file than in the Tweedie file
    return _panel_grid(
        nm, images, pick, trace["saved_step"], trace["saved_t"], None, vmin, vmax,
        f"{nm.name}: the prior's estimate of the clean scene, exp(z + rho^2 score(z)) at each chain's level "
        "(log10, scene figure's colour scale); o = point source",
        "sample_tweedie", marks=marks,
    )  # fmt: skip


# Image-level fit diagnostics at one saved state
#####################################################################
def image_grid(n_images):
    """Figure and flattened axes with enough panels for n_images."""
    H = max(int(np.sqrt(n_images)), 1)
    W = int(np.ceil(n_images / H))
    fig, axarr = plt.subplots(H, W, figsize=(W * 2, H * 2), squeeze=False)
    axes = axarr.flatten()
    for ax in axes:
        ax.axis("off")
    return fig, axes


def render_psfs(model, nm):
    """Every epoch's PSF model image (N, h, w) in the PSF's own (upsampled)
    pixel space, each normalised to unit sum, from the fitted per-image
    PSF parameters (the Moffat's, or the basis PSF's coefficients: then the
    images are the fine images the render sums into data pixels,
    psf.fine_psf_images); and the fraction of each one's flux in its
    outermost pixel ring (N,)."""
    psf = model.models.pixelated_batch_model.model.psf
    shape = tuple(int(v) for v in np.asarray(psf.target.data).shape[-2:])
    up = int(nm.psf_upsample)
    N = nm.n_images
    if model.meta.psf_kind == "basis":
        coef = np.broadcast_to(np.asarray(psf.weights.coef.npvalue, dtype=float), np.shape(model.meta.psf_coef0))
        fine = np.swapaxes(np.asarray(psf.basis, dtype=float), 1, 2)  # AstroPhot keeps the basis transposed
        render = lambda i: fine[0] + np.einsum("k,kyx->yx", coef[i], fine[1:])  # noqa: E731
    else:
        n, Rd, q, PA = (np.asarray(getattr(psf, k).npvalue, dtype=float).reshape(-1) for k in ("n", "Rd", "q", "PA"))
        n, Rd, q, PA = (np.broadcast_to(v, (N,)) for v in (n, Rd, q, PA))
        render = lambda i: np.asarray(ap.Model(  # noqa: E731
            name=f"psf_{i}", model_type="moffat ellipse psf model", n=float(n[i]), Rd=float(Rd[i]), q=float(q[i]), PA=float(PA[i]),
            sampling_mode="simpsons", integrate_mode="none", target=ap.PSFImage(data=np.zeros(shape), upsample=up),
        )().data, dtype=float)  # fmt: skip
    images, edge = np.zeros((N,) + shape), np.zeros(N)
    for i in range(N):
        img = render(i)
        total = img.sum()
        images[i] = img / total if total > 0 else img
        ring = np.ones(shape, bool)
        ring[1:-1, 1:-1] = False
        edge[i] = images[i][ring].sum()
    return images, edge


def plot_psf_grid(nm, model):
    """Grid of the epochs' PSF models (render_psfs) on one linear colour
    scale from zero, the edge flux fraction in each title."""
    images, edge = render_psfs(model, nm)
    N = len(images)
    fig, axes = image_grid(N)
    vmax = float(images.max())
    for i, ax in enumerate(axes[:N]):
        im = ax.imshow(images[i], cmap="inferno", origin="lower", vmin=0.0, vmax=vmax, interpolation="none")
        ax.set_title(f"{nm.target_names[i]}\nedge {100 * edge[i]:.2f}%", fontsize=6)
    fig.colorbar(im, ax=list(axes), fraction=0.02, pad=0.02, label="PSF (unit sum), linear")
    h, w = images.shape[1:]
    fig.suptitle(f"{nm.name}: PSF models, {h}x{w} px at {nm.psf_upsample}x; max edge-ring flux {100 * edge.max():.2f}%", fontsize=9, y=1.06)
    path = nm.files.figure("fit_psf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log(f"PSF footprint: flux in the outermost pixel ring median {100 * np.median(edge):.3f}%, max {100 * edge.max():.3f}%"
        + (" <-- the footprint clips the wings; enlarge psf_shape" if edge.max() > 0.01 else ""))
    return path


def plot_fit_state(nm, chain=0, index=-1):
    """Light curve, alignment shifts, host images, residual histogram and the
    target / model / residual image grids at saved state `index` of `chain`."""
    model = nm.build_model()
    with h5py.File(nm.files.chains, "r") as h5:
        load_chain_state(model, h5, index, chain)
    files = nm.files
    is_template = nm.is_template
    x = np.arange(nm.n_images) if nm.mjd is None else nm.mjd
    paths = []

    # Light curve at this state
    fluxes = get_fluxes(model)  # (P, N)
    log(f"fluxes all finite: {np.all(np.isfinite(fluxes))}")
    keep = ~is_template
    plt.scatter(x[keep], fluxes[0, keep], label="Novamac", c="tab:red", marker="o")
    if nm.reference_flux is not None:
        plt.scatter(x[keep], nm.reference_flux[keep], label="reference", c="k", marker="x")
    plt.yscale("log")
    plt.xlabel("MJD" if nm.mjd is not None else "image")
    plt.ylabel("Flux")
    plt.legend()
    paths.append(files.figure("fit_fluxes"))
    plt.savefig(paths[-1], bbox_inches="tight")
    plt.close()

    # Image alignment offsets relative to the input WCS
    crtan = np.stack([t.crtan.npvalue for t in model.target.images], axis=0)
    shifts = crtan - nm.crtan
    ps_center = model.models.ps_batch_model_0.model.center.npvalue
    pix = nm.data_pixel_scale
    plt.scatter(shifts[:, 0], shifts[:, 1], c="k")
    plt.scatter([ps_center[0]], [ps_center[1]], c="r", marker="x", s=100, label="point source")
    plt.gca().add_patch(patches.Rectangle((-pix / 2, -pix / 2), pix, pix, linewidth=2, edgecolor="k", facecolor="none"))
    plt.axis("equal")
    plt.xlabel("delta x [arcsec]")
    plt.ylabel("delta y [arcsec]")
    plt.title("Fitted target position shifts (box = one data pixel)")
    plt.legend()
    paths.append(files.figure("fit_target_shifts"))
    plt.savefig(paths[-1], bbox_inches="tight")
    plt.close()

    # Pixelated host model
    core_pix = model.models.pixelated_batch_model.model.I.npvalue
    log(f"scene scale factor: {float(model.models.pixelated_batch_model.model.scale.npvalue):.4g} (model = scale x I)")
    for scale, img in [("linear", core_pix), ("log", np.log10(np.clip(core_pix, 1e-30, None)))]:
        plt.imshow(img, cmap="inferno", origin="lower", vmin=0 if scale == "linear" else None, interpolation="none")
        plt.colorbar()
        plt.title(f"Pixelated host model ({scale} scale)")
        paths.append(files.figure(f"core_pix_{scale}", "png"))
        plt.savefig(paths[-1], dpi=300)
        plt.close()

    # Residual histogram (unmasked pixels, normalised by sigma)
    with Timer("evaluate model"):
        model_images = model()
    # the variance the likelihood uses: the plane, or the noise model's at this state (build_likelihood)
    residuals = (model.target.flatten("data") - model_images.flatten("data")) / np.sqrt(np.asarray(model.pixel_variance_flat()))
    residuals = np.array(residuals[~model.target.flatten("mask")])
    hist, bins = np.histogram(np.clip(residuals, -5, 5), range=(-5, 5), bins=50, density=True)
    plt.bar(bins[:-1], hist, width=bins[1] - bins[0], align="edge", color="k", linewidth=0, label="Residuals")
    xx = np.linspace(-5, 5, 1000)
    plt.plot(xx, np.exp(-0.5 * xx**2) / np.sqrt(2 * np.pi), color="r", label="Normal dist")
    plt.legend()
    plt.xlabel("Residual [(data - model) / sigma]")
    plt.title(f"Residual histogram (std {np.std(residuals):.3f})")
    paths.append(files.figure("residual_histogram"))
    plt.savefig(paths[-1])
    plt.close()
    log(f"normalised residual std {np.std(residuals):.3f} over {residuals.size} unmasked pixels")

    # Image grids: target, model, residual
    n_images = len(model.target.images)
    with Timer("plot images"):
        for name, plotter in (
            ("target", lambda fig, axes: ap.plots.target_image(fig, axes, model.target)),
            ("fit_model", lambda fig, axes: ap.plots.model_image(fig, axes, model, showcbar=False)),
            ("fit_residual", lambda fig, axes: ap.plots.residual_image(fig, axes, model, showcbar=False, normalize_residuals=True, scaling="clip")),
        ):
            fig, axes = image_grid(n_images)
            plotter(fig, axes[:n_images])
            for ax, t in zip(axes, model.target.images):
                ax.set_title(t.name, fontsize=6)
            paths.append(files.figure(name))
            fig.savefig(paths[-1])
            plt.close(fig)
    paths.append(plot_psf_grid(nm, model))
    return paths


def plot_all(nm, raise_errors=False):
    """Every figure from the products on disk; returns the paths written.
    Each figure is attempted even if an earlier one failed (the error is
    logged) unless raise_errors."""
    if not nm.files.exists():
        log(f"{nm.name}: no trace file, nothing to plot")
        return []
    trace = nm.load_trace()
    n_chains = int(trace["num_chains"])
    paths = []

    def attempt(what, fn):
        try:
            with Timer(what):
                out = fn()
            if out is not None:
                paths.extend(out if isinstance(out, list) else [out])
        except Exception:  # noqa: BLE001
            if raise_errors:
                raise
            log(f"{what} failed:\n{traceback.format_exc()}")

    attempt("progress plot", lambda: plot_progress(nm, trace))
    attempt("scene progression plot", lambda: plot_scenes(nm, trace))
    attempt("Tweedie progression plot", lambda: plot_tweedie(nm, trace))
    fluxes = collect_fluxes(nm.files, n_chains)
    log(f"fluxes shape (chains, saved, P, N) = {fluxes.shape}, all finite: {np.all(np.isfinite(fluxes))}")
    summary = summarize_draws(fluxes, trace)
    sn = np.where(~nm.is_template)[0]
    if summary is not None and len(sn):
        mean, std, n_draws = summary
        for p in range(mean.shape[0]):
            log(f"source {p}: posterior flux over {n_draws} draws, first/last transient image "
                f"{mean[p, sn[0]]:.4g} +- {std[p, sn[0]]:.3g} / {mean[p, sn[-1]]:.4g} +- {std[p, sn[-1]]:.3g}")
    else:
        log("no posterior draws saved yet (the run has not reached draws_from_step)")
    like = likelihood_flux_moments(trace)
    if like is not None and len(sn):
        for p in range(like["mean"].shape[0]):
            log(f"source {p}: likelihood-only flux (no positivity) over {like['n_states']} states of the draws "
                f"(estimated positivity offset, not removed, up to {-np.nanmin(like['shift'][p]):.2f} sigma), "
                f"first/last transient image {like['mean'][p, sn[0]]:.4g} +- {like['std'][p, sn[0]]:.3g} / "
                f"{like['mean'][p, sn[-1]]:.4g} +- {like['std'][p, sn[-1]]:.3g}")
    attempt("light curve", lambda: plot_lightcurve(nm, fluxes, trace))
    attempt("flux traces", lambda: plot_flux_traces(nm, fluxes, trace))
    attempt("parameter traces", lambda: plot_parameter_traces(nm, trace))
    attempt("fit diagnostics at the last saved state", lambda: plot_fit_state(nm))
    return paths
