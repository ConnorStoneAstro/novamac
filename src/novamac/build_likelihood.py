from typing import Union
import types
import numpy as np
import astrophot as ap
import jax.numpy as jnp

from .psf import moffat_to_shape, shape_to_moffat


def build_likelihood(
    data: np.ndarray,  # (N, H, W)
    var: np.ndarray,  # (N, H, W)
    weight: np.ndarray,  # (N, H, W)
    mask: np.ndarray,  # (N, H, W)
    band: str,  # ()
    is_template: np.ndarray,  # (N,)
    crpix: np.ndarray,  # (N, 2)
    crtan: np.ndarray,  # (N, 2)
    crval: np.ndarray,  # (2,)
    CD: np.ndarray,  # (N, 2, 2)
    psf_n: np.ndarray,  # (N,)
    psf_Rd: np.ndarray,  # (N,)
    psf_q: np.ndarray,  # (N,)
    psf_PA: np.ndarray,  # (N,)
    psf_upsample: int,  # ()
    Hp: int,  # ()
    Wp: int,  # ()
    ps_center0: np.ndarray,  # (P, 2)
    ps_flux0: np.ndarray,  # (P, N)
    sky_I0: np.ndarray,  # (N,)
    pix_scale: float,  # ()
    pix_init: np.ndarray,  # (Hpix, Wpix)
    scene_scale0: float = 1.0,  # ()
    zp: Union[float, np.ndarray] = 22.5,  # (N,)
    name: str = "model",
    print_graph: bool = False,
    target_names: list = None,
    ps_upsample: int = None,  # ()
):
    """
    Shape legend:
    - N: number of observed cutouts
    - H: Height of object cutout (pixels)
    - W: Width of object cutout (pixels)
    - Hp: Height of PSF image (pixels)
    - Wp: Width of PSF image (pixels)
    - Hpix: Height of pixelated model image (pixels)
    - Wpix: Width of pixelated model image (pixels)
    - P: number of point sources

    Args:
    - data: The observed data cutouts (N, H, W)
    - var: The variance cutouts of the data (N, H, W), same shapes as data. Only one of var or weight should be provided (other is None).
    - weight: The weight cutouts for the data (N, H, W), same shapes as data. Only one of var or weight should be provided (other is None).
    - mask: The mask cutouts for the data (N, H, W), same shapes as data, True for masked pixels
    - band: The band name string, e.g. "g", "r", "i"
    - is_template: Bool, whether each image is a template or not, templates have no point source flux (N,)
    - crpix: The reference pixel coordinates in the data (N, 2)
    - crtan: The reference tangent plane coordinates (N, 2)
    - crval: The reference world coordinate (2,)
    - CD: The coordinate transformation matrix, pixel scale matrix (N, 2, 2)
    - psf_n: The Moffat PSF shape parameter n for each image (N,)
    - psf_Rd: The Moffat PSF scale radius Rd for each image (N,)
    - psf_q: The Moffat PSF axis ratio q for each image (N,)
    - psf_PA: The Moffat PSF position angle PA for each image (N,)
    - psf_upsample: The PSF upsample factor, 1 means same pixelscale as data, 2 means twice the resolution (pixelscale / 2).
      It is the resolution of the whole render: the scene is sampled on that grid, convolved with the PSF image there
      and binned to the data pixels.
    - Hp: The height of the PSF image in pixels (before upsampling)
    - Wp: The width of the PSF image in pixels (before upsampling)
    - ps_center0: The initial center position of the point source(s), in tangent plane (P, 2)
    - ps_flux0: The initial flux of the point source(s). Values for template images will be ignored but must be provided (P, N)
    - sky_I0: The initial sky background for each image (N,)
    - pix_scale: The pixel scale of the pixelated model image in arcsec/pix
    - pix_init: The initial values for the pixelated model surface brightness (Hpix, Wpix), in
      data flux units per arcsec^2 (i.e. scale * I, the brightness the model renders)
    - scene_scale0: Initial value of the free scene scale factor. The model renders
      scale * I, and I is initialised to pix_init / scene_scale0 so the initial model
      is independent of this choice. The scene is stored and sampled as its natural log
      (the parameter `logI` under the pixelated model's `I`, which is a pointer exp(logI)),
      so pix_init must be positive; the scale lets the prior (which acts on I) sit in
      its own units while the data are in theirs. Sampled with a log prior (see build_prior).
    - zp: The photometric zeropoint for each image, default is 22.5 (N,)
    - name: The name of the model (str)
    - print_graph: Whether to print the model parameter directed acyclic graph to a PDF file (bool)
    - target_names: Optional list of names for the target images, default is None which will use "target_0", "target_1", etc. (list of str)
    - ps_upsample: The upsample factor of the PSF image the point source(s) are placed with, default None for psf_upsample.
      A point source is put at its sub-pixel position by bilinear interpolation of the PSF image, which flattens the
      peak: at 3x the rendered source is 0.3 to 1.5% of its peak pixel below the Moffat (more in good seeing) and a fit
      with the exact PSF returns 0.1 to 0.6% less flux; at 9x that is 0.02 to 0.06%, at 15x 0.01 to 0.02%. A larger
      value costs (ps_upsample / psf_upsample)^2 more interpolations per point source and leaves the scene's render as it is.

    Returns:
    - model: The full constructed AstroPhot model
    """
    if ps_center0.shape == (2,):
        ps_center0 = ps_center0[None, :]
    assert ps_center0.ndim == 2 and ps_center0.shape[1] == 2, "ps_center0 must have shape (P, 2)"

    # Collect shapes
    # ----------------------------------------------------------------
    N = len(data)  # number of cutout images
    P = len(ps_center0)  # number of point sources

    # Get weight cutouts
    # ----------------------------------------------------------------
    assert (weight is None) ^ (var is None), "Only one of weight or var should be provided!"
    if weight is None:
        weight = 1.0 / var
    else:
        var = 1.0 / weight

    # Construct Target Images
    # ----------------------------------------------------------------
    target = []
    for n in range(N):
        # All images, in original order
        target.append(
            ap.TargetImage(
                name=f"target_{n}" if target_names is None else target_names[n],
                data=data[n],
                weight=weight[n],
                mask=mask[n],
                crpix=crpix[n],
                crtan=crtan[n],
                crval=crval,
                CD=CD[n],
                zeropoint=zp if isinstance(zp, float) else zp[n],
            )
        )
        target[-1].crtan.to_dynamic()  # allow image alignment
    batch_target = ap.TargetImageBatch(name="batch_target", images=target)
    target = ap.TargetImageList(name="target", images=target)

    # Construct PSF Model
    # ----------------------------------------------------------------
    # Sampled as (n, fwhm, e1, e2) (psf.moffat_to_shape): the Moffat's Rd, q
    # and PA are functions of those, so a round PSF is an ordinary point (no
    # edge at q = 1, no wrap of PA) and the size is the pipeline's FWHM.
    fwhm0, e1_0, e2_0 = moffat_to_shape(np.asarray(psf_n), np.asarray(psf_Rd), np.asarray(psf_q), np.asarray(psf_PA))
    psf_shape_params = [
        ap.Param("fwhm", fwhm0, shape=(), dynamic=True, valid=(0, None),
                 description="FWHM of the circular Moffat of the same area, data pixels"),
        ap.Param("e1", e1_0, shape=(), dynamic=True, description="PSF ellipticity component e cos(2 PA), e = (1 - q) / (1 + q)"),
        ap.Param("e2", e2_0, shape=(), dynamic=True, description="PSF ellipticity component e sin(2 PA)"),
    ]  # fmt: skip
    as_moffat = lambda p, k: shape_to_moffat(p.n.value, p.fwhm.value, p.e1.value, p.e2.value, xp=jnp)[k]  # noqa: E731

    def moffat_psf(name, upsample, n):
        """The Moffat PSF as an image `upsample` times finer than the data,
        every fine pixel integrated with Simpson's rule."""
        psf = ap.Model(
            name=name,
            model_type="moffat ellipse psf model",
            n=n,
            Rd=lambda p: as_moffat(p, 0),
            q=lambda p: as_moffat(p, 1),
            PA=lambda p: as_moffat(p, 2),
            sampling_mode="simpsons",
            integrate_mode="none",
            target=ap.PSFImage(data=np.zeros((Hp * upsample, Wp * upsample)), upsample=upsample),
        )
        return psf

    def link_shape(psf, n):
        for pointer in (psf.Rd, psf.q, psf.PA):
            pointer.n = n
            for param in psf_shape_params:
                setattr(pointer, param.name, param)

    psf_model = moffat_psf("psf_model", psf_upsample, psf_n)
    link_shape(psf_model, psf_model.n)
    # The point source(s) can be placed with a finer image of the same PSF
    # (ps_upsample): the same four parameters, rendered again.
    if ps_upsample is None or int(ps_upsample) == int(psf_upsample):
        ps_psf_model = psf_model
    else:
        ps_psf_model = moffat_psf("ps_psf_model", int(ps_upsample), lambda p: p.psf_n.value)
        ps_psf_model.n.psf_n = psf_model.n
        link_shape(ps_psf_model, psf_model.n)

    # Construct Models
    # ----------------------------------------------------------------
    # Sky
    sky_model = ap.Model(
        name=f"sky",
        model_type="flat sky model",
        I0=sky_I0,
        target=batch_target.images[0],
        integrate_mode="none",
        sampling_mode="midpoint",
    )
    sky_model.I0.valid = None
    sky_batch_model = ap.Model(
        name="sky_batch_model",
        model_type="batch scene model",
        model=sky_model,
        target=batch_target,
    )
    # Pixelated Scene
    pixelated_model = ap.Model(
        name="pixelated",
        model_type="pixelated model",
        center=ps_center0[0],
        I=lambda p: jnp.exp(p.logI.value),
        pixelscale=pix_scale,
        PA=0.0,
        target=batch_target.images[0],
        integrate_mode="none",
        # midpoint: the scene grid already has the resolution of the upsampled
        # render (scene pixel = data pixel / psf_upsample), so Simpson's 3x3
        # sub-sampling of every rendered pixel (4x the samples, a convolution
        # to combine them) only reproduces the bilinear interpolant: on a
        # mock rendered with Simpson the difference is < 0.01 sigma per pixel.
        # The samples go through a gather whose backward is a scatter-add into
        # the scene, the likelihood gradient's largest cost.
        sampling_mode="midpoint",
        psf=psf_model,
        jacobian_maxparams=32,
    )
    pixelated_model.scale.to_dynamic(scene_scale0)  # free overall scale of the scene
    pixelated_model.scale.valid = (0.0, None)
    # The scene is STORED and sampled as its natural log (logI); the intensity the renderer reads is a pointer to
    # it. The host prior is defined on ln I and reads logI directly (build_prior), so nothing takes the log of an
    # exponential: in float32 the second derivatives of that round trip (1 / I^2) overflow for |ln I| > 44.
    pixelated_model.I.logI = ap.Param(
        "logI", np.log(np.asarray(pix_init, dtype=np.float64) / scene_scale0), dynamic=True,
        description="natural log of the scene's surface brightness I (the model renders scale x I)",
    )
    pixelated_model.pixelscale.to_static()  # fix pixelated model pixelscale
    pixelated_model.PA.to_static()  # fix pixelated model PA
    pixelated_model.center.to_static()  # fix pixelated model center
    pixelated_batch_model = ap.Model(
        name="pixelated_batch_model",
        model_type="batch scene model",
        model=pixelated_model,
        target=batch_target,
    )

    # Only apply point source in non-template images
    # point source(s)
    ps_components = []
    template_indicator = ap.Param(
        "template_indicator",
        (~is_template).astype(np.float64),
        shape=(),
        dynamic=True,
        description="an indicator value to say if an image is a template image which can be vmapped",
        group=1,
    )
    for p in range(P):
        allflux = ap.Param(
            "allflux",
            ps_flux0[p],
            shape=(),
            dynamic=True,
            description="A param to accept fluxes for all images (actual flux will only take non-template-image values).",
            valid=(0, None),
        )
        ps_model = ap.Model(
            name=f"ps_{p}",
            model_type="point model",
            center=ps_center0[p],
            flux=lambda p: p.allflux.value * p.template_indicator.value,
            target=batch_target.images[0],
            integrate_mode="none",
            sampling_mode="simpsons",
            psf=ps_psf_model,
        )
        ps_model.flux.allflux = allflux
        ps_model.flux.template_indicator = template_indicator
        ps_components.append(
            ap.Model(
                name=f"ps_batch_model_{p}",
                model_type="batch scene model",
                model=ps_model,
                target=batch_target,
            )
        )

    # Full model combining all bands
    model = ap.Model(
        name=name,
        model_type="group model",
        models=[sky_batch_model, pixelated_batch_model] + ps_components,
        target=target,
    )
    model.initialize()
    model.meta.shapes = {"N": N, "P": P}
    model.meta.band = band
    model.meta.is_template = is_template
    model.meta.psf_n0 = psf_n
    model.meta.psf_fwhm0 = fwhm0
    model.meta.psf_e10 = e1_0
    model.meta.psf_e20 = e2_0
    model.meta.crpix0 = crpix
    model.meta.crtan0 = crtan
    model.meta.crval0 = crval
    model.meta.CD0 = CD
    model.meta.ps_center0 = ps_center0
    model.meta.ps_flux0 = ps_flux0
    model.meta.sky_I0 = sky_I0
    model.meta.scene_scale0 = scene_scale0

    @ap.param.forward
    def log_likelihood(self, extra_var=0.0):
        """
        Gaussian log likelihood (up to a constant) of the model wrt the target
        images, ignoring masked pixels.

        `extra_var` is added to the per-pixel variance. It is either a scalar
        or an array matching the flattened data, and is how an annealing
        scheme broadens the likelihood (e.g. sigma_t^2 * diag(J J^T) for a
        diffusion prior at noise level sigma_t).
        """
        model = self().flatten("data")
        data = self.target[self.window]
        variance = data.flatten("variance") + extra_var
        mask = data.flatten("mask")
        data = data.flatten("data")
        # where() rather than multiplying by ~mask so that masked pixels with
        # zero or infinite variance cannot inject nan
        chi2 = ap.backend.where(mask, 0.0, (data - model) ** 2 / variance)
        return -0.5 * ap.backend.sum(chi2)

    model.log_likelihood = types.MethodType(log_likelihood, model)

    @ap.param.forward
    def model_image_flat(self):
        """The model images flattened in the same order as `log_likelihood`
        compares them to the data (used for Jacobian-vector products)."""
        return self().flatten("data")

    model.model_image_flat = types.MethodType(model_image_flat, model)

    # Print model
    # ----------------------------------------------------------------
    if print_graph:
        model.graphviz(saveto=f"{name}_graph.pdf")

    return model
