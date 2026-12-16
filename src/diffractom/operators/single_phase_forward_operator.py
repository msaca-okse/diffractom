"""SinglePhaseForwardOperator: the texture-tomography forward operator of one crystal phase.

The class combines the mixins of single_phase/: geometry.py (probed directions, pole axes), pf_matrix.py (the PF matrix:
batches, dense / sparse / generated), subsets.py (omega subsets) and apply.py (forward and adjoint products).
"""
import gc
import logging
from typing import Any, Mapping

import numpy as np
import pyopencl as cl
import pyopencl.array as clarray

from ..crystallography.intensity import as_intensity_model, group_reflections_into_rings
from ..crystallography.material import Material
from ..utils.orientations import OrientationSet
from ..utils.arrays import data_shape_of
from . import fourier_radon
from ._cfg import merge_cfg, resolve_cfg, with_material_wavelength, BEAM_DIRECTION, ROTATION_AXIS
from .pf_eval import build_pf_program
from .parallel_radon import ParallelRadon
from .pf_kernels import build_pf_kernels
from .quadrature import DEFAULT_TOL, grid_sigma_min, setup_quadrature
from .single_phase.apply import ApplyMixin
from .single_phase.constants import AUTO_FFT_PIXELS, SPARSE_BATCH_MAX, SPMM_TY
from .single_phase.geometry import GeometryMixin
from .single_phase.pf_matrix import PFMatrixMixin
from .single_phase.subsets import SubsetMixin
from ..utils.context import context_and_queue
from ..utils.device_memory import free_device_bytes

_log = logging.getLogger("diffractom")


def default_batch_gb(device):
    """The default max_gb of the operators: 2 GB (the value the examples and benchmarks used), or a quarter of the
    device memory on devices with less than 8 GB. From the total memory, not the free one, so that the batches (and
    with them the order of the floating-point sums) are the same in every run on a device."""
    return min(2.0, 0.25 * device.global_mem_size / 1024**3)


def auto_reserve_coefficient_arrays(op):
    """reserve_coefficient_arrays="auto": 3 when three coefficient-sized (K, Ny, Nx) float32 arrays take at most a
    quarter of the free device memory (the total where the driver does not report it), else 0."""
    available = op.queue.device.global_mem_size
    free_now = free_device_bytes(op.queue.device)
    if free_now is not None:
        available = min(available, free_now)
    return 3 if 3 * 4 * op.Nx * op.Ny * op.K <= 0.25 * available else 0


def resolve_normalized(normalized, material):
    """The operator option normalized as a bool: "auto" is False for a material with atoms (structure-factor ring
    intensities) and True for one without (from lattice parameters alone)."""
    if isinstance(normalized, str):
        if normalized != "auto":
            raise ValueError(f"normalized must be True, False or 'auto', got {normalized!r}")
        atoms = getattr(material, "basis_frac", None) is not None and len(getattr(material, "elements", None) or []) > 0
        return not atoms
    return bool(normalized)


class SinglePhaseForwardOperator(GeometryMixin, PFMatrixMixin, SubsetMixin, ApplyMixin):
    """Single-material pole-figure forward operator on GPU.

    Computes  data = PF @ Radon(coeffs)  and its adjoint, where PF is the
    pole-figure transform and Radon is the parallel-beam projection.
    All heavy computation runs on OpenCL.
    """

    # projector modes of the native ParallelRadon: "auto" times the kernels at the first call of each direction. Subclasses
    # that project with their own kernels (the local operator) set False: no timing, no tiled build.
    _RADON_TILED = "auto"

    coefficient_layout = "dense"   # coefficients (K, Ny, Nx); "local": LocalSinglePhaseForwardOperator's patches
    _pf_forward_csr = True         # the sparse modes keep (or transpose to) the forward CSR for the PF products

    def __init__(
        self,
        cfg: Mapping[str, Any],
        material: Material,
        grid: OrientationSet,
        max_gb: float | None = None,
        verbose: bool = False,
        normalized: bool | str = "auto",
        ctx: cl.Context | None = None,
        queue: cl.CommandQueue | None = None,
        pf_mode: str = "auto",
        sparse_max_fill: float = 0.3,
        sparse_max_fill_partial: float = 0.1,
        sparse_max_gb: float | None = None,
        projector: str = "auto",
        radon_kernel: str = "trapezoid",
        fft_max_gb: float = 1.5,
        reserve_coefficient_arrays: int | str = "auto",
        pf_cutoff_sigma: float | None = 4.0,
        quadrature="auto",
        quadrature_tol: float = DEFAULT_TOL,
        intensity_model=None,
        sparse_batch_max: int = SPARSE_BATCH_MAX,
        rings=None,
        ring_two_theta=None,
        reflection_two_theta: bool = False,
        window_parallax=None,
        **kwargs,
    ):
        """Initialise the single-material forward operator.

        Parameters
        ----------
        cfg : dict
            The scan (keys and units: https://msaca-okse.github.io/diffractom/user-guide/geometry.html): Nx, Ny, translations
            (rotation_axis_position, voxel_size), rotation_angles, rotation_motion (rotation_bin_width),
            eta_angles, eta_0_direction (eta is right-handed about the beam; eta_sign=-1: left-handed), wavelength
            or energy (default: the material's);
            optional beam_direction and rotation_axis: the frame of the eta directions and of the orientations
            (grid in, ``orientations`` out; default: beam +x, rotation axis +z). The keys of diffractom <= 0.3
            (My, N_Omega, angle_range, cor_offset, detector_direction_origin, ...) still work, with a
            DeprecationWarning, and give the same results. Without voxel_size the image is Nx translation steps
            wide (one step per voxel for Nx >= Ny); a smaller voxel_size gives a finer grid on the same scan (the
            image stays centered on the rotation axis; coefficients are densities, so their scale does not change).
        material : Material
            Crystallographic material with reflections and symmetry.
        grid : OrientationSet
            The orientations and kernel widths of the basis functions.
        max_gb : float, optional
            GPU memory budget (GB) for K-batching (one batch of orientations). Default (None): 2 GB, or a quarter
            of the device memory on devices with less than 8 GB (default_batch_gb).
        verbose : bool
            Print buffer allocation summary.
        normalized : bool or "auto"
            If True, every ring has the same weight (the data are normalised per ring). If False, each ring is
            scaled by its integrated intensity predicted from the structure factors (the material needs an atomic
            basis: Material.from_cif or Material.from_sites), see crystallography/intensity.py. "auto" (default):
            False when the material has atoms, True when it has none (Material.from_lattice_parameters).
        intensity_model : IntensityModel, dict or None
            With normalized=False: the Lorentz factor and the data-reduction convention of the measured ring
            intensities (crystallography.intensity.IntensityModel; default: rotation scan, data = polarisation-
            corrected counts per ring window). The companion repositories' pyFAI integration (means in q bins,
            summed over the ring window) is ``{"data": "q_bin_mean"}``.
        rings : list of (reflection indices, weights), optional
            The data channels ("rings") as groups of the material's reflections, instead of the reflections with
            the same two-theta. A channel is an integration window; weight = the fraction of the reflection's
            peak profile inside the window (0..1). Reflections of a window add up with their structure-factor
            intensities times the weight (normalized=False) or their multiplicities times the weight (True), so
            peaks that share a window fully or partly, also of other phases (one operator per phase, summed), are
            modelled. Default: group_reflections_into_rings(material), weights 1.
        ring_two_theta : (N_rings,) array, optional
            Two-theta (radians) at which a channel's detector directions are evaluated; default: the first
            reflection's (the ring's). With ``rings``: the weighted mean of the window's reflections.
        reflection_two_theta : bool
            Evaluate every reflection at its own Bragg angle, instead of all reflections of a channel at the channel's
            mean two-theta. For integration windows that hold reflections at different two-theta (low-symmetry
            phases): a reflection a little off the window's mean diffracts at a different (omega, eta). The detector
            directions are then stored once for all channels, n(eta, omega, theta) = cos(theta) u(eta, omega) -
            sin(theta) w(omega), so the memory of the quadrature nodes no longer grows with the number of channels.
            Default False: results are bitwise those of earlier versions.
        window_parallax : dict, optional
            Channels are integration windows that cut reflections' radial profiles, and a grain's depth x along the beam
            (downstream > 0) shifts its rings by -(x / D) sin(2 theta) cos(2 theta) (sample parallax). Every pole
            axis's weight is then multiplied by the fraction of a Gaussian radial profile (width ``sigma``) inside its
            window at the shifted angle, for every orientation at every rotation angle; the spread of the orientation's
            depths widens the profile (sd^2 = sigma^2 + (sin 2theta cos 2theta / D)^2 var(x)). Keys:
            ``windows`` (N_rings, 2) two-theta limits [rad]; ``sigma`` radial profile width [rad], scalar or per
            channel; ``distance`` D, sample-detector distance in translation steps; ``positions`` (K, 2) the
            orientations' mean (col, row) image coordinates and ``covariances`` (K, 3) their spatial covariance
            (col-col, col-row, row-row) in pixels^2 (grid order; default: the image centre, no spread); ``lorentz``
            the Lorentzian share of a pseudo-Voigt radial profile (default 0: Gaussian) with half width ``gamma``
            [rad] (default the Gaussian's half width, sigma sqrt(2 ln 2)). The ``rings``
            weights should then be the reflections' full intensities (overlap 1): the window fraction replaces them.
            Needs a sparse PF mode ("sparse", "generated", "auto" without the dense fallback).
        ctx, queue : optional
            OpenCL context/queue. None: the process's default context and queue (utils/context.py), shared by
            all operators built without them.
        pf_mode : {"auto", "sparse", "generated", "dense", "spots"}
            How the pole-figure (PF) matrix is applied.

            * ``"sparse"``: the PF matrix is evaluated once here, stored in a
              sparse (CSR) format, and applied with sparse kernels. Its entries
              are exactly zero away from the poles, so this is the same operator.
            * ``"generated"``: the same sparse matrix, not stored: it is generated
              again batch by batch in every call (pf_generate.py; only the entries
              near the poles are evaluated). Identical results to ``"sparse"``,
              little memory; for when the stored matrix would not fit.
            * ``"dense"``: the PF matrix is applied with a dense batched GEMM.
              If all orientations fit in one batch (``max_gb``), it is evaluated
              once and reused; otherwise it is re-evaluated batch by batch in
              every call.
            * ``"spots"``: only a list of spots is stored (a signed pole and the rotation bins
              where it is within the kernel's cut of the diffraction cone, ~16 bytes per spot and up to 8 bins);
              the entries are computed in the PF products (pf_spots.py). The azimuthal profile of a spot is
              integrated over the eta bins in closed form (the exact kernel's Gaussian approximation), the rotation
              bins with the quadrature nodes: the same model as the other modes up to the eta quadrature (README
              example: 0.05 % of the PF matrix, relative to a converged quadrature). Memory independent of the bin
              sizes and kernel widths; for wide kernels and fine bins, where the sparse matrix does not fit.
              Al1050 (250 x 151 x 360 x 14, L40S, SPDHG): as fast as the stored sparse PF with 18x less PF memory
              (29461 orientations, sigma 0.6 deg); 0.6-0.8x its time at sigma 3.5-5 deg. Needs monotonic rotation
              angles (increasing or decreasing). window_parallax: one factor per (orientation, rotation bin, axis)
              on the spot amplitude, the same as in the sparse modes. PF gradients (diffractom.differentiable):
              those of the spot model.
            * ``"auto"`` (default): sparse when the stored matrix fits ``sparse_max_gb``. When it does not
              (not every adjoint CSR fits, or the fill fraction of the first batch exceeds ``sparse_max_fill``, or
              exceeds ``sparse_max_fill_partial`` while both CSR copies would not fit): ``"spots"`` if it can
              represent the operator (monotonic rotation angles, kernels below 20 deg; with window_parallax too;
              never for the local-basis operator), else as before: the sparse matrix stored in part and generated
              in part, or dense (the fill cases). Up to version 0.4.0 auto never chose spots: ``pf_mode="generated"``
              (or the module flags pf_matrix.AUTO_SPOTS / AUTO_SPOTS_DENSE = False) reproduces those operators.
              adjoint_multi_cl (orientation search) and AbsorptionOperator need pf_mode "sparse" or "generated":
              give it explicitly for them. PF gradients (diffractom.differentiable) work with "sparse",
              "generated" and "spots".

            Measured on an A100 (simulated Al data, 360 omega x 180 eta x 8
            rings): sparse was 1.4-2.6x faster per FISTA iteration than dense for
            fill fractions of 0.2 % (sigma = 0.4 deg) and 5 % (sigma = 2 deg).
        sparse_max_fill : float
            Largest fill fraction for which ``pf_mode="auto"`` chooses sparse, if the whole
            matrix (both CSR copies) is stored. Default 30 %: measured on an A40 (sigma = 4 deg,
            25 % fill), the stored sparse matrix took 0.99 s per FISTA iteration and the dense
            path 1.85 s (120 x 120, K = 4000; 400 x 400, K = 2000: 1.95 s and 2.34 s); at 48 %
            the dense path was faster.
        sparse_max_fill_partial : float
            Largest fill fraction for which ``pf_mode="auto"`` chooses sparse when only part of it
            fits (the adjoint copy, the rest generated in every call): generating or transposing
            at high fill costs more than the dense path. Default 10 %.
        sparse_batch_max : int
            Largest number of orientations per batch in the sparse modes (sparse_batch_size).
            Default SPARSE_BATCH_MAX (1024): for grids of ~100 x 100 pixels and more nothing
            improves beyond it. With very few pixels (the bulk operator of odf_basis, 1 x 1) a
            batch is tiny and per-batch overheads dominate: there larger batches pay.
        sparse_max_gb : float, optional
            GPU memory budget (GB) for the sparse matrix, estimated from the first
            batch. Default (``default_sparse_budget_gb``): half of the memory left
            after reserving what a FISTA reconstruction needs besides the operator
            (reserve_coefficient_arrays coefficient-sized and 2 data-sized arrays), the operator's own
            buffers and a 1 GB margin. The solver's arrays take priority: a large
            sparse matrix (e.g. a dense uniform grid) is not stored, but generated
            batch by batch in every call (``pf_mode="generated"``).
        projector : {"auto", "native", "fft"}
            Parallel-beam Radon transform used for the tomographic part.
            ``"native"`` is diffractom's ParallelRadon, vectorised over the orientations
            (with ``radon_kernel="hat"`` it agrees with gratopy, the projector before 0.2.0, to
            float32 rounding).
            ``"fft"`` (FourierRadon) computes the projections through the Fourier slice
            theorem (needs pyvkfft): the same geometry, a more accurate discretisation
            (against exact line integrals about 1e-5 instead of 0.5-1.5 %, so results
            differ from the native projector by about 1 %), and faster for large grids.
            ``"auto"`` (default): "fft" for grids of more than 400 x 400 pixels (if pyvkfft
            is installed), "native" otherwise.
        radon_kernel : {"trapezoid", "hat"}
            Only for the native projector: how a pixel is spread over the detector bins (see ParallelRadon).
            Default: "trapezoid", the pixel's footprint on the detector (distance-driven).
            "hat": linear interpolation, the discretisation of gratopy and diffractom's default until 0.2.0; it
            modulates projections from bin to bin near 45 and 135 degrees (6.7 % at exactly 45 degrees), and
            results differ from the trapezoid's at that level. Pass "hat" to reproduce earlier results bitwise.
        fft_max_gb : float
            GPU memory for the scratch buffers of the "fft" projector (they hold a slice of
            the batch's orientations at a time).
        pf_cutoff_sigma : float, optional
            Where the Gaussian of each pole is cut to zero, in units of its width sigma: the PF
            matrix entries are exp(-(1 - |cos a|) / sigma^2) of the angle a between pole and probed
            direction, set to zero where (1 - |cos a|) / sigma^2 >= pf_cutoff_sigma^2 / 2, i.e.
            for a >= pf_cutoff_sigma * sigma (small angles). Default 4 (since 2026-10-29): the
            Gaussian is cut at exp(-8) = 0.03 % of its peak, and 0.03 % of its mass lies beyond (the
            kept entries are not rescaled). The jump at the cut is part of the quadrature error of a
            PF entry (at most exp(-pf_cutoff_sigma^2 / 2) of the peak), so the cut has to stay well
            below the error tolerance. 3 (the default from 2026-10-02 to 2026-10-28): cut at
            exp(-4.5) = 1.1 %. None: the threshold 6 of versions before 2026-10-02, a cut at
            sqrt(12) = 3.46 sigma (0.25 %). The number of non-zeros grows as pf_cutoff_sigma^2
            (4 sigma: 1.78 times as many as 3 sigma, 1.33 times as many as None), so smaller values
            are faster and more of the sparse matrix fits. Measured change of the forward
            projection and a FISTA result against None: 3 sigma 0.9 %, 2.5 sigma 4.2 %, 2 sigma 13 %.
        quadrature : "auto", "midpoint", QuadratureRule or dict
            How a PF entry, the mean of the pole density over an (omega, eta) bin, is integrated.
            "auto" (default): tensor-product Gauss-Legendre (k panels of p points per direction; p = 1
            is the midpoint rule) with the fewest nodes per bin whose error bound is at most
            quadrature_tol of the peak density, for the smallest sigma of the grid (bound and
            derivation: operators/quadrature.py). Where one node per bin is enough, it is the midpoint
            rule of earlier versions (identical results). "midpoint": equal sub-bins,
            cfg["N_Omega_subdivisions"] x cfg["N_eta_subdivisions"] (default 1 x 1), the behaviour
            before 2026-10-29. A QuadratureRule (or a dict of its fields, as op.resolved()["replay"] gives
            it) sets the rule explicitly. The chosen rule and its bound: op.quadrature, op.quadrature_bound.
        quadrature_tol : float
            Tolerance of "auto": bound on the error of a PF entry relative to the peak of a pole's
            density, including the cut of the Gaussian (exp(-pf_cutoff_sigma^2 / 2)). Default 0.05.
        reserve_coefficient_arrays : int or "auto"
            Coefficient-sized (K, Ny, Nx) arrays the default sparse-PF budget leaves room for
            on the GPU: 3 for FISTA with the fused update on GPU arrays (2 arrays and a margin),
            0 when the solver streams the coefficients from host memory (NumPy coefficients).
            "auto" (default): 3 when three such arrays take at most a quarter of the free device
            memory, else 0 (coefficients that large are streamed). Before 0.4: 3.
        **kwargs
            Any cfg key, by the same name, replacing that cfg entry (e.g. ``Nx=64`` or
            ``rotation_angles=...``): every key of the cfg can be given here instead. Other names raise a
            TypeError. A cfg with the keys of diffractom <= 0.3 takes overrides by those names.
        """

        # the options as given (resolved() records what their "auto" values became)
        self._requested = dict(normalized=normalized, pf_mode=pf_mode, projector=projector, quadrature=quadrature,
                               reserve_coefficient_arrays=reserve_coefficient_arrays, max_gb=max_gb,
                               sparse_max_gb=sparse_max_gb)
        self.reserve_coefficient_arrays = reserve_coefficient_arrays    # "auto" is resolved below (needs K)
        self.pf_cutoff_sigma = pf_cutoff_sigma
        self.sparse_batch_max = int(sparse_batch_max)
        # compile option of the PF kernels (none by default: their built-in threshold 6.0f)
        self.pf_cut_options = [] if pf_cutoff_sigma is None else [f"-DPF_CUT={float(pf_cutoff_sigma) ** 2 / 2!r}f"]

        # --- context / queue ---
        self.ctx, self.queue = context_and_queue(ctx, queue)

        
        # keyword arguments override cfg values (e.g. Nx=64 overrides cfg['Nx'])
        self.cfg = with_material_wavelength(merge_cfg(cfg, kwargs, type(self).__name__), material)
        self.normalized = resolve_normalized(normalized, material)
        self.intensity_model = as_intensity_model(intensity_model)
        self.material = material
        self.grid = grid
        self.verbose = verbose
        scan = resolve_cfg(self.cfg)
        self.scan = scan
        self.N_eta = scan.N_eta
        # reflections with the same two-theta form one ring (one data channel), or the given windows
        if rings is None:
            self.ring_reflections = group_reflections_into_rings(self.material)
            self.ring_overlap = [np.ones(len(r)) for r in self.ring_reflections]
        else:
            self.ring_reflections = [np.asarray(ix, dtype=np.int64) for ix, _ in rings]
            self.ring_overlap = [np.asarray(w, dtype=np.float64) for _, w in rings]
            if any(len(ix) == 0 or len(ix) != len(w) or np.any(w < 0) for ix, w in
                   zip(self.ring_reflections, self.ring_overlap)):
                raise ValueError("rings: every channel needs >= 1 reflection index and one weight >= 0 per index")
        self._custom_rings = rings is not None
        self._ring_two_theta = None if ring_two_theta is None else np.asarray(ring_two_theta, dtype=np.float32)
        self.reflection_two_theta = bool(reflection_two_theta)
        self.N_peaks = len(self.ring_reflections)  # number of rings
        self.N_seg = self.N_peaks * self.N_eta
        self.Nx, self.Ny, self.My = scan.Nx, scan.Ny, scan.My
        self.N_Omega = scan.N_Omega
        self.cor_offset = scan.cor_offset
        # voxel edge in translation steps (None: the image is Nx detector bins wide, as before 0.4)
        self.voxel_size = scan.voxel_size
        self.image_width = scan.image_width
        # internally the default frame (beam +x, rotation axis +z; the axis can be tilted by
        # differentiable.update.set_geometry); frame: the cfg's frame (beam_direction, rotation_axis), or None
        self.frame = scan.frame
        self.beam_direction = np.array(BEAM_DIRECTION)
        self.rotation_axis = np.array(ROTATION_AXIS)
        self.eta_0_direction, self.eta_90_direction = scan.eta_0_direction, scan.eta_90_direction
        self.wavelength = scan.wavelength
        # rotation bins: projection angles (their centers) and the rotation each covers (radians); angle_range: the
        # outer edges of equally wide contiguous bins, else None
        self.rotation_motion = scan.rotation_motion
        self.angle_range = scan.angle_range
        self.angles = scan.angles
        self.rotation_widths = scan.rotation_widths
        # azimuthal bins (equally wide): edges and centers
        self.eta_angle_range = scan.eta_angle_range
        self.eta_angles = scan.eta_angles
        # --- quadrature over each (omega, eta) bin: the nodes angles_subdivided, eta_angles_subdivided
        # (N_Omega_subdivisions, N_eta_subdivisions per bin) and their weights ---
        setup_quadrature(self, quadrature, quadrature_tol, grid_sigma_min(self.grid))
        self.quad_weights_gpu = clarray.to_device(
            self.queue, self.quad_weights_cpu if self.quad_weights_cpu is not None else np.ones(1, np.float32))

        self.pf_batch_max_gb = float(default_batch_gb(self.queue.device) if max_gb is None else max_gb)


        # --- build kernels ---
        self.k = build_pf_kernels(self.ctx, spmm_ty=SPMM_TY)
        if self.reflection_two_theta:
            self.pf_cut_options = self.pf_cut_options + ["-DAXIS_THETA"]
        self.pf_prg = build_pf_program(self.ctx, self.pf_cut_options + self.quad_options + self.coords_options)
        self.pfpoles_kernel = cl.Kernel(self.pf_prg, "pfmatrix_eval_poles")


        self.transfer_material_parameters_to_gpu()
        self.detector_coordinates()
        self.transfer_grid_parameters_to_gpu()
        self.transfer_pole_axes_to_gpu()
        self.wp_options = []
        self.window_parallax = None
        if window_parallax is not None:
            self.set_window_parallax(**dict(window_parallax))
        self.get_pf_batches_for_material()  # list of dicts



        # --- tomographic projector ---
        if projector not in ("auto", "native", "fft"):
            raise ValueError(f"projector must be 'auto', 'native' or 'fft', not {projector!r}")
        if projector == "auto":
            projector = "fft" if self.Nx * self.Ny > AUTO_FFT_PIXELS and fourier_radon.available() else "native"
        if radon_kernel not in ("trapezoid", "hat"):
            raise ValueError(f"radon_kernel must be 'trapezoid' or 'hat', not {radon_kernel!r}")
        if radon_kernel != "trapezoid" and projector != "native":
            raise ValueError(f"radon_kernel={radon_kernel!r} needs the native projector (projector is {projector!r})")
        self.radon_kernel = radon_kernel
        self.projector = projector
        self.fradon = None
        # angle weights of the backprojection: pi / N_Omega makes the adjoint the transpose of the forward
        # projection for any angle range (the projectors' own default). The angular width |delta| (used before
        # 2026-11) made it (angle range / pi) x the transpose, so the effective weight of a regulariser and any
        # test that combines function values with gradients depended on the angle range and on the projector.
        angle_weight = np.pi / self.N_Omega
        # the projectors scale the forward projection by delta_x^2 / delta_s (delta_s = 1 here) but not the
        # backprojection: with voxel_size the backprojection gets the same factor, so that the adjoint stays the
        # transpose (legacy grids without voxel_size are unchanged)
        self._bp_scale = 1.0 if self.voxel_size is None else self.voxel_size ** 2
        angle_weight = angle_weight * self._bp_scale
        if projector == "fft":
            self.fradon = fourier_radon.FourierRadon(
                self.queue,
                (self.Nx, self.Ny),
                self.angles,
                self.My,
                image_width=self.image_width,
                detector_width=self.My,
                detector_shift=self.cor_offset,
                angle_weights=angle_weight,
                max_gb=fft_max_gb,
            )
        else:
            self.radon = ParallelRadon(
                self.queue,
                (self.Nx, self.Ny),
                self.angles,
                self.My,
                image_width=self.image_width,
                detector_width=self.My,
                detector_shift=self.cor_offset,
                angle_weights=angle_weight,
                kernel=radon_kernel,
                tiled=self._RADON_TILED,
            )
        assert self.queue.context.int_ptr == self.ctx.int_ptr


        # Allocate buffers
        self.allocate_coefficient_buffer()

        self.ring_factors = None     # (K, N_peaks) per-orientation ring factors (set_ring_factors), None = off
        self._kfac_gpu = None
        # --- PF matrix mode ---
        if pf_mode not in ("dense", "sparse", "generated", "auto", "spots"):
            raise ValueError(f"pf_mode must be 'dense', 'sparse', 'generated', 'spots' or 'auto', not {pf_mode!r}")
        self.pf_mode = pf_mode
        self._pf_cached = False  # dense mode, single batch: PF matrix already in _basis_batch_kmax
        self.sparse_batches = None
        self.pf_gen = None  # generator (batches not stored, or stored without the forward CSR)
        self.pf_spots = None  # pf_mode "spots": the spot lists (pf_spots.SpotPF)
        self.pf_storage = None
        # an automatic budget is measured again at every rebuild (differentiable.set_pf_parameters): wider kernels
        # make the matrix larger while solvers and refiners hold more of the device memory than at construction
        self._pf_budget_auto = sparse_max_gb is None
        if isinstance(self.reserve_coefficient_arrays, str):
            if self.reserve_coefficient_arrays != "auto":
                raise ValueError(f"reserve_coefficient_arrays: an int or 'auto', not {self.reserve_coefficient_arrays!r}")
            self.reserve_coefficient_arrays = auto_reserve_coefficient_arrays(self)
        self.reserve_coefficient_arrays = int(self.reserve_coefficient_arrays)
        if sparse_max_gb is None:
            sparse_max_gb = self.default_sparse_budget_gb()
        # how the PF matrix was set up (differentiable.set_pf_parameters rebuilds it the same way)
        self._pf_build = dict(mode=pf_mode, max_fill=sparse_max_fill, max_gb=sparse_max_gb,
                              max_fill_partial=sparse_max_fill_partial)
        self._pf_version = 0
        if pf_mode != "dense":
            self.build_sparse_pf(**self._pf_build)
        if self.verbose:
            if self.pf_mode == "spots":
                how = f"{len(self.batches)} batches, computed from {self.pf_spots.n_spots} spots in every call"
            elif self.pf_mode == "generated":
                how = f"{len(self.batches)} batches, stored: {self.pf_storage}, the others generated in every call"
            elif self.pf_mode == "sparse" or len(self.batches) == 1:
                how = "evaluated once"
            else:
                how = f"re-evaluated in {len(self.batches)} batches per call"
            print(f"PF matrix: {self.pf_mode}, {how}")
        # choices that depend on the machine: one log line each (logger "diffractom", level INFO; printed with verbose)
        notes = []
        if pf_mode == "auto" and self._pf_budget_auto:
            notes.append(f"pf_mode='auto' chose {self.pf_mode!r} with a sparse budget of {sparse_max_gb:.2f} GB from "
                         f"{getattr(self, '_pf_budget_info', {}).get('source', 'the device memory')}; "
                         f"pf_mode={self.pf_mode!r} makes this choice on any machine (op.resolved()['replay'])")
        if self._requested["projector"] == "auto" and self.Nx * self.Ny > AUTO_FFT_PIXELS:
            notes.append(f"projector='auto' chose {self.projector!r} (pyvkfft "
                         f"{'installed' if self.projector == 'fft' else 'not installed'}); "
                         f"projector={self.projector!r} makes this choice on any machine")
        for note in notes:
            _log.info(note)
            if self.verbose:
                print(note)

    def resolved(self):
        """What the "auto" (and memory-derived) options of this operator resolved to: {option: {"requested",
        "used", "reason", "affects_results"}}, and "replay": the keyword arguments that make the same result-affecting
        choices on any machine (memory-only choices are recorded, not replayed). Plain Python values (JSON).
        diffractom.provenance(op, solver) adds the versions and the GPU. User guide: memory.md, "Reproducibility"."""
        from ..utils.provenance import operator_resolved
        return operator_resolved(self)

    def allocate_coefficient_buffer(self, dense=True):
        """Pre-allocate reusable GPU buffers for forward/adjoint computation (with dense, also
        the dense PF batch)."""
        buffers = []

        def _alloc(name, shape, dtype, order):
            arr = clarray.empty(self.queue, shape, dtype=dtype, order=order)
            buffers.append((name, arr))
            return arr

        # sinogram batch, orientations fastest: the native projector's output and input,
        # and the layout of the PF products
        self.coeffs_sino_C = _alloc(
            "coeffs_sino_C",
            (self.N_Omega, self.My, self.K_batch_max),
            np.float32,
            "C",
        )

        if self.projector == "native":
            # image batch, orientations fastest: (Nx*Ny, K_batch_max)
            self._img_k = _alloc(
                "_img_k",
                (self.Nx * self.Ny * self.K_batch_max,),
                np.float32,
                "C",
            )

        if dense:
            self._basis_batch_kmax = _alloc(
                "_basis_batch_kmax",
                (self.N_Omega, self.K_batch_max, self.N_eta, self.N_peaks),
                np.float32,
                "C",
            )

        # --------------------------------------------------
        # Verbose memory breakdown
        # --------------------------------------------------
        if self.verbose:
            print("\n=== OpenCL buffer allocation summary ===")

            total_bytes = 0

            for name, arr in buffers:
                nbytes = arr.size * arr.dtype.itemsize
                total_bytes += nbytes

                shape_str = "x".join(str(s) for s in arr.shape)
                size_mb = nbytes / 1024**2

                print(f"{name:30s}: shape=({shape_str}), {size_mb:8.2f} MB")

            print("---------------------------------------")
            print(f"TOTAL GPU buffer memory: {total_bytes/1024**2:8.2f} MB")
            print("=======================================\n")
            self.total_bytes = total_bytes

    def device_bytes(self):
        """An estimate of the GPU memory held by the operator: batch buffers, the stored sparse PF
        matrix, the generator's and the FFT projector's scratch buffers, the geometry."""
        n = 0
        for name in ("coeffs_sino_C", "_img_k", "_basis_batch_kmax",
                     "coords_gpu", "poles_gpu"):
            a = getattr(self, name, None)
            if a is not None:
                n += a.nbytes
        for sb in (self.sparse_batches or []):
            n += sum(a.nbytes for a in (sb or {}).values())
        if self.pf_gen is not None:
            n += self.pf_gen.nbytes()
        if getattr(self, "pf_spots", None) is not None:
            n += self.pf_spots.nbytes()
        if self.fradon is not None:
            n += self.fradon.nbytes()
        for r in getattr(self, "_sub_radon", None) or []:
            if hasattr(r, "nbytes"):
                n += r.nbytes()
        return n

    def release_streamer(self):
        """Release the buffers of streaming NumPy coefficients through the GPU (pinned host
        buffers, 4 image batches on the GPU), kept between calls; the next streamed call makes
        them again."""
        st = getattr(self, "_streamer", None)
        if st is not None:
            st.release()
            self._streamer = None

    def free_memory(self):
        """
        Release OpenCL buffers created by allocate_coefficient_buffer() and
        remove the corresponding attributes from this object.
        """
        self.release_omega_subsets()
        if getattr(self, "fradon", None) is not None:
            self.fradon.release()
            self.fradon = None
        self.release_streamer()
        buffer_names = [
            "coeffs_sino_C",
            "_img_k",
            "_basis_batch_kmax",
        ]
        for sb in (getattr(self, "sparse_batches", None) or []):
            for arr in (sb or {}).values():
                if isinstance(arr, clarray.Array) and arr.base_data is not None:
                    arr.base_data.release()
        self.sparse_batches = None
        if getattr(self, "pf_gen", None) is not None:
            self.pf_gen.release()
            self.pf_gen = None
        if getattr(self, "pf_spots", None) is not None:
            self.pf_spots.release()
            self.pf_spots = None

        # Release buffers if they exist
        for name in buffer_names:
            arr = getattr(self, name, None)
            if arr is None:
                continue

            # pyopencl.array.Array holds the underlying cl.Buffer in .base_data
            try:
                base = getattr(arr, "base_data", None)
                if base is not None:
                    base.release()
            except Exception:
                pass

            # Remove attribute so refcount drops
            try:
                delattr(self, name)
            except Exception:
                pass

        # If you stored a total_bytes summary, clear it too
        if hasattr(self, "total_bytes"):
            try:
                delattr(self, "total_bytes")
            except Exception:
                pass

        # Make sure queued commands are done (finish before/after is fine)
        try:
            if hasattr(self, "queue") and self.queue is not None:
                self.queue.finish()
        except Exception:
            pass

        gc.collect()

        if getattr(self, "verbose", False):
            print("OpenCL GPU memory freed.")

    @property
    def orientations(self):
        """(K, 3, 3) orientation matrices (crystal to sample) of the basis, in the frame of the cfg: the grid's, or as
        refined (differentiable.OrientationRefiner). Internally (grid_rot_cpu) they are in the default frame."""
        rot = np.asarray(self.grid_rot_cpu, np.float64).reshape(-1, 3, 3)
        return rot.copy() if self.frame is None else np.matmul(self.frame, rot)

    @property
    def coeff_shape(self):
        """Shape of a coefficient array, (K, Ny, Nx): coeffs[k] is the image of orientation k."""
        return (self.K, self.Ny, self.Nx)

    @property
    def data_shape(self):
        """Shape of a data array, (N_Omega, My, N_eta, N_rings): rotation bin, translation, azimuthal bin, ring.
        (The flat form (N_Omega, My, N_seg), N_seg = N_eta * N_rings, is accepted with a DeprecationWarning.)"""
        return data_shape_of(self.N_Omega, self.My, self.N_eta, self.N_peaks)

    @property
    def N_rings(self):
        """Number of rings (data channels per azimuthal bin)."""
        return self.N_peaks
