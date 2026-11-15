from __future__ import annotations
import numpy as np
import time
import gc
from pathlib import Path
from typing import Any, Mapping
import pyopencl as cl
import pyopencl.array as clarray
import gratopy
from pyclblast import gemmStridedBatched
from ..utils.grid import Grid
from ..crystallography.material import Material
from ..crystallography.intensity import (as_intensity_model, group_reflections_into_rings,  # noqa: F401
                                         reflection_intensities, ring_intensities)
from scipy.spatial.transform import Rotation as R
from .create_pfo_matrix import build_pf_program
from .quadrature import DEFAULT_TOL, QuadratureRule, grid_sigma_min, setup_quadrature  # noqa: F401
from .pf_kernels import build_all_opencl
from ..utils.device_memory import free_device_bytes
from .pf_generate import CAND_BYTES, NNZ_BYTES, SparsePFGenerator
from .parallel_radon import ParallelRadon
from . import fourier_radon
from ..utils.support import fov_support_mask
from ..utils.arrays import as_host, check_device


AUTO_FFT_PIXELS = 400 * 400  # projector="auto": the FFT projector for grids of more pixels
SPMM_TY = 24  # detector positions per work-group of the sparse products (pf_kernels.cl)

# The sparse PF products of pf_kernels.cl restricted to a subset of the rotation angles: work-group dimension 2 runs
# over the subset; the sinogram is compact (subset angle s at row s), the data rows are those of the full operator
# (angle omegas[s]), and so are the CSR rows unless compact (a CSR of the subset's rows only, generated or transposed
# for it: row s). The arithmetic is that of spmm_pf_forward_c / spmm_pf_adjoint_c.
SUBSET_KERNELS = r"""
#ifndef SPMM_TY
#define SPMM_TY 24
#endif
__kernel void spmm_pf_forward_sub(
    __global const float *sino, __global const int *row_ptr, __global const ushort *col_k, __global const float *val,
    __global float *data, __global const int *omegas, const int My, const int CP, const int Kstride, const int Kb,
    const int KC, __local float *lsino, const int compact)
{
    const int lid = get_local_id(0), ls = get_local_size(0);
    const int j = get_group_id(0) * ls + lid;
    const int y0 = get_group_id(1) * SPMM_TY;
    const int rs = get_group_id(2);
    const int r = omegas[rs];
    const int ny = min(SPMM_TY, My - y0);
    const size_t sline0 = (size_t)rs * My + y0, dline0 = (size_t)r * My + y0;
    const int rr = compact ? rs : r;
    int i = 0, e = 0;
    if (j < CP) { i = row_ptr[rr * CP + j]; e = row_ptr[rr * CP + j + 1]; }
    const int nonempty = i < e;
    float acc[SPMM_TY];
    #pragma unroll
    for (int t = 0; t < SPMM_TY; ++t) acc[t] = 0.0f;
    for (int k0 = 0; k0 < Kb; k0 += KC) {
        const int kn = min(KC, Kb - k0);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int t = 0; t < ny; ++t) {
            __global const float *src = sino + (sline0 + t) * Kstride + k0;
            for (int kk = lid; kk < kn; kk += ls) lsino[t * KC + kk] = src[kk];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int k1 = k0 + kn;
        for (; i < e; ++i) {
            const int k = col_k[i];
            if (k >= k1) break;
            const float v = val[i];
            #pragma unroll
            for (int t = 0; t < SPMM_TY; ++t)
                if (t < ny) acc[t] += v * lsino[t * KC + (k - k0)];
        }
    }
    if (j < CP && nonempty) {
        #pragma unroll
        for (int t = 0; t < SPMM_TY; ++t)
            if (t < ny) data[(dline0 + t) * CP + j] += acc[t];
    }
}

__kernel void spmm_pf_adjoint_sub(
    __global const float *data, __global const int *row_ptr, __global const ushort *col_j, __global const float *val,
    __global float *sino, __global const int *omegas, const int My, const int Kb, const int CP, const int Kstride,
    const float alpha, const int JC, __local float *ldata, const int compact)
{
    const int lid = get_local_id(0), ls = get_local_size(0);
    const int k = get_group_id(0) * ls + lid;
    const int y0 = get_group_id(1) * SPMM_TY;
    const int rs = get_group_id(2);
    const int r = omegas[rs];
    const int ny = min(SPMM_TY, My - y0);
    const size_t sline0 = (size_t)rs * My + y0, dline0 = (size_t)r * My + y0;
    const int rr = compact ? rs : r;
    int i = 0, e = 0;
    if (k < Kb) { i = row_ptr[rr * Kb + k]; e = row_ptr[rr * Kb + k + 1]; }
    float acc[SPMM_TY];
    #pragma unroll
    for (int t = 0; t < SPMM_TY; ++t) acc[t] = 0.0f;
    for (int j0 = 0; j0 < CP; j0 += JC) {
        const int jn = min(JC, CP - j0);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int t = 0; t < ny; ++t) {
            __global const float *src = data + (dline0 + t) * CP + j0;
            for (int jj = lid; jj < jn; jj += ls) ldata[t * JC + jj] = src[jj];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int j1 = j0 + jn;
        for (; i < e; ++i) {
            const int j = col_j[i];
            if (j >= j1) break;
            const float v = val[i];
            #pragma unroll
            for (int t = 0; t < SPMM_TY; ++t)
                if (t < ny) acc[t] += v * ldata[t * JC + (j - j0)];
        }
    }
    if (k < Kb) {
        #pragma unroll
        for (int t = 0; t < SPMM_TY; ++t)
            if (t < ny) sino[(sline0 + t) * Kstride + k] = alpha * acc[t];
    }
}

// data rows omegas[s] (each My * CP values) <- 0
__kernel void zero_rows(__global float *data, __global const int *omegas, const ulong row, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const size_t s = i / row;
        data[(size_t)omegas[s] * row + (i - s * row)] = 0.0f;
    }
}
"""
SPARSE_BATCH_MAX = 1024  # largest batch of the sparse modes (sparse_batch_size)
SPARSE_MIN_BATCHES = 4   # sparse modes: at least this many batches, if they hold at least the dense batch


def _rotate_axes(rot, axes, block=2000):
    """einsum("kij,aj->kai", rot, axes), on blocks of orientations in a thread pool (numpy releases the GIL)."""
    rot = np.asarray(rot, dtype=np.float64)
    K = len(rot)
    if K <= block:
        return np.einsum("kij,aj->kai", rot, axes)
    import os
    from concurrent.futures import ThreadPoolExecutor
    out = np.empty((K, len(axes), 3), dtype=np.result_type(rot, axes))
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    def run(lo):
        out[lo:lo + block] = np.einsum("kij,aj->kai", rot[lo:lo + block], axes)
    with ThreadPoolExecutor(max(1, min(8, n))) as ex:
        list(ex.map(run, range(0, K, block)))
    return out


class SinglePhaseForwardOperator:
    """Single-material pole-figure forward operator on GPU.

    Computes  data = PF @ Radon(coeffs)  and its adjoint, where PF is the
    pole-figure transform and Radon is the parallel-beam projection.
    All heavy computation runs on OpenCL.
    """

    # projector modes of the native ParallelRadon: "auto" times the tiled and plain kernels once per operator. Subclasses
    # that project with their own kernels (the local operator) set False: no timing, no tiled build.
    _RADON_TILED = "auto"

    coefficient_layout = "dense"   # coefficients (K, Ny, Nx); "local": LocalSinglePhaseForwardOperator's patches
    _pf_forward_csr = True         # the sparse modes keep (or transpose to) the forward CSR for the PF products

    def __init__(
        self,
        cfg: Mapping[str, Any],
        material: Material,
        grid: Grid,
        max_gb: float,
        verbose: bool = False,
        normalized: bool = False,
        ctx: cl.Context | None = None,
        queue: cl.CommandQueue | None = None,
        pf_mode: str = "auto",
        sparse_max_fill: float = 0.3,
        sparse_max_fill_partial: float = 0.1,
        sparse_max_gb: float | None = None,
        projector: str = "auto",
        radon_kernel: str | None = None,
        fft_max_gb: float = 1.5,
        reserve_coefficient_arrays: int = 3,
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
            Experiment configuration (keys: Nx, Ny, My, N_Omega, N_eta, angle_range,
            wavelength, detector_direction_origin, etc.). Optional ``voxel_size``: the edge of a
            reconstruction pixel in translation steps (detector bins), e.g. 0.5 for a grid twice as
            fine as the scan (Nx, Ny then count the finer pixels; the image stays centred on the
            rotation axis; coefficients are densities, so their scale does not change with it).
            Not given: the image is Nx bins wide (pixel = one step for Nx >= Ny), as before.
        material : Material
            Crystallographic material with reflections and symmetry.
        grid : Grid
            Orientation discretisation tree.
        max_gb : float
            GPU memory budget (GB) for K-batching.
        verbose : bool
            Print buffer allocation summary.
        normalized : bool
            If True, every ring has the same weight (the data are normalised per ring). If False, each ring is
            scaled by its integrated intensity predicted from the structure factors (the material needs an atomic
            basis: Material.from_cif or Material.from_sites), see crystallography/intensity.py.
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
            Existing OpenCL context/queue; created automatically if None.
        pf_mode : {"auto", "sparse", "generated", "dense"}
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
            * ``"auto"`` (default): sparse, unless the fill fraction of the first
              batch exceeds ``sparse_max_fill``, or exceeds ``sparse_max_fill_partial``
              and both CSR copies would not fit in ``sparse_max_gb`` (then dense). A
              sparse matrix that does not fit is stored in part and generated in part.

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
        projector : {"auto", "native", "fft", "gratopy"}
            Parallel-beam Radon transform used for the tomographic part.
            ``"native"`` is diffractom's ParallelRadon, vectorised over the orientations;
            ``"gratopy"`` uses gratopy (pixel samples spread onto the detector bins with a
            hat weight; with ``radon_kernel="hat"`` the two agree to float32 rounding); the
            native one is 2-8x faster for many orientations.
            ``"fft"`` (FourierRadon) computes the projections through the Fourier slice
            theorem (needs pyvkfft): the same geometry, a more accurate discretisation
            (against exact line integrals about 1e-5 instead of 0.5-1.5 %, so results
            differ from the native projector by about 1 %), and faster for large grids.
            ``"auto"`` (default): "fft" for grids of more than 400 x 400 pixels (if pyvkfft
            is installed), "native" otherwise.
        radon_kernel : {None, "trapezoid", "hat"}
            Only for the native projector: how a pixel is spread over the detector bins (see ParallelRadon).
            Default (None): "trapezoid", the pixel's footprint on the detector (distance-driven).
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
        quadrature : "auto", "midpoint" or QuadratureRule
            How a PF entry, the mean of the pole density over an (omega, eta) bin, is integrated.
            "auto" (default): tensor-product Gauss-Legendre (k panels of p points per direction; p = 1
            is the midpoint rule) with the fewest nodes per bin whose error bound is at most
            quadrature_tol of the peak density, for the smallest sigma of the grid (bound and
            derivation: operators/quadrature.py). Where one node per bin is enough, it is the midpoint
            rule of earlier versions (identical results). "midpoint": equal sub-bins,
            cfg["N_Omega_subdivisions"] x cfg["N_eta_subdivisions"] (default 1 x 1), the behaviour
            before 2026-10-29. A QuadratureRule sets the rule explicitly. The chosen rule and its bound:
            op.quadrature, op.quadrature_bound.
        quadrature_tol : float
            Tolerance of "auto": bound on the error of a PF entry relative to the peak of a pole's
            density, including the cut of the Gaussian (exp(-pf_cutoff_sigma^2 / 2)). Default 0.05.
        reserve_coefficient_arrays : int
            Coefficient-sized (K, Ny, Nx) arrays the default sparse-PF budget leaves room for
            on the GPU: 3 (default) for FISTA with the fused update (2 arrays and a margin),
            0 when the solver streams the coefficients from host memory.
        **kwargs
            Override any cfg key (e.g. ``N_Omega=50``).
        """

        self.reserve_coefficient_arrays = int(reserve_coefficient_arrays)
        self.pf_cutoff_sigma = pf_cutoff_sigma
        self.sparse_batch_max = int(sparse_batch_max)
        # compile option of the PF kernels (none by default: their built-in threshold 6.0f)
        self.pf_cut_options = [] if pf_cutoff_sigma is None else [f"-DPF_CUT={float(pf_cutoff_sigma) ** 2 / 2!r}f"]

        # --- context / queue ---
        if ctx is not None and queue is not None:
            self.ctx = ctx
            self.queue = queue
        else:
            self.ctx = cl.create_some_context(interactive=False)
            self.queue = cl.CommandQueue(self.ctx)

        
        # Keyword arguments override cfg values (e.g. N_Omega=50 overrides cfg['N_Omega'])
        self.cfg = {**cfg, **kwargs}
        self.normalized = normalized
        self.intensity_model = as_intensity_model(intensity_model)
        self.material = material
        self.grid = grid
        self.verbose = verbose
        self.N_eta = self.cfg['N_eta']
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
        self.Nx = self.cfg['Nx']
        self.Ny = self.cfg['Ny']
        self.My = self.cfg['My']
        self.N_Omega = self.cfg['N_Omega']
        self.cor_offset = self.cfg['cor_offset']
        vs = self.cfg.get('voxel_size')
        # width of the image in detector bins (legacy: Nx, i.e. one bin per pixel for Nx >= Ny)
        self.voxel_size = None if vs is None else float(vs)
        self.image_width = float(self.Nx) if vs is None else float(vs) * max(self.Nx, self.Ny)
        self.angle_range = np.array(self.cfg['angle_range'])/180*np.pi
        delta = (self.angle_range[1] - self.angle_range[0]) / self.N_Omega
        # Coarse angles centered in their intervals (for gratopy projection)
        self.angles = np.linspace(self.angle_range[0], self.angle_range[1], self.N_Omega, endpoint=False) + delta / 2
        self.eta_angle_range = np.array(self.cfg.get('eta_angle_range', [0, 360])) / 180 * np.pi
        eta_delta = (self.eta_angle_range[1] - self.eta_angle_range[0]) / self.N_eta
        # Coarse eta bin centres
        self.eta_angles = np.linspace(self.eta_angle_range[0], self.eta_angle_range[1], self.N_eta, endpoint=False) + eta_delta / 2
        # --- quadrature over each (omega, eta) bin: the nodes angles_subdivided, eta_angles_subdivided
        # (N_Omega_subdivisions, N_eta_subdivisions per bin) and their weights ---
        setup_quadrature(self, quadrature, quadrature_tol, grid_sigma_min(self.grid))
        self.quad_weights_gpu = clarray.to_device(
            self.queue, self.quad_weights_cpu if self.quad_weights_cpu is not None else np.ones(1, np.float32))

        self.pf_batch_max_gb = float(max_gb)


        # --- build kernels ---
        self.prg, self.k, self.pf_prg = build_all_opencl(self.ctx, ts=16)
        if self.reflection_two_theta:
            self.pf_cut_options = self.pf_cut_options + ["-DAXIS_THETA"]
        self.pf_prg = build_pf_program(self.ctx, self.pf_cut_options + self.quad_options)
        self.pfmatrix_eval_kernel = cl.Kernel(self.pf_prg, "pfmatrix_eval")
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
        if projector not in ("auto", "native", "fft", "gratopy"):
            raise ValueError(f"projector must be 'auto', 'native', 'fft' or 'gratopy', not {projector!r}")
        if projector == "auto":
            projector = "fft" if self.Nx * self.Ny > AUTO_FFT_PIXELS and fourier_radon.available() else "native"
        if radon_kernel is None:
            radon_kernel = "trapezoid" if projector == "native" else "hat"
        if radon_kernel != "hat" and projector != "native":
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
        if projector == "gratopy" and self.voxel_size is not None:
            raise NotImplementedError("voxel_size with the gratopy projector (use 'native' or 'fft')")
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
            self.PS = None
        elif projector == "native":
            self.radon = ParallelRadon(
                self.queue,
                (self.Nx, self.Ny),
                self.angles,
                self.My,
                image_width=self.image_width,
                detector_width=self.My,
                detector_shift=self.cor_offset,
                angle_weights=angle_weight,
                bins_per_item=3,
                kernel=radon_kernel,
                tiled=self._RADON_TILED,
            )
            self.PS = None
        else:
            self._make_gratopy_settings()
        assert self.queue.context.int_ptr == self.ctx.int_ptr


        # Allocate buffers
        self.allocate_coefficient_buffer()

        self.ring_factors = None     # (K, N_peaks) per-orientation ring factors (set_ring_factors), None = off
        self._kfac_gpu = None
        # --- PF matrix mode ---
        if pf_mode not in ("dense", "sparse", "generated", "auto"):
            raise ValueError(f"pf_mode must be 'dense', 'sparse', 'generated' or 'auto', not {pf_mode!r}")
        self.pf_mode = pf_mode
        self._pf_cached = False  # dense mode, single batch: PF matrix already in _basis_batch_kmax
        self.sparse_batches = None
        self.pf_gen = None  # generator (batches not stored, or stored without the forward CSR)
        self.pf_storage = None
        if sparse_max_gb is None:
            sparse_max_gb = self.default_sparse_budget_gb()
        # how the PF matrix was set up (differentiable.set_pf_parameters rebuilds it the same way)
        self._pf_build = dict(mode=pf_mode, max_fill=sparse_max_fill, max_gb=sparse_max_gb,
                              max_fill_partial=sparse_max_fill_partial)
        self._pf_version = 0
        if pf_mode != "dense":
            self.build_sparse_pf(**self._pf_build)
        if self.verbose:
            if self.pf_mode == "generated":
                how = f"{len(self.batches)} batches, stored: {self.pf_storage}, the others generated in every call"
            elif self.pf_mode == "sparse" or len(self.batches) == 1:
                how = "evaluated once"
            else:
                how = f"re-evaluated in {len(self.batches)} batches per call"
            print(f"PF matrix: {self.pf_mode}, {how}")


    def _make_gratopy_settings(self):
        self.PS = gratopy.ProjectionSettings(
            self.queue,
            gratopy.PARALLEL,
            (self.Nx, self.Ny, self.K_batch_max),
            self.angles,
            n_detectors=self.My,
            image_width=self.image_width,
            detector_width=self.My,
            detector_shift=self.cor_offset,
            angle_weights=np.full(len(self.angles), np.pi / len(self.angles)),  # adjoint = transpose (see above)
        )


    def support_mask(self):
        """(Ny, Nx) bool mask of the pixels inside the field of view at every projection angle."""
        return fov_support_mask(self.Nx, self.Ny, self.My, angles=self.angles, image_width=self.image_width,
                                detector_width=self.My, detector_shift=self.cor_offset)

    def detector_coordinates(self):
        """Compute probed unit-sphere coordinates for all (omega, eta, peak) combinations.

        Coords shape: (N_Omega, N_Omega_subdivisions, N_eta, N_eta_subdivisions, N_peaks, 3)
        """
        wavelength_A = 12.398 / self.cfg["energy"]
        self.two_theta_peaks = 2.0 * np.arcsin(
            np.linalg.norm(self.h_cpu, axis=1) / (4.0 * np.pi) * wavelength_A
        ).astype(np.float32)
        if self._ring_two_theta is not None:
            self.two_theta_peaks = self._ring_two_theta.copy()
        elif self._custom_rings:
            # the overlap-weighted mean two-theta of a window's reflections (computed as for one ring)
            h = np.asarray(self.material.h_vecs, dtype=np.float32)
            tth = 2.0 * np.arcsin(np.linalg.norm(h, axis=1) / (4.0 * np.pi) * wavelength_A).astype(np.float32)
            self.two_theta_peaks = np.array([np.average(tth[ix], weights=w) if w.sum() > 0 else tth[ix[0]]
                                             for ix, w in zip(self.ring_reflections, self.ring_overlap)],
                                            dtype=np.float32)

        S_eta = self.N_eta_subdivisions

        # Eta sub-bin centres: (N_eta, S_eta)
        eta_angles_2d = self.eta_angles_subdivided.reshape(self.N_eta, S_eta)

        det_dir_origin = np.array(self.cfg["detector_direction_origin"])
        det_dir_pos90 = np.array(self.cfg["detector_direction_positive_90"])
        p_direction_0 = np.array(self.cfg['p_direction_0'])
        k0 = np.asarray(self.cfg["k_direction_0"])

        N_fine_omega = self.N_Omega * self.N_Omega_subdivisions
        Rmats = R.from_rotvec(self.angles_subdivided[:, None] * k0).as_matrix()

        if self.reflection_two_theta:
            # stored once for all channels: u(omega, eta) (the in-plane part) and w(omega) (the rotated p0); the kernels
            # form v = cos(theta) u - sin(theta) w with the Bragg angle of each pole axis
            dirs_zero = (np.cos(eta_angles_2d)[..., np.newaxis] * det_dir_origin[np.newaxis, np.newaxis, :]
                         + np.sin(eta_angles_2d)[..., np.newaxis] * det_dir_pos90[np.newaxis, np.newaxis, :])
            self.coords_cpu = np.asarray(np.einsum('oij,esi->oesj', Rmats, dirs_zero).reshape(
                self.N_Omega, self.N_Omega_subdivisions, self.N_eta, S_eta, 3), dtype=np.float32, order="C")
            self.coords_gpu = clarray.to_device(self.queue, self.coords_cpu)
            self.w_cpu = np.asarray(np.einsum('oij,i->oj', Rmats, p_direction_0), dtype=np.float32, order="C")
            self.w_gpu = clarray.to_device(self.queue, self.w_cpu)
            return

        coords_list = []
        for tt in self.two_theta_peaks:
            twothetahalf = tt / 2.0

            # Zero-rotation-frame directions: (N_eta, S_eta, 3)
            dirs_zero = (
                np.cos(eta_angles_2d)[..., np.newaxis] * det_dir_origin[np.newaxis, np.newaxis, :]
                + np.sin(eta_angles_2d)[..., np.newaxis] * det_dir_pos90[np.newaxis, np.newaxis, :]
            )

            # Apply 2theta tilt
            dirs_zero = dirs_zero * np.cos(twothetahalf) - np.sin(twothetahalf) * p_direction_0

            # Rotate by all omega angles: (N_fine_omega, N_eta, S_eta, 3)
            probed = np.einsum('oij,esi->oesj', Rmats, dirs_zero)

            # Reshape: (N_Omega, N_Omega_sub, N_eta, S_eta, 3)
            coords = probed.reshape(self.N_Omega, self.N_Omega_subdivisions, self.N_eta, S_eta, 3)
            coords_list.append(coords)

        # Stack over peaks → (N_Omega, N_Omega_sub, N_eta, S_eta, N_peaks, 3)
        coords_cpu = np.stack(coords_list, axis=-2)
        self.coords_cpu = np.asarray(coords_cpu, dtype=np.float32, order="C")
        max_alloc = self.queue.device.max_mem_alloc_size
        if self.coords_cpu.nbytes > max_alloc:
            raise MemoryError(
                f"the probed directions of the quadrature nodes ({self.coords_cpu.nbytes / 1024**3:.1f} GB for "
                f"{self.N_Omega_subdivisions} x {self.N_eta_subdivisions} nodes per bin) exceed the largest GPU buffer "
                f"({max_alloc / 1024**3:.1f} GB): use a larger quadrature_tol or a QuadratureRule with fewer nodes")
        self.coords_gpu = clarray.to_device(self.queue, self.coords_cpu)




    def transfer_material_parameters_to_gpu(self):
        """Upload reciprocal-lattice vectors, intensities and symmetry ops to GPU.

        One entry per ring: the h-vectors are those of the first reflection of
        each ring (they only set the ring's two-theta), the intensity of a ring
        is the sum over its reflections.
        """
        first = [refl[0] for refl in self.ring_reflections]
        self.h_cpu_normed = np.asarray(self.material.h_vecs_normed, dtype=np.float32)[first].copy(order="C")
        self.h_cpu = np.asarray(self.material.h_vecs, dtype=np.float32)[first].copy(order="C")
        self.h_gpu_normed = clarray.to_device(self.queue, self.h_cpu_normed)

        if self.normalized:
            self.intens_cpu = np.ones(len(self.ring_reflections), dtype=np.float32)
        else:
            wavelength = 12.398 / float(self.cfg["energy"])
            if not self._custom_rings:
                ring_I = ring_intensities(self.material, self.ring_reflections, wavelength, self.intensity_model)
            else:
                refl_I = reflection_intensities(self.material, wavelength, self.intensity_model)
                ring_I = np.array([np.sum(refl_I[ix] * w) for ix, w in zip(self.ring_reflections, self.ring_overlap)])
            bad = (ring_I < 0) if self._custom_rings else (ring_I <= 0)     # a window may hold nothing of this phase
            if not np.all(np.isfinite(ring_I)) or np.any(bad) or not np.any(ring_I > 0):
                raise ValueError(
                    "normalized=False needs the ring intensities predicted from structure factors, but the material "
                    "has no atomic basis or a ring has zero intensity. Build it with Material.from_cif or "
                    "Material.from_sites (or use normalized=True).")
            self.intens_cpu = ring_I.astype(np.float32)
            if self.verbose:
                print("ring intensities (relative to the strongest): "
                      + " ".join(f"{v:.3f}" for v in ring_I / ring_I.max()))
        self.intens_gpu = clarray.to_device(self.queue, self.intens_cpu)

        self.sym_ops_cpu = np.asarray(self.material.point_group_matrices, dtype=np.float32, order="C")
        self.sym_ops_gpu = clarray.to_device(self.queue, self.sym_ops_cpu)



    def transfer_grid_parameters_to_gpu(self):
        """
        Transfer active orientation grid parameters (rotations + sigmas)
        from Grid objects to GPU.
        """

        if hasattr(self.grid, "leaf_arrays"):  # MatrixGrid: arrays, no per-node objects
            mats, sigmas = self.grid.leaf_arrays()
            self.K = len(mats)
            self.grid_inv_cpu = np.ascontiguousarray(mats.transpose(0, 2, 1).reshape(self.K, 9), dtype=np.float32)
            self.grid_inv_gpu = clarray.to_device(self.queue, self.grid_inv_cpu)
            self.grid_rot_cpu = np.asarray(mats, dtype=np.float64)
            self.sigma_cpu = np.asarray(sigmas, dtype=np.float32)
            return

            # --- extract active leaf nodes ---
        active_indices = self.grid.active_leaf_nodes()
        nodes = [self.grid.nodes[i] for i in active_indices]
        self.K = len(nodes)

            # --- inverse rotations ---
        self.grid_inv_cpu = np.stack(
            [n.R.inv().as_matrix().reshape(-1) for n in nodes],
            axis=0
            ).astype(np.float32)

        self.grid_inv_gpu = clarray.to_device(self.queue, self.grid_inv_cpu)

            # --- rotations (for the poles in the sample frame) ---
        self.grid_rot_cpu = np.stack([n.R.as_matrix() for n in nodes], axis=0)

            # --- sigma per node ---
        self.sigma_cpu = np.array(
            [node.sigma for node in nodes],
            dtype=np.float32
            )



    def set_window_parallax(self, windows, sigma, distance, positions=None, covariances=None, lorentz=0.0, gamma=None):
        """Window fractions with sample parallax (see the ``window_parallax`` option). Call before the PF matrix is
        built, or rebuild it afterwards (positions in grid order: the operator's orientations)."""
        from ..differentiable.absorption import image_direction
        P, A, K = self.N_peaks, self.N_axes, self.K
        win = np.asarray(windows, np.float64).reshape(P, 2)
        st = np.asarray(self.axis_start_cpu); ch = np.repeat(np.arange(P), np.diff(st))
        tth = np.asarray(self.axis_two_theta_built, np.float64) if self.reflection_two_theta else np.asarray(self.two_theta_peaks, np.float64)[ch]
        sig = np.asarray(sigma, np.float64)
        sig_a = np.broadcast_to(sig, (A,)) if sig.ndim == 0 or sig.size == A and sig.size != P else sig.reshape(P)[ch]
        px = self.image_width / max(self.Nx, self.Ny)                         # translation steps per pixel
        cxy = np.array([(self.Nx - 1) / 2, (self.Ny - 1) / 2])
        pos = np.zeros((K, 2)) if positions is None else (np.asarray(positions, np.float64).reshape(K, 2) - cxy) * px
        cov = np.zeros((K, 3)) if covariances is None else np.asarray(covariances, np.float64).reshape(K, 3) * px ** 2
        p0 = np.asarray(self.cfg["p_direction_0"], np.float64)[:2]
        b = image_direction(self, p0, np.asarray(self.angles))                # (R, 2) beam (downstream) in (col, row)
        self.window_parallax = dict(windows=win, sigma=sig_a, distance=float(distance), positions=positions, covariances=covariances,
                                    lorentz=float(lorentz), gamma=gamma)
        self.wp_options = ["-DWINDOW_PARALLAX"]
        f2 = lambda a: clarray.to_device(self.queue, np.ascontiguousarray(a, np.float32).view(cl.cltypes.float2).reshape(-1))
        f4 = lambda a: clarray.to_device(self.queue, np.ascontiguousarray(a, np.float32).view(cl.cltypes.float4).reshape(-1))
        self.wp_pos = f2(pos)
        self.wp_cov = f4(np.concatenate([cov, np.zeros((K, 1))], 1))
        self.wp_b = f2(b)
        gam = np.sqrt(2 * np.log(2)) * sig_a if gamma is None else np.broadcast_to(np.asarray(gamma, np.float64), (A,))
        self.wp_ax = f4(np.stack([tth, np.sin(tth) * np.cos(tth), sig_a ** 2, gam], 1))
        self.wp_eta = np.float32(lorentz)
        self.wp_ch = f2(win)
        self.wp_invD = np.float32(1.0 / float(distance))
        if getattr(self, "pf_gen", None) is not None:                         # the generator's program needs the option
            self.pf_gen = None

    def wp_args(self):
        """Extra arguments of the PF generator's evaluate kernel (window_parallax)."""
        if not self.wp_options:
            return []
        return [self.wp_pos.data, self.wp_cov.data, self.wp_b.data, self.wp_ax.data, self.wp_ch.data, self.wp_invD, self.wp_eta]

    def transfer_pole_axes_to_gpu(self):
        """
        Upload the distinct pole axes of every ring, rotated into the sample
        frame of every orientation, for the pfmatrix_eval_poles kernel.

        The symmetry images S_g h of a reflection coincide in groups: for the
        cubic point group, the 24 images span only 3-12 distinct axes (up to
        sign). The PF summand is even in the sign of the axis, so each distinct
        axis is evaluated once, weighted by the number of images on it. This
        gives the same sum as looping over all symmetry operators.

        A ring with several reflection families (e.g. (333) and (511)) sums the
        images of all of them, each family weighted by its share
        w_f = m_f / sum(m) of the ring's multiplicity (or of its intensity, if
        the PF matrix is scaled by intensity), so that every pole of the ring
        counts equally. A single-family ring has w_f = 1, i.e. the plain sum.
        """
        h = np.asarray(self.material.h_vecs_normed, dtype=np.float64)
        sym = np.asarray(self.material.point_group_matrices, dtype=np.float64).reshape(-1, 3, 3)
        multiplicity = np.asarray(self.material.reflections["multiplicity"], dtype=np.float64)
        intensities = np.asarray(self.material.intensities(), dtype=np.float64)
        if not self.normalized:
            # family shares of a ring by their integrated intensity (m |F|^2; the Lorentz and data factors are the
            # same within a ring)
            intensities = reflection_intensities(self.material, 12.398 / float(self.cfg["energy"]),
                                                 self.intensity_model)

        axes, counts, start = [], [], [0]
        self.ring_family_weights = []
        two_theta_refl = 2.0 * np.arcsin(np.linalg.norm(np.asarray(self.material.h_vecs, dtype=np.float64), axis=1) / (4.0 * np.pi)
                                         * (12.398 / float(self.cfg["energy"])))
        axis_tth = []
        for refl, overlap in zip(self.ring_reflections, self.ring_overlap):
            share = (intensities[refl] if not self.normalized else multiplicity[refl]) * overlap
            if overlap.sum() <= 0:                          # an empty window (intensity 0): any valid shares
                share = multiplicity[refl].copy()
            if not np.all(np.isfinite(share)) or share.sum() <= 0:
                share = multiplicity[refl] * overlap
            share = share / share.sum()
            self.ring_family_weights.append(share)

            images, weights = [], []
            for f, w in zip(refl, share):
                img = sym @ h[f]                                       # (G, 3)
                images.append(img)
                weights.append(np.full(len(img), w))
            images = np.concatenate(images)
            weights = np.concatenate(weights)
            image_tth = np.repeat(two_theta_refl[refl], len(sym))
            # canonical sign: first non-zero component positive
            first = np.argmax(np.abs(images) > 1e-6, axis=1)
            images = images * np.sign(images[np.arange(len(images)), first])[:, None]
            uniq, inverse = np.unique(np.round(images, 6), axis=0, return_inverse=True)
            cnt = np.bincount(inverse.ravel(), weights=weights, minlength=len(uniq))
            axes.append(uniq / np.linalg.norm(uniq, axis=1, keepdims=True))
            counts.append(cnt)
            # Bragg angle of every axis: its reflection's (axes shared by several reflections: their weighted mean; with no
            # weight, an empty window, the plain mean)
            nimg = np.bincount(inverse.ravel(), minlength=len(uniq))
            has = cnt > 0
            tth_ax = np.bincount(inverse.ravel(), weights=image_tth, minlength=len(uniq)) / nimg
            tth_ax[has] = np.bincount(inverse.ravel(), weights=weights * image_tth, minlength=len(uniq))[has] / cnt[has]
            axis_tth.append(tth_ax)
            start.append(start[-1] + len(uniq))
        axes = np.concatenate(axes)
        self.axis_two_theta_built = np.concatenate(axis_tth)  # (N_axes,) the reflections' own two-theta (radians)
        self.pole_axes_cpu = axes          # (N_axes, 3) unit axes in the crystal frame (for the differentiable model)
        self.N_axes = len(axes)
        self.axis_start_cpu = np.asarray(start, dtype=np.int32)
        self.axis_count_cpu = np.concatenate(counts).astype(np.float32)
        assert np.all(np.diff(self.axis_start_cpu) > 0)
        assert np.allclose(np.add.reduceat(self.axis_count_cpu, self.axis_start_cpu[:-1]), len(sym))

        # poles[k, a] = U_k @ axis_a, since dot(S_g h, U_k^-1 v) = dot(U_k S_g h, v); the same einsum on blocks of
        # orientations in threads (each element is computed the same way: bitwise equal to one call)
        poles = _rotate_axes(self.grid_rot_cpu, axes)
        self.poles_gpu = clarray.to_device(self.queue, np.ascontiguousarray(poles, dtype=np.float32))
        self.axis_start_gpu = clarray.to_device(self.queue, self.axis_start_cpu)
        self.axis_count_gpu = clarray.to_device(self.queue, self.axis_count_cpu)
        self._transfer_axis_theta()

        sigma = self.sigma_cpu
        self.inv_sigma2_gpu = clarray.to_device(self.queue, (1.0 / (sigma * sigma)).astype(np.float32))
        self.norm_factor_gpu = clarray.to_device(self.queue, (1.0 / (8.0 * np.pi * sigma * sigma)).astype(np.float32))



    def _transfer_axis_theta(self):
        """sin and cos of the Bragg angle of every pole axis (reflection_two_theta), dummies otherwise. The
        reflections' own angles, moved with their channel when the channel's two_theta was changed (set_pf_parameters)."""
        if not self.reflection_two_theta:
            d = clarray.to_device(self.queue, np.ones(1, np.float32))
            self.axis_sin_gpu, self.axis_cos_gpu, self.w_gpu_or_dummy = d, d, d
            self.axis_two_theta_cpu = None
            return
        tth = self.axis_two_theta_built.copy()
        for p, shift in enumerate(self.channel_two_theta_shift()):
            tth[self.axis_start_cpu[p]:self.axis_start_cpu[p + 1]] += shift
        self.axis_two_theta_cpu = tth
        th = 0.5 * tth
        self.axis_sin_gpu = clarray.to_device(self.queue, np.sin(th).astype(np.float32))
        self.axis_cos_gpu = clarray.to_device(self.queue, np.cos(th).astype(np.float32))
        self.w_gpu_or_dummy = self.w_gpu

    def channel_two_theta_shift(self):
        """(N_peaks,) change of each channel's mean two-theta since the operator was built (radians)."""
        if getattr(self, "_two_theta_built", None) is None:
            self._two_theta_built = np.asarray(self.two_theta_peaks, np.float64).copy()
        return np.asarray(self.two_theta_peaks, np.float64) - self._two_theta_built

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

        if self.projector == "fft":
            pass  # reads and writes the coefficients directly
        elif self.projector == "native":
            # image batch, orientations fastest: (Nx*Ny, K_batch_max)
            self._img_k = _alloc(
                "_img_k",
                (self.Nx * self.Ny * self.K_batch_max,),
                np.float32,
                "C",
            )
        else:
            self.coeffs_sino_F = _alloc(
                "coeffs_sino_F",
                (self.PS.n_detectors, self.PS.n_angles, self.K_batch_max),
                np.float32,
                "F",
            )

            self._coeffs_batch_F = _alloc(
                "_coeffs_batch_F",
                (self.Nx, self.Ny, self.K_batch_max),
                np.float32,
                "F",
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
        for name in ("coeffs_sino_C", "_img_k", "coeffs_sino_F", "_coeffs_batch_F", "_basis_batch_kmax",
                     "coords_gpu", "poles_gpu"):
            a = getattr(self, name, None)
            if a is not None:
                n += a.nbytes
        for sb in (self.sparse_batches or []):
            n += sum(a.nbytes for a in (sb or {}).values())
        if self.pf_gen is not None:
            n += self.pf_gen.nbytes()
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
            "coeffs_sino_F",
            "coeffs_sino_C",
            "_coeffs_batch_F",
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





    def get_pf_batches_for_material(self, K_batch=None):
        """
        Compute K-batching for PF-matrix generation for ONE material: batches of K_batch
        orientations, or (default) as many as a dense PF batch of max_gb holds.

        Returns
        -------
        batches : list of dict
            Each dict contains:
                - k_start
                - k_end
                - K_batch
        """
        
        # ---- dimensions ----
        R = self.N_Omega
        C = self.N_eta
        T = self.N_peaks   # masked theta count
        K = self.K

        bytes_per_float = 4

        # Memory per K after convolution:
        # (R, C, T) per K
        bytes_per_K = R * C * T * bytes_per_float

        max_bytes = self.pf_batch_max_gb * (1024 ** 3)

        # At least one K per batch
        if K_batch is not None:
            K_batch_max = max(1, min(int(K_batch), K))
        elif bytes_per_K >0.01:
            K_batch_max = max(int(max_bytes // bytes_per_K), 1)
             # Safety: never exceed available K
            K_batch_max = min(K_batch_max, K)
        else:
            K_batch_max = 1



        batches = []

        k0 = 0
        while k0 < K:
            k1 = min(k0 + K_batch_max, K)
            batches.append({
                "k_start": k0,
                "k_end": k1,
                "K_batch": k1 - k0,
            })
            k0 = k1

        self.batches = batches
        self.K_batch_max = max(b["K_batch"] for b in self.batches)
        # multiple of 4: the native projector handles 4 orientations per work item
        # (the padding rows of the PF matrix are zero)
        self.K_batch_max = -(-self.K_batch_max // 4) * 4

        # The per-batch buffers are indexed with 32-bit integers by some kernels (the full coefficient
        # and data arrays are not); a smaller max_gb gives smaller batches.
        Kmax = self.K_batch_max
        checks = [("sinogram batch (N_Omega, My, K_batch)", R * self.My * Kmax),
                  ("image batch (Nx, Ny, K_batch)", self.Nx * self.Ny * Kmax)]
        if K_batch is None:  # the dense PF batch (the sparse modes have none)
            checks.append(("PF batch (N_Omega, K_batch, N_eta, N_rings)", R * Kmax * C * T))
        for name, n in checks:
            if n >= 2**31:
                raise ValueError(f"The {name} has {n} elements, more than 2^31 - 1; lower max_gb.")
    


    @property
    def coeff_shape(self):
        """Shape of a coefficient array, (K, Ny, Nx): coeffs[k] is the image of orientation k."""
        return (self.K, self.Ny, self.Nx)

    @property
    def data_shape(self):
        """Shape of a data array, (N_Omega, My, N_seg), N_seg = N_eta * N_rings."""
        return (self.N_Omega, self.My, self.N_seg)

    def direct(self, coeffs):
        """
        The forward operator, allocating its output.

        coeffs : NumPy array (K, Ny, Nx) (converted to C-contiguous float32 if needed), streamed
            to the GPU batch by batch, so no coefficient-sized array is allocated on the GPU;
            returns a NumPy array (N_Omega, My, N_seg).
            Or a pyopencl array (K, Ny, Nx), C-contiguous float32; returns a pyopencl array.
        """
        if isinstance(coeffs, clarray.Array):
            data = clarray.empty(self.queue, self.data_shape, dtype=np.float32)
            self.direct_cl(coeffs, data)
            return data
        from ..optimization.streaming import streamer_for
        x = as_host(coeffs, self.coeff_shape, "coeffs")
        data = clarray.empty(self.queue, self.data_shape, dtype=np.float32)
        st = streamer_for(self)
        st.forward(x.ravel(), data)
        out = data.get()
        data.base_data.release()
        return out



    def _eval_pf_batch(self, k0, Kb):
        """Evaluate the dense PF matrix of orientations k0 .. k0+Kb-1 into
        _basis_batch_kmax, (R, K_batch_max, C, P); rows Kb .. K_batch_max-1 are zero."""
        R = int(self.N_Omega)
        C = int(self.N_eta)
        P = int(self.N_peaks)
        Kmax = self.K_batch_max
        if self.wp_options:
            raise ValueError("window_parallax needs a sparse PF mode (the dense PF path does not apply window fractions)")
        self.pfpoles_kernel(
            self.queue,
            (R * Kmax * C * P,),
            None,
            self.coords_gpu.data,
            self.poles_gpu.data,
            self.axis_start_gpu.data,
            self.axis_count_gpu.data,
            self.inv_sigma2_gpu.data,
            self.norm_factor_gpu.data,
            self.quad_weights_gpu.data,
            self._basis_batch_kmax.data,
            np.int32(R),
            np.int32(Kmax),
            np.int32(C),
            np.int32(P),
            np.int32(self.N_axes),
            np.int32(self.N_Omega_subdivisions),
            np.int32(self.N_eta_subdivisions),
            np.int32(k0),
            np.int32(Kb),
            self.w_gpu_or_dummy.data,
            self.axis_sin_gpu.data,
            self.axis_cos_gpu.data,
        )
        if not self.normalized:
            self._scale_pf_by_intensity_inplace(self._basis_batch_kmax, self.intens_gpu)



    def _dense_pf_batch(self, k0, Kb):
        """Make sure _basis_batch_kmax holds the PF matrix of this batch (dense mode).
        With a single batch the matrix never changes, so it is evaluated only once."""
        if self._pf_cached:
            return
        self._eval_pf_batch(k0, Kb)
        self._pf_cached = len(self.batches) == 1



    def default_sparse_budget_gb(self):
        """
        Default GPU memory budget (GB) for the sparse PF matrix: half of what is
        left of the device memory after a reserve for the solver
        (reserve_coefficient_arrays arrays of the coefficient size (K, Ny, Nx): 3 by
        default, for FISTA with the fused update, 0 when the coefficients are streamed
        from host memory; and 2 of the data size (N_Omega, My, N_seg): the data and
        the prediction/residual), the operator's
        buffers and a 1 GB margin. Device memory means what is free now where the
        driver reports it (NVIDIA through NVML, AMD), else the total. Conservative on
        purpose: the GPU may be shared, and the solver's arrays take priority.
        """
        coeff_bytes = 4 * self.Nx * self.Ny * self.K
        data_bytes = 4 * self.N_Omega * self.My * self.N_seg
        buffers = getattr(self, "total_bytes", None)
        if buffers is None:  # (only computed with verbose=True)
            buffers = 4 * self.K_batch_max * (self.N_Omega * self.My + self.Nx * self.Ny
                                              + self.N_Omega * self.N_eta * self.N_peaks)
        available = self.queue.device.global_mem_size
        free_now = free_device_bytes(self.queue.device)  # other processes' use (a shared GPU), where known
        if free_now is not None:
            available = min(available, free_now)
        free = (available - self.reserve_coefficient_arrays * coeff_bytes - 2 * data_bytes - buffers - 1024**3)
        return 0.5 * max(free, 0) / 1024**3



    def kfac_gpu_or_dummy(self):
        if self._kfac_gpu is None:
            self._kfac_gpu = clarray.zeros(self.queue, 1, np.float32)
        return self._kfac_gpu

    def set_ring_factors(self, factors):
        """Per-orientation ring factors: the predicted intensity of orientation k in ring p is multiplied by
        factors[k, p] (an intensity correction per crystal and reflection family, e.g. extinction or the crystal's
        shape). None switches them off. Only the sparse and generated PF modes (the PF generator) apply them; the
        stored PF matrix is rebuilt as it was set up. Omega subsets are released (set them again). The gradients of
        diffractom.differentiable do not include them."""
        if factors is None:
            if self.ring_factors is None:
                return
            self.ring_factors = None
        else:
            if self.pf_mode == "dense" or self._pf_build["mode"] == "dense":
                raise NotImplementedError("set_ring_factors needs pf_mode 'sparse' or 'generated'")
            f = np.ascontiguousarray(factors, np.float32).reshape(self.K, self.N_peaks)
            self.ring_factors = f
            if self._kfac_gpu is not None:
                self._kfac_gpu.base_data.release()
            self._kfac_gpu = clarray.to_device(self.queue, f.reshape(-1))
        from ..differentiable.update import _rebuild
        _rebuild(self, False, False)

    def build_sparse_pf(self, mode="auto", max_fill=0.3, max_gb=None, max_fill_partial=0.1):
        """
        Set up the sparse PF matrix (SparsePFGenerator): per K-batch, two CSR structures, forward
        rows (r, j) listing orientations and adjoint rows (r, k) listing segments, j = c*P + p.

        The fill fraction is measured on the first (dense-sized) batch. mode "auto": dense if it
        exceeds ``max_fill``, or ``max_fill_partial`` while both CSR copies would not fit in
        ``max_gb``. Otherwise the batches are made larger (sparse_batch_size), and the
        matrix is stored as far as ``max_gb`` allows, in this order of preference:
          both CSRs of every batch;
          the adjoint CSR of every batch (the forward one is transposed from it in every call);
          the adjoint CSRs of the first batches, the others generated in every call (mode "auto";
          mode "sparse" raises MemoryError instead).
        mode "generated": nothing is stored, every batch is generated in every call.
        """
        t0 = time.perf_counter()
        R = int(self.N_Omega)
        CP = int(self.N_eta * self.N_peaks)
        auto = mode == "auto"
        self._batch_cand = {}

        # column indices are stored as 16 bit (orientation within a batch, segment)
        if self.K_batch_max > 65535 or CP > 65535:
            reason = f"K_batch_max = {self.K_batch_max} or N_eta * N_rings = {CP} exceeds the 16-bit index range"
            if not auto:
                raise ValueError(f"Sparse PF matrix: {reason}; use pf_mode='dense' or a smaller max_gb.")
            self.pf_mode = "dense"
            if self.verbose:
                print(f"Sparse PF matrix: {reason}, using the dense PF path")
            return
        if not SparsePFGenerator.usable(self):
            if mode == "generated":
                raise ValueError("pf_mode='generated' needs sigma < 20 degrees for every orientation.")
            return self._build_sparse_from_dense(auto=auto, max_fill=max_fill, max_gb=max_gb)

        # fill fraction of the first batch
        b0 = self.batches[0]
        gen = SparsePFGenerator(self, b0["K_batch"])
        n0 = gen.count_candidates([b0])[0]
        gen.allocate(n0)
        g = gen.generate(b0["k_start"], b0["K_batch"], forward=False)
        n_rows0 = R * b0["K_batch"]
        nnz0 = int(g["row_ptr_a"][n_rows0:n_rows0 + 1].get()[0])
        gen.release()
        fill = nnz0 / (R * b0["K_batch"] * CP)
        reason = None
        if auto and fill > max_fill:
            reason = f"fill fraction {100 * fill:.2f} % > {100 * max_fill:.2f} %"
        elif auto and fill > max_fill_partial and max_gb is not None:
            nb_est = -(-self.K // self.sparse_batch_size(fill))
            both_est = 12 * fill * R * self.K * CP + 4 * (nb_est * (R * CP + 1) + R * self.K + nb_est)
            if both_est > max_gb * 1024**3:
                reason = (f"fill fraction {100 * fill:.2f} % > {100 * max_fill_partial:.2f} % and the whole "
                          f"sparse matrix ({both_est / 1024**3:.1f} GB) does not fit in {max_gb:.1f} GB")
        if reason is not None:
            self.pf_mode = "dense"
            if self.verbose:
                print(f"Sparse PF matrix: {reason}, using the dense PF path")
            return

        # larger batches than a dense PF batch allows; no dense batch buffer
        self._rebatch(self.sparse_batch_size(fill))
        gen = SparsePFGenerator(self, self.K_batch_max)
        # generated mode keeps the candidate offsets of every batch when they fit (below): count and keep them in one pass
        cache_now = mode == "generated" and (max_gb is None or gen.cache_bytes(self.batches) <= max_gb * 1024**3)
        n_cand = gen.count_candidates(self.batches, cache=cache_now)
        self._batch_cand = {int(b["k_start"]): (int(b["K_batch"]), int(n)) for b, n in zip(self.batches, n_cand)}  # generate(cap=)
        ratio = nnz0 / max(n0, 1)  # non-zeros per candidate
        nnz_est = [int(np.ceil(n * ratio)) for n in n_cand]
        nb = len(self.batches)
        ptr_f = 4 * (R * CP + 1)  # forward row pointers of one batch
        ptr_a = [4 * (R * b["K_batch"] + 1) for b in self.batches]
        both = sum(12 * n for n in nnz_est) + nb * ptr_f + sum(ptr_a)
        adj = sum(6 * n for n in nnz_est) + sum(ptr_a)
        budget = np.inf if max_gb is None else max_gb * 1024**3
        if mode == "generated":
            store, n_store = None, 0
        elif both <= budget and self._pf_forward_csr:
            store, n_store = "both", nb
        elif adj <= budget:
            store, n_store = "adjoint", nb
        elif not auto:
            gen.release()
            raise MemoryError(f"Sparse PF matrix: estimated size {adj / 1024**3:.1f} GB (adjoint CSR only) > "
                              f"{max_gb:.1f} GB; use pf_mode='generated' or 'auto', or raise sparse_max_gb.")
        else:
            store, n_store = "adjoint", None  # as many batches as fit

        # the stored batches; when only some fit, room is kept for the candidate offsets of the others
        # (cache_counts: 4 bytes per row instead of ~6 per non-zero, saving a third of their generation)
        sparse_batches = [None] * nb
        nnz_stored = []
        used = 0
        budget_store = budget - (gen.cache_bytes(self.batches) if n_store is None else 0)
        if store is not None:
            gen.allocate(max(n_cand))
            for ib, b in enumerate(self.batches):
                if n_store is None and used + 6 * nnz_est[ib] + ptr_a[ib] > budget_store:
                    break
                try:
                    g = gen.generate(b["k_start"], b["K_batch"], forward=(store == "both"))
                    n_rows = R * b["K_batch"]
                    nnz = int(g["row_ptr_a"][n_rows:n_rows + 1].get()[0])
                    n = max(nnz, 1)
                    keep = dict(row_ptr_a=g["row_ptr_a"].copy(), col_j=g["col_j"][:n].copy(),
                                val_a=g["val_a"][:n].copy())
                    if store == "both":
                        keep.update(row_ptr_f=g["row_ptr_f"].copy(), col_k=g["col_k"][:n].copy(),
                                    val_f=g["val_f"][:n].copy())
                    self.queue.finish()  # NVIDIA allocates on first use: an allocation failure shows here
                except cl.MemoryError:
                    # less memory than the budget assumed (e.g. a GPU shared with other processes): auto
                    # keeps half of what fitted, as the default budget does with the free memory, so that
                    # the generator's scratch, the streaming buffers and the solver's arrays still fit; the
                    # other batches are generated in every call
                    if not auto:
                        raise
                    keep = None
                    fitted = used
                    stored = [i for i in range(ib) if sparse_batches[i] is not None]
                    while stored and used > fitted / 2:
                        i = stored.pop()
                        used -= sum(a.nbytes for a in sparse_batches[i].values())
                        nnz_stored.pop()
                        sparse_batches[i] = None
                    self.queue.finish()
                    if self.verbose:
                        print(f"Sparse PF matrix: device memory ran out at batch {ib} of {nb} "
                              f"({fitted / 1024**3:.1f} GB stored); keeping {len(stored)} batches "
                              f"({used / 1024**3:.1f} GB), generating the rest")
                    break
                sparse_batches[ib] = keep
                nnz_stored.append(nnz)
                used += sum(a.nbytes for a in keep.values())
            self.queue.finish()
        generated = [ib for ib in range(nb) if sparse_batches[ib] is None]

        # scratch buffers for what happens in every call
        if generated or store == "adjoint":
            gen.allocate(max([n_cand[ib] for ib in generated], default=0),
                         max(nnz_stored, default=0) if store == "adjoint" and self._pf_forward_csr else 0)
            self.pf_gen = gen
            # precomputed once: the candidate offsets of the generated batches (generate() skips its counting pass)
            gb = [self.batches[ib] for ib in generated]
            if gb and gen.cache_bytes(gb) <= budget - used:
                try:
                    gen.cache_counts(gb)
                except cl.MemoryError:
                    gen.release_cache()
        else:
            gen.release()
            self.pf_gen = None

        self.sparse_batches = sparse_batches
        self.pf_mode = "generated" if generated else "sparse"
        n_st = nb - len(generated)
        self.pf_storage = "none" if n_st == 0 else store + (f", {n_st} of {nb} batches" if generated else "")
        self.sparse_nnz = sum(nnz_stored) + sum(nnz_est[ib] for ib in generated)
        self.sparse_fill = self.sparse_nnz / (R * self.K * CP)
        if self.verbose:
            scratch = self.pf_gen.nbytes() if self.pf_gen is not None else 0
            print(f"Sparse PF matrix: {self.sparse_nnz} non-zeros{' (estimate)' if generated else ''} "
                  f"(fill {100 * self.sparse_fill:.3f} %), {nb} batches of up to {self.K_batch_max}; "
                  f"stored: {self.pf_storage} ({used / 1024**2:.1f} MB), {len(generated)} generated in every "
                  f"call; scratch {scratch / 1024**2:.1f} MB (counts cached: "
                  f"{(self.pf_gen.cache_bytes() if self.pf_gen is not None else 0) / 1024**2:.1f} MB); "
                  f"set up in {time.perf_counter() - t0:.1f} s")



    def sparse_batch_size(self, fill):
        """
        Orientations per batch for the sparse modes: as many as the batch buffers fit in max_gb,
        at most sparse_batch_max (SPARSE_BATCH_MAX by default), and few enough for SPARSE_MIN_BATCHES batches (a streamed solver
        overlaps the transfers of one batch with the computation of another; with a single batch
        it cannot: K = 1000 streamed took 0.37 s per FISTA iteration with one batch, 0.28 s with 4). Per orientation: the sinogram (N_Omega, My) and image (Ny, Nx)
        batch buffers, room for 5 more image-sized buffers of a solver (staging, gradient batch),
        and the generator's scratch buffers at this fill fraction. At least the dense batch size;
        at most what keeps every batch array below 2^31 elements.

        Measured on an A40 (per orientation, both CSRs stored, 99 x 99 and 400 x 400 pixels): the
        sparse products are ~1.5-3x slower with 128 orientations per batch than with 256 or more,
        and nothing improves beyond ~1024 (the Radon transform runs in slices of 64-128 orientations
        whatever the batch size; the transposition and generation cost per orientation is flat).
        """
        R, CP, npix = self.N_Omega, self.N_seg, self.Nx * self.Ny
        nnz_per_k = 1.1 * fill * R * CP
        bytes_per_k = 4 * (R * self.My + 6 * npix) + 8 * R + (CAND_BYTES + NNZ_BYTES) * nnz_per_k
        kb = int(self.pf_batch_max_gb * 1024**3 // bytes_per_k)
        limit = min(self.sparse_batch_max, (2**31 - 1) // max(R * self.My, npix, int(nnz_per_k) + 1, R))
        return max(self.K_batch_max, min(kb, limit, -(-self.K // SPARSE_MIN_BATCHES)))



    def _rebatch(self, K_batch):
        """Batches of K_batch orientations (sparse modes: no dense PF batch buffer)."""
        old = self.K_batch_max
        for name in ("coeffs_sino_C", "_img_k", "coeffs_sino_F", "_coeffs_batch_F", "_basis_batch_kmax"):
            arr = getattr(self, name, None)
            if arr is not None:
                arr.base_data.release()
                setattr(self, name, None)
        self.get_pf_batches_for_material(K_batch=K_batch)
        if self.projector == "gratopy" and self.K_batch_max != old:
            self._make_gratopy_settings()
        self.allocate_coefficient_buffer(dense=False)



    def _pf_batch(self, ib, forward):
        """The sparse PF matrix of batch ib: stored, transposed from the stored adjoint CSR, or
        generated (scratch buffers, valid until the next call)."""
        sb = self.sparse_batches[ib]
        b = self.batches[ib]
        if sb is None:
            # the batch's own candidate count bounds the per-candidate passes (the scratch is sized for the largest)
            kn = getattr(self, "_batch_cand", {}).get(int(b["k_start"]))
            cap = kn[1] if kn is not None and kn[0] == int(b["K_batch"]) else None
            return self.pf_gen.generate(b["k_start"], b["K_batch"], forward=forward, cap=cap)
        if forward and "row_ptr_f" not in sb:
            return self.pf_gen.transpose(sb, b["K_batch"])
        return sb

    def _pf_batch_sub(self, ib, forward, m):
        """_pf_batch for the angles of subset m: (CSR, compact), compact if its rows are the subset's only
        (generated, or transposed from the stored adjoint CSR), else the stored CSR of all angles."""
        sb = self.sparse_batches[ib]
        b = self.batches[ib]
        if sb is None:
            return self.pf_gen.generate(b["k_start"], b["K_batch"], forward=forward, sub=self._sub_omegas[m],
                                        cap=self._sub_caps[m][ib]), 1
        if forward and "row_ptr_f" not in sb:
            return self.pf_gen.transpose(sb, b["K_batch"], sub=self._sub_omegas[m], cap=self._sub_caps[m][ib]), 1
        return sb, 0



    def _spmm_setup(self):
        """Local size and local-memory chunk of the sparse products (pf_kernels.cl)."""
        if getattr(self, "_spmm", None) is None:
            dev = self.queue.device
            info = cl.kernel_work_group_info.WORK_GROUP_SIZE
            ls = min(512, *(kern.get_work_group_info(info, dev)
                            for kern in (self.k.spmm_pf_forward_c, self.k.spmm_pf_adjoint_c)))
            ls = max(32, 1 << (ls.bit_length() - 1))
            chunk = max(32, (min(44 * 1024, dev.local_mem_size - 4096) // 4) // SPMM_TY)
            self._spmm = (ls, chunk)
        return self._spmm



    def _build_sparse_from_dense(self, auto=False, max_fill=0.1, max_gb=None):
        """
        The sparse PF matrix from the dense batches (for widths the generator does not handle):
        evaluate the PF matrix once and store it per K-batch in two CSR structures. Same
        decisions as build_sparse_pf, except that the fallback is the dense path.
        """
        t0 = time.perf_counter()
        q = self.queue
        R = int(self.N_Omega)
        CP = int(self.N_eta * self.N_peaks)
        Kmax = self.K_batch_max
        ints = lambda *a: [np.int32(v) for v in a]

        # column indices are stored as 16 bit (orientation within a batch, segment)
        if Kmax > 65535 or CP > 65535:
            reason = f"K_batch_max = {Kmax} or N_eta * N_rings = {CP} exceeds the 16-bit index range"
            if not auto:
                raise ValueError(f"Sparse PF matrix: {reason}; use pf_mode='dense' or a smaller max_gb.")
            self.pf_mode = "dense"
            if self.verbose:
                print(f"Sparse PF matrix: {reason}, using the dense PF path")
            return

        def csr(count_kernel, fill_kernel, n_rows, Kb):
            counts = clarray.empty(q, (n_rows,), np.int32)
            count_kernel(q, (n_rows,), None, self._basis_batch_kmax.data, counts.data, *ints(R, Kmax, CP, Kb))
            row_ptr = np.zeros(n_rows + 1, dtype=np.int64)
            np.cumsum(counts.get(), out=row_ptr[1:])
            nnz = int(row_ptr[-1])
            if nnz >= 2**31:
                raise ValueError("Too many non-zeros in one K-batch for int32 indices; lower max_gb.")
            row_ptr_gpu = clarray.to_device(q, row_ptr.astype(np.int32))
            col = clarray.empty(q, (max(nnz, 1),), np.uint16)
            val = clarray.empty(q, (max(nnz, 1),), np.float32)
            fill_kernel(q, (n_rows,), None, self._basis_batch_kmax.data, row_ptr_gpu.data, col.data, val.data,
                        *ints(R, Kmax, CP, Kb))
            return row_ptr_gpu, col, val, nnz

        sparse_batches = []
        nnz_total = 0
        for ib, b in enumerate(self.batches):
            k0, Kb = b["k_start"], b["K_batch"]
            self._eval_pf_batch(k0, Kb)
            row_ptr_f, col_k, val_f, nnz = csr(self.k.pf_count_rows_fwd, self.k.pf_fill_rows_fwd, R * CP, Kb)
            if ib == 0:
                fill = nnz / (R * Kb * CP)
                # two CSR copies (16-bit index + 32-bit value) plus the row pointers of all batches
                est_gb = (12 * fill * R * self.K * CP + 4 * (len(self.batches) * R * CP + R * self.K)) / 1024**3
                reason = None
                if auto and fill > max_fill:
                    reason = f"fill fraction {100 * fill:.2f} % > {100 * max_fill:.2f} %"
                elif max_gb is not None and est_gb > max_gb:
                    reason = f"estimated size {est_gb:.1f} GB > {max_gb:.1f} GB"
                    if not auto:
                        raise MemoryError(f"Sparse PF matrix: {reason}; use pf_mode='dense' or raise sparse_max_gb.")
                if reason is not None:
                    for arr in (row_ptr_f, col_k, val_f):
                        arr.base_data.release()
                    self.pf_mode = "dense"
                    if self.verbose:
                        print(f"Sparse PF matrix: {reason}, using the dense PF path")
                    return
            row_ptr_a, col_j, val_a, nnz_a = csr(self.k.pf_count_rows_adj, self.k.pf_fill_rows_adj, R * Kb, Kb)
            assert nnz_a == nnz
            sparse_batches.append(dict(row_ptr_f=row_ptr_f, col_k=col_k, val_f=val_f,
                                       row_ptr_a=row_ptr_a, col_j=col_j, val_a=val_a))
            nnz_total += nnz
        q.finish()

        self.sparse_batches = sparse_batches
        self.pf_mode = "sparse"
        self.sparse_nnz = nnz_total
        self.sparse_fill = nnz_total / (R * self.K * CP)
        # the dense batch buffer is only needed to build the sparse matrix
        self._basis_batch_kmax.base_data.release()
        self._basis_batch_kmax = None
        if self.verbose:
            nbytes = sum(a.nbytes for sb in sparse_batches for a in sb.values())
            print(f"Sparse PF matrix: {nnz_total} non-zeros (fill {100 * self.sparse_fill:.3f} %), "
                  f"{nbytes / 1024**2:.1f} MB, built in {time.perf_counter() - t0:.1f} s")



    def set_omega_subsets(self, subsets):
        """
        Subsets of the rotation angles for the subset forms of the operator (direct_cl / adjoint_cl with subset=m):
        A_m is A restricted to the data rows of the angles in subset m, computed at the cost of those angles only
        (the projection and the PF product of the other angles are skipped), for ordered-subset and stochastic
        solvers.

        subsets : int M (M interleaved subsets, angle i in subset i % M: every subset spans the whole rotation) or a
            list of arrays of angle indices. Returns the list of index arrays (sorted).

        Needs the native or the FFT projector and the sparse PF modes ("sparse", "generated"). Batches whose PF
        matrix is generated in every call generate the rows of the subset's angles only, and a stored adjoint CSR
        is transposed for those rows only. The adjoint of subset m is the transpose of A_m, and the subset adjoints
        of a partition sum to the full adjoint.

        Cost: the native projector and the PF products of a subset scale with its angles (the forward projection
        of a subset costs up to ~1.5x its share, see ParallelRadon tiled). The FFT projector's 2D FFTs of the
        images (and of the backprojection grid) do not: they are done in every subset call, so a pass over M
        subsets does them M times.
        """
        if self.projector not in ("native", "fft"):
            raise NotImplementedError(f"omega subsets need projector 'native' or 'fft' (this operator: "
                                      f"{self.projector!r})")
        if self.pf_mode not in ("sparse", "generated"):
            raise NotImplementedError(f"omega subsets need pf_mode 'sparse' or 'generated' (this operator: "
                                      f"{self.pf_mode!r})")
        R = int(self.N_Omega)
        if np.isscalar(subsets):
            M = int(subsets)
            if not 1 <= M <= R:
                raise ValueError(f"the number of subsets must be between 1 and N_Omega = {R}")
            subsets = [np.arange(m, R, M) for m in range(M)]
        out = []
        for s in subsets:
            s = np.unique(np.asarray(s, dtype=np.int64))
            if s.size == 0 or s[0] < 0 or s[-1] >= R:
                raise ValueError(f"every subset must hold angle indices in 0 .. {R - 1}")
            out.append(s)
        old = getattr(self, "omega_subsets", None)
        if old is not None and len(old) == len(out) and all(np.array_equal(a, b) for a, b in zip(old, out)):
            return out                       # unchanged (e.g. a second solver on this operator)
        self.release_omega_subsets()
        self.omega_subsets = out
        self._sub_omegas = [clarray.to_device(self.queue, s.astype(np.int32)) for s in out]
        self._sub_radon = self._subset_projectors(out)
        self._sub_prg = cl.Program(self.ctx, SUBSET_KERNELS).build(options=[f"-DSPMM_TY={SPMM_TY}"])
        self._sub_k = {n: cl.Kernel(self._sub_prg, n) for n in ("spmm_pf_forward_sub", "spmm_pf_adjoint_sub",
                                                                "zero_rows")}
        # sizes of the per-subset generation / transposition passes (read back once)
        self._sub_caps = [[None] * len(self.batches) for _ in out]
        for ib, (b, sb) in enumerate(zip(self.batches, self.sparse_batches)):
            if sb is not None and "row_ptr_f" in sb:
                continue
            for m, om in enumerate(self._sub_omegas):
                if sb is None:
                    self._sub_caps[m][ib] = self.pf_gen.count_candidates([b], om)[0]
                else:
                    self._sub_caps[m][ib] = self.pf_gen.count_subset_entries(sb, b["K_batch"], om)
        return out

    def _subset_projectors(self, subsets):
        """The projector of every subset's angles (set_omega_subsets)."""
        R = int(self.N_Omega)
        if self.projector == "fft":           # sharing the 2D grid buffers and FFT plans of self.fradon
            return [self.fradon.subset(s) for s in subsets]
        out = []   # the kernels (tiled or plain, ParallelRadon tiled="auto") are timed for the first subset
        for s in subsets:
            out.append(ParallelRadon(
                self.queue, (self.Nx, self.Ny), self.angles[s], self.My, image_width=self.image_width,
                detector_width=self.My, detector_shift=self.detector_shifts()[s],
                angle_weights=np.pi / R * getattr(self, '_bp_scale', 1.0),
                bins_per_item=3,
                kernel=self.radon_kernel, tiled=out[0].modes if out else "auto"))
        return out

    def detector_shifts(self):
        """The detector shift of every projection angle (N_Omega,): cor_offset minus the per-angle shifts set by
        differentiable.set_proj_parameters (in detector bins; none by default)."""
        shift = getattr(self, "angle_shift", None)
        return np.full(int(self.N_Omega), float(self.cor_offset)) - (0.0 if shift is None else np.asarray(shift))

    def release_omega_subsets(self):
        """Free what set_omega_subsets allocated."""
        for r in getattr(self, "_sub_radon", None) or []:
            if hasattr(r, "release"):
                r.release()
        for a in getattr(self, "_sub_omegas", None) or []:
            a.base_data.release()
        self._sub_radon, self._sub_omegas = [], []
        if hasattr(self, "omega_subsets"):
            del self.omega_subsets

    def _subset(self, subset):
        if getattr(self, "omega_subsets", None) is None:
            raise ValueError("no omega subsets defined: call set_omega_subsets first")
        return int(subset)

    def zero_subset_rows(self, data, subset):
        """data rows of the angles of subset m <- 0."""
        m = self._subset(subset)
        row = int(self.My) * int(self.N_eta * self.N_peaks)
        n = len(self.omega_subsets[m]) * row
        g = (min(n, 1 << 24),)
        self._sub_k["zero_rows"](self.queue, g, None, data.data, self._sub_omegas[m].data, np.uint64(row), np.uint64(n))

    def direct_cl(self, coeffs, data, subset=None):
        """In-place forward operator: data = PF @ Radon(coeffs).

        Parameters
        ----------
        coeffs : clarray, (K, Ny, Nx), C-contiguous float32
        data : clarray, (N_Omega, My, N_seg), C-contiguous float32 — overwritten (with subset=m: only the rows of
            the angles of subset m, see set_omega_subsets; the other rows are left as they are).
        """
        check_device(coeffs, self.coeff_shape, "coeffs")
        check_device(data, self.data_shape, "data")
        if subset is None:
            data.fill(0.0)
        else:
            self.zero_subset_rows(data, subset)
        for ib, b in enumerate(self.batches):
            self._direct_batch(coeffs, b["k_start"], self.K, ib, data, subset)

    def _direct_batch(self, src, k_src, K_src, ib, data, subset=None):
        """Add the forward projection of orientation batch ib to data. The batch's coefficients
        are orientations k_src .. k_src+Kb-1 of src, a (K_src, Ny, Nx) C-order array (the full
        coefficient array, or a batch-sized staging buffer with k_src = 0). subset=m: only the
        rows of the angles of subset m."""
        b = self.batches[ib]
        k0 = b["k_start"]
        Kb = b["K_batch"]
        R = int(self.N_Omega)
        CP = int(self.N_eta * self.N_peaks)
        Kmax = self.K_batch_max
        My = self.My
        if subset is not None:
            m = self._subset(subset)
            Rm = len(self.omega_subsets[m])
            if self.projector == "fft":
                self._sub_radon[m].forward(src, k_src, Kb, self.coeffs_sino_C, Kmax)  # compact (Rm, My, Kmax)
            else:
                self.radon.gather(src, self._img_k, k_src, Kb, Kmax)
                self._sub_radon[m].forward(self._img_k, self.coeffs_sino_C, Kmax)
            sb, compact = self._pf_batch_sub(ib, True, m)
            ls, chunk = self._spmm_setup()
            kc = min(Kb, chunk)
            self._sub_k["spmm_pf_forward_sub"](
                self.queue, (-(-CP // ls) * ls, -(-My // SPMM_TY), Rm), (ls, 1, 1), self.coeffs_sino_C.data,
                sb["row_ptr_f"].data, sb["col_k"].data, sb["val_f"].data, data.data, self._sub_omegas[m].data,
                np.int32(My), np.int32(CP), np.int32(Kmax), np.int32(Kb), np.int32(kc),
                cl.LocalMemory(4 * SPMM_TY * kc), np.int32(compact))
            return

        # 1) Radon transform of this batch -> coeffs_sino_C (R, My, Kmax)
        if self.projector == "fft":
            self.fradon.forward(src, k_src, Kb, self.coeffs_sino_C, Kmax)
        elif self.projector == "native":
            self.radon.gather(src, self._img_k, k_src, Kb, Kmax)
            self.radon.forward(self._img_k, self.coeffs_sino_C, Kmax)
        else:
            self._radon_gratopy_forward(src, k_src, Kb, K_src)

        # 2) PF matrix product, accumulated into data
        if self.pf_mode in ("sparse", "generated"):
            sb = self._pf_batch(ib, forward=True)
            ls, chunk = self._spmm_setup()
            kc = min(Kb, chunk)
            self.k.spmm_pf_forward_c(
                self.queue,
                (-(-CP // ls) * ls, -(-My // SPMM_TY), R),
                (ls, 1, 1),
                self.coeffs_sino_C.data,
                sb["row_ptr_f"].data,
                sb["col_k"].data,
                sb["val_f"].data,
                data.data,
                np.int32(R),
                np.int32(My),
                np.int32(CP),
                np.int32(Kmax),
                np.int32(Kb),
                np.int32(kc),
                cl.LocalMemory(4 * SPMM_TY * kc),
            )
        else:
            self._dense_pf_batch(k0, Kb)
            batched_gemm_clblast(self.queue, self.coeffs_sino_C, self._basis_batch_kmax.reshape((R, Kmax, CP)),
                                 data, R=R, M=My, K=Kmax, N=CP)



    def _radon_gratopy_forward(self, coeffs, k0, Kb, Ktot=None):
        """gratopy forward projection of orientations k0 .. k0+Kb-1 of coeffs, a (Ktot, Ny, Nx)
        C-order array (Ktot: default K), into coeffs_sino_C."""
        Nx, Ny, My, R, Kmax = self.Nx, self.Ny, self.My, self.N_Omega, self.K_batch_max
        self._coeffs_batch_F.fill(0.0)
        self.coeffs_sino_F.fill(0.0)
        total = Nx * Ny * Kb
        self.k.SLICE_COEFFS_K_BATCH_F(
            self.queue, (total,), None,
            coeffs.data, self._coeffs_batch_F.data,
            np.int32(Nx), np.int32(Ny), np.int32(self.K if Ktot is None else Ktot), np.int32(Kb), np.int32(k0),
        )
        gratopy.forwardprojection(self._coeffs_batch_F, self.PS, sino=self.coeffs_sino_F)
        total = R * My * Kmax
        self.k.transpose_d_omega_k_f_to_c(
            self.queue, (total,), None,
            self.coeffs_sino_F.data, self.coeffs_sino_C.data,
            np.int32(My), np.int32(R), np.int32(Kmax), np.int32(total),
        )



    def _radon_gratopy_backward(self, coeffs, k0, Kb, Ktot=None):
        """gratopy backprojection of coeffs_sino_C into orientations k0 .. k0+Kb-1 of coeffs,
        a (Ktot, Ny, Nx) C-order array (Ktot: default K)."""
        Nx, Ny, My, R, Kmax = self.Nx, self.Ny, self.My, self.N_Omega, self.K_batch_max
        self._coeffs_batch_F.fill(0.0)
        self.coeffs_sino_F.fill(0.0)
        total = R * My * Kmax
        self.k.transpose_omega_d_k_c_to_d_omega_k_f(
            self.queue, (total,), None,
            self.coeffs_sino_C.data, self.coeffs_sino_F.data,
            np.int32(R), np.int32(My), np.int32(Kmax), np.int32(total),
        )
        gratopy.backprojection(self.coeffs_sino_F, self.PS, img=self._coeffs_batch_F)
        total = Nx * Ny * Kb
        self.k.scatter_k_lastaxis_f(
            self.queue, (total,), None,
            coeffs.data, self._coeffs_batch_F.data,
            np.int32(Nx), np.int32(Ny), np.int32(self.K if Ktot is None else Ktot), np.int32(k0), np.int32(Kb),
            np.int32(total),
        )



    def adjoint(self, data):
        """
        The adjoint operator, allocating its output.

        data : NumPy array (N_Omega, My, N_seg) (converted to C-contiguous float32 if needed);
            the result is streamed to the host batch by batch, so no coefficient-sized array is
            allocated on the GPU; returns a NumPy array (K, Ny, Nx).
            Or a pyopencl array (N_Omega, My, N_seg), C-contiguous float32; returns a pyopencl array.
        """
        if isinstance(data, clarray.Array):
            coeffs = clarray.empty(self.queue, self.coeff_shape, dtype=np.float32)
            self.adjoint_cl(data, coeffs)
            return coeffs
        from ..optimization.streaming import streamer_for
        d = clarray.to_device(self.queue, as_host(data, self.data_shape, "data"))
        out = np.empty(self.coeff_shape, np.float32)
        st = streamer_for(self)
        st.adjoint_to_host(d, out.ravel())
        d.base_data.release()
        return out



    def adjoint_cl(self, data, coeffs, subset=None):
        """
        In-place OpenCL adjoint operator.

        Parameters
        ----------
        data : clarray
            Shape (N_Omega, My, N_seg), C-contiguous float32 (with subset=m only the rows of the angles of subset m
            are read, see set_omega_subsets)
        coeffs : clarray
            Shape (K, Ny, Nx), C-contiguous float32; overwritten
        """
        check_device(data, self.data_shape, "data")
        check_device(coeffs, self.coeff_shape, "coeffs")

        # every orientation is written by exactly one batch
        for ib, b in enumerate(self.batches):
            self._adjoint_batch(data, ib, coeffs, b["k_start"], self.K, subset)

    def adjoint_batches_cl(self, data, out_batch, update):
        """
        The adjoint, one orientation batch at a time, without a coefficient-sized output.

        For every batch of orientations k0 .. k0+Kb-1, their part of A^T data is written to
        the first Kb * Ny * Nx elements of out_batch (a (Kb, Ny, Nx) C-order block), and then
        update(k0, Kb) is called, e.g. to enqueue a
        kernel that consumes it before the next batch overwrites it.

        Parameters
        ----------
        data : clarray, (N_Omega, My, N_seg), C-order
        out_batch : clarray, float32, at least Nx * Ny * K_batch_max elements
        update : callable (k0, Kb)
        """
        check_device(data, self.data_shape, "data")
        assert out_batch.dtype == np.float32 and out_batch.size >= self.Nx * self.Ny * self.K_batch_max
        for ib, b in enumerate(self.batches):
            self._adjoint_batch(data, ib, out_batch, 0, self.K_batch_max)
            update(b["k_start"], b["K_batch"])

    def adjoint_multi_cl(self, datas, consume, row_masks=(None,), batch_done=None, pixels=None, nrhs=4, rows_per_group=12):
        """Several adjoints in one pass over the orientation batches, sharing each batch's PF matrix.

        For every orientation batch k0 .. k0+Kb-1 the PF matrix is made once (stored, or generated once) and its
        transpose applied to every array in ``datas`` (all angle rows; ``nrhs`` arrays per launch, reading the PF
        entries once for all of them); each product is then back-projected once per entry of ``row_masks`` (None: all
        rows; else an (N_Omega,) bool array of the rows that count) and handed to ``consume(i, s, k0, Kb, block)``:
        data array i, row mask s. ``batch_done(k0, Kb)`` follows every batch.

        pixels None: block = the batch image (Nx*Ny, K_batch_max), pixel-major (block[p, k], pixel p = x + Nx*y,
        columns k < Kb valid). pixels = (npix,) flat pixel indices: only these pixels are back-projected, block =
        (K_batch_max, npix) orientation-major (block[k, s] for pixel pixels[s], rows k < Kb valid), and the angles
        outside a mask are skipped instead of zeroed. Blocks are overwritten by the next batch.

        consume(i, s, ...) receives the values adjoint_cl(datas[i] with the rows outside mask s set to zero) has for
        these orientations (and pixels), bitwise: the PF product of an angle row depends only on that row's data and is
        summed in the same order for any nrhs / rows_per_group, and the other rows reach the back-projection as zeros
        (or are skipped, which adds the same nothing).

        Needs pf_mode "sparse" or "generated", the native projector and the (K, Ny, Nx) coefficient layout.
        """
        if self.pf_mode not in ("sparse", "generated") or self.projector != "native" \
                or getattr(self, "coefficient_layout", "dense") != "dense":
            raise NotImplementedError("adjoint_multi_cl needs pf_mode 'sparse' or 'generated', the native projector and "
                                      "the (K, Ny, Nx) coefficient layout")
        for d in datas:
            check_device(d, self.data_shape, "data")
        R, My, Kmax = int(self.N_Omega), int(self.My), self.K_batch_max
        CP = int(self.N_eta * self.N_peaks)
        alpha = R / np.pi
        q = self.queue
        masks = []
        for m in row_masks:
            if m is None:
                masks.append(None)
                continue
            m = np.asarray(m, dtype=bool).reshape(-1)
            if m.size != R:
                raise ValueError(f"a row mask needs {R} entries (one per rotation angle), not {m.size}")
            masks.append(m)
        nrhs = max(1, min(int(nrhs), 4, len(datas)))
        tym = max(1, int(rows_per_group))
        if getattr(self, "_spmm_multi", None) is None:
            self._spmm_multi = {}
        key = (nrhs, tym)
        if key not in self._spmm_multi:
            src = (Path(__file__).with_name("spmm_multi.cl")).read_text()
            prg = cl.Program(self.ctx, src).build(options=[f"-DNRHS={nrhs}", f"-DTYM={tym}"])
            kern = cl.Kernel(prg, "spmm_pf_adjoint_multi")
            ls = min(512, kern.get_work_group_info(cl.kernel_work_group_info.WORK_GROUP_SIZE, q.device))
            ls = max(32, 1 << (ls.bit_length() - 1))
            jc = max(32, min(CP, (min(44 * 1024, q.device.local_mem_size - 4096) // 4) // (nrhs * tym)))
            self._spmm_multi[key] = (kern, min(ls, 256), jc)
        kern, ls_m, jc_m = self._spmm_multi[key]
        sinos = [self.coeffs_sino_C] + [clarray.empty(q, self.coeffs_sino_C.shape, np.float32) for _ in range(nrhs - 1)]
        yr = None
        if pixels is not None:
            pix = clarray.to_device(q, np.ascontiguousarray(pixels, dtype=np.int32))
            npix = int(pix.size)
            # detector positions the listed pixels can read at each angle (with a margin of 3 bins: a superset of the
            # kernel's taps); the products of the other positions are never read, so they are not computed
            geo = self.radon.geo_gpu.get().reshape(-1, 4).astype(np.float64)
            pxy = np.asarray(pixels, np.int64)
            xs, ys = (pxy % int(self.Nx)).astype(np.float64), (pxy // int(self.Nx)).astype(np.float64)
            t = geo[:, :1] * xs[None] + geo[:, 1:2] * ys[None] + geo[:, 2:3]
            hw = 0.5 * (1.0 + np.maximum(np.abs(geo[:, 0]), np.abs(geo[:, 1])))
            lo = np.floor(t.min(axis=1) - np.maximum(hw, 1.0)) - 3
            hi = np.floor(t.max(axis=1) + np.maximum(hw, 1.0)) + 3
            yr = clarray.to_device(q, np.ascontiguousarray(np.stack([np.clip(lo, 0, My - 1), np.clip(hi, 0, My - 1)], 1).astype(np.int32)))
            rows = [clarray.to_device(q, (np.arange(R) if m is None else np.nonzero(m)[0]).astype(np.int32)) for m in masks]
            n_rows = [R if m is None else int(m.sum()) for m in masks]
            blocks = [[clarray.empty(q, (Kmax * npix,), np.float32) for _ in masks] for _ in range(nrhs)]
        else:
            sino_m = None
            if any(m is not None for m in masks):
                from pyopencl.elementwise import ElementwiseKernel
                if getattr(self, "_k_mask_rows", None) is None:
                    self._k_mask_rows = ElementwiseKernel(self.ctx, "float *out, const float *inp, const char *keep, const long row",
                                                          "out[i] = keep[i / row] ? inp[i] : 0.0f;", "mask_rows")
                sino_m = clarray.empty(q, self.coeffs_sino_C.shape, np.float32)
            masks_d = [None if m is None else clarray.to_device(q, m.astype(np.int8)) for m in masks]
        for ib, b in enumerate(self.batches):
            k0, Kb = b["k_start"], b["K_batch"]
            sb = self._pf_batch(ib, forward=False)          # made once for all the data arrays of this batch
            for g0 in range(0, len(datas), nrhs):
                group = list(range(g0, min(g0 + nrhs, len(datas))))
                ds = [datas[group[min(n, len(group) - 1)]].data for n in range(4)]
                ss = [sinos[min(n, len(group) - 1)].data for n in range(4)]
                if len(group) < nrhs:                       # a short last group: a kernel for its size
                    kk = (len(group), tym)
                    if kk not in self._spmm_multi:
                        src = (Path(__file__).with_name("spmm_multi.cl")).read_text()
                        prg = cl.Program(self.ctx, src).build(options=[f"-DNRHS={len(group)}", f"-DTYM={tym}"])
                        k2 = cl.Kernel(prg, "spmm_pf_adjoint_multi")
                        jc2 = max(32, min(CP, (min(44 * 1024, q.device.local_mem_size - 4096) // 4) // (len(group) * tym)))
                        self._spmm_multi[kk] = (k2, ls_m, jc2)
                    kern_g, ls_g, jc_g = self._spmm_multi[kk]
                else:
                    kern_g, ls_g, jc_g = kern, ls_m, jc_m
                kern_g(q, (-(-Kb // ls_g) * ls_g, -(-My // tym), R), (ls_g, 1, 1), *ds, sb["row_ptr_a"].data,
                       sb["col_j"].data, sb["val_a"].data, *ss, np.int32(R), np.int32(My), np.int32(Kb), np.int32(CP),
                       np.int32(Kmax), np.float32(alpha), np.int32(jc_g), cl.LocalMemory(4 * len(group) * tym * jc_g),
                       (yr if yr is not None else sb["row_ptr_a"]).data, np.int32(yr is not None))
                for n, i in enumerate(group):
                    for s_, m in enumerate(masks):
                        if pixels is not None:
                            self.radon.backward_list(sinos[n], blocks[n][s_], pix, rows[s_], n_rows[s_], Kmax, Kb)
                            consume(i, s_, k0, Kb, blocks[n][s_])
                        else:
                            src_ = sinos[n]
                            if m is not None:
                                self._k_mask_rows(sino_m, sinos[n], masks_d[s_], np.int64(My * Kmax))
                                src_ = sino_m
                            self.radon.backward(src_, self._img_k, Kmax)
                            consume(i, s_, k0, Kb, self._img_k)
            if batch_done is not None:
                batch_done(k0, Kb)
        for a_ in sinos[1:]:
            a_.base_data.release()
        if pixels is not None:
            for row in blocks:
                for a_ in row:
                    a_.base_data.release()
        elif sino_m is not None:
            sino_m.base_data.release()

    def _adjoint_batch(self, data, ib, target, k_target, K_target, subset=None):
        """A^T data for orientation batch ib, written to orientations k_target .. k_target+Kb-1
        of target, a (K_target, Ny, Nx) C-order array. subset=m: A_m^T (the rows of the angles of
        subset m)."""
        b = self.batches[ib]
        k0 = b["k_start"]
        Kb = b["K_batch"]
        Kmax = self.K_batch_max
        R = self.N_Omega
        CP = int(self.N_eta * self.N_peaks)
        My = self.My
        alpha = R / np.pi
        if subset is not None:
            m = self._subset(subset)
            Rm = len(self.omega_subsets[m])
            sb, compact = self._pf_batch_sub(ib, False, m)
            ls, chunk = self._spmm_setup()
            jc = min(CP, chunk)
            self._sub_k["spmm_pf_adjoint_sub"](
                self.queue, (-(-Kb // ls) * ls, -(-My // SPMM_TY), Rm), (ls, 1, 1), data.data, sb["row_ptr_a"].data,
                sb["col_j"].data, sb["val_a"].data, self.coeffs_sino_C.data, self._sub_omegas[m].data, np.int32(My),
                np.int32(Kb), np.int32(CP), np.int32(Kmax), np.float32(alpha), np.int32(jc),
                cl.LocalMemory(4 * SPMM_TY * jc), np.int32(compact))
            if self.projector == "fft":
                self._sub_radon[m].backward(self.coeffs_sino_C, Kmax, target, k_target, Kb)
            else:
                self._sub_radon[m].backward(self.coeffs_sino_C, self._img_k, Kmax)
                self.radon.scatter(self._img_k, target, k_target, Kb, Kmax)
            return

        # 1) PF^T product -> coeffs_sino_C (R, My, Kmax)
        if self.pf_mode in ("sparse", "generated"):
            sb = self._pf_batch(ib, forward=False)
            ls, chunk = self._spmm_setup()
            jc = min(CP, chunk)
            self.k.spmm_pf_adjoint_c(
                self.queue,
                (-(-Kb // ls) * ls, -(-My // SPMM_TY), R),
                (ls, 1, 1),
                data.data,
                sb["row_ptr_a"].data,
                sb["col_j"].data,
                sb["val_a"].data,
                self.coeffs_sino_C.data,
                np.int32(R),
                np.int32(My),
                np.int32(Kb),
                np.int32(CP),
                np.int32(Kmax),
                np.float32(alpha),
                np.int32(jc),
                cl.LocalMemory(4 * SPMM_TY * jc),
            )
        else:
            self._dense_pf_batch(k0, Kb)
            # batched gemm with the PF batch transposed on the fly; overwrites coeffs_sino_C
            batched_gemm_adj_clblast(self.queue, data, self._basis_batch_kmax.reshape((R, Kmax, CP)),
                                     self.coeffs_sino_C, R, My, CP, Kmax, alpha)

        # 2) backprojection into the target
        if self.projector == "fft":
            self.fradon.backward(self.coeffs_sino_C, Kmax, target, k_target, Kb)
        elif self.projector == "native":
            self.radon.backward(self.coeffs_sino_C, self._img_k, Kmax)
            self.radon.scatter(self._img_k, target, k_target, Kb, Kmax)
        else:
            self._radon_gratopy_backward(target, k_target, Kb, K_target)



    def _scale_pf_by_intensity_inplace(self, PF_GPU: clarray.Array, INTENSITY_GPU: clarray.Array) -> None:
        """Element-wise multiply PF_GPU (R, Kb, C, P) by intensity per peak P."""
        R = int(PF_GPU.shape[0])
        Kb = int(PF_GPU.shape[1])
        C = int(PF_GPU.shape[2])
        P = int(PF_GPU.shape[3])

        assert INTENSITY_GPU.dtype == np.float32
        assert int(INTENSITY_GPU.size) == P

        total = R * Kb * C * P
        self.k.SCALE_PF_BY_INTENSITY_INPLACE(
            self.queue,
            (total,),
            None,
            PF_GPU.data,
            INTENSITY_GPU.data,
            np.int32(R),
            np.int32(Kb),
            np.int32(C),
            np.int32(P),
        )





def batched_gemm_clblast(queue, A3, B3, C3, R, M, K, N):
    """Batched GEMM via CLBlast: C += A @ B, per-batch (beta=1 accumulate)."""

    # reshape views (NO COPY)
    A = A3.reshape((R*M, K))
    B = B3.reshape((R*K, N))
    C = C3.reshape((R*M, N))

    # leading dimensions (row-major)
    a_ld = K
    b_ld = N
    c_ld = N

    # strides between batches (in elements)
    a_stride = M * K
    b_stride = K * N
    c_stride = M * N

    gemmStridedBatched(
        queue,
        M, N, K,
        R,              # batch_count
        A, B, C,        # MUST be 2D
        a_ld, b_ld, c_ld,
        a_stride, b_stride, c_stride,
        alpha=1.0,
        beta=1.0,
    )




def batched_gemm_adj_clblast(queue, Y3, B3, X3, R, Mx, Nsub, K, alpha):
    """Batched adjoint GEMM: X = alpha * Y @ B^T, per-batch (beta=0 overwrite).

    B3 is the PF batch as stored, (R, K, Nsub); CLBlast transposes it on the fly.
    """

    # 2D views (NO COPY)
    A = Y3.reshape((R * Mx, Nsub))   # (R*Mx, Nsub)
    B = B3.reshape((R * K, Nsub))    # (R*K, Nsub), used transposed
    C = X3.reshape((R * Mx, K))      # (R*Mx, K)

    # leading dimensions (row-major)
    a_ld = Nsub
    b_ld = Nsub
    c_ld = K

    # batch strides (in elements)
    a_stride = Mx * Nsub
    b_stride = K * Nsub
    c_stride = Mx * K

    gemmStridedBatched(
        queue,
        Mx, K, Nsub,     # m, n, k
        R,               # batch_count
        A, B, C,
        a_ld, b_ld, c_ld,
        a_stride, b_stride, c_stride,
        alpha=alpha,
        beta=0.0,
        a_transp=False,
        b_transp=True,
    )



def gpu_norm(x):
    """Compute L2 norm of a GPU array."""
    return float(clarray.sum(x*x).get() ** 0.5)


def estimate_L_power(
    op,
    niter: int = 20,
    seed: int = 0,
    eps: float = 1e-30,
    verbose: int = 1,
) -> float:
    """Estimate the Lipschitz constant L = ||A^T A|| via power iteration."""
    if niter < 1:
        raise ValueError("niter must be >= 1")

    q = op.queue
    rng = np.random.default_rng(seed)

    dense = getattr(op, "coefficient_layout", "dense") == "dense"
    # x in domain, (K, Ny, Nx) (or the operator's coefficient shape)
    x = clarray.empty(q, (op.K, op.Ny, op.Nx) if dense else op.coeff_shape, np.float32)
    # y in range, C
    Ax = clarray.empty(q, (op.N_Omega, op.My, op.N_seg), np.float32, order="C")
    # z = A^*Ax in domain
    z = clarray.empty(q, x.shape, np.float32)

    # init x random (drawn as (Nx, Ny, K) and stored with the pixel fastest, as before the
    # coefficients became (K, Ny, Nx) C-order: the same start, the same estimate)
    if dense:
        x_host = np.ascontiguousarray(rng.standard_normal((op.Nx, op.Ny, op.K)).astype(np.float32).transpose(2, 1, 0))
    else:
        x_host = rng.standard_normal(op.coeff_shape).astype(np.float32)
    assert x.data is not None
    cl.enqueue_copy(q, x.data, x_host)
    q.finish()

    # normalize x
    xnorm = float(np.sqrt(clarray.vdot(x, x).get()) + eps)
    x *= np.float32(1.0 / xnorm)
    q.finish()

    L_est: float = 0.0
    for it in range(niter):
        # Ax = A x
        op.direct_cl(x, Ax)
        # z = A^* Ax
        op.adjoint_cl(Ax, z)
        q.finish()

        num = float(clarray.vdot(x, z).get())
        den = float(clarray.vdot(x, x).get()) + eps
        L_est = num / den

        znorm = float(np.sqrt(clarray.vdot(z, z).get()) + eps)
        z *= np.float32(1.0 / znorm)  # in place: no third coefficient-sized array
        x, z = z, x
        q.finish()

        if verbose:
            print(f"[power {it+1:02d}] L_est={L_est:.6e}  ||z||={znorm:.6e}")

    # ---------- GPU cleanup ----------
    if x.base_data is not None:
        x.base_data.release()
    if Ax.base_data is not None:
        Ax.base_data.release()
    if z.base_data is not None:
        z.base_data.release()

    del x, Ax, z, x_host
    gc.collect()
    q.finish()
    # --------------------------------

    return float(L_est)
