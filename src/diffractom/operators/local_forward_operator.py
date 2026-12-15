"""
Single-phase texture-tomography operator with a local basis: orientation k has coefficients only where a
LocalSupport allows it (e.g. near the voxels where point-by-point indexing found it), instead of an image on the
whole grid.

The coefficients are a flat float32 vector of rectangular patches (local_support.build_patches): the operator
projects every patch onto a strip of the detector a few bins wider than the patch, and applies the PF matrix
only where strips are. Memory for the coefficients and the projection work scale with the patches' area, the PF
products with the strips' width, instead of K x Ny x Nx and K x My. The data, the PF matrix (stored or
generated, sparse) and the geometry are those of SinglePhaseForwardOperator, which this class extends.

Same operator as SinglePhaseForwardOperator applied to coefficients that are zero outside the support (native
projector): with one patch per orientation (split_patches=False) the results agree bitwise; with several
patches per orientation (the default when an orientation's voxels are scattered) to float rounding.

Measured (A40, 2026-10-22, commit ade510a; synthetic Voronoi grains of mean diameter d voxels, 4 orientations per
grain within 1 deg, each allowed in its grain grown by 2 voxels; N x N grid, 360 omega, 360 eta, 14 rings, sigma
0.4 deg; FISTA-Huber seconds per iteration, local / global with the same orientations):
    N 200, d 10, K  2036: 0.048 / 0.172      coefficients 1 MB / 0.3 GB
    N 200, d  5, K  8148: 0.090 / 0.645                   2 MB / 1.2 GB
    N 400, d 20, K  2036: 0.094 / 0.622                   4 MB / 1.2 GB
    N 400, d 10, K  8148: 0.227 / 2.24                    5 MB / 4.9 GB
    N 400, d  5, K 32596: 0.69  / 8.86 (streamed)         8 MB / 19 GB
    N 600, d 10, K 18336: 0.79  / 6.19 (streamed)        12 MB / 25 GB
    N 600, d  5, K 73340: 2.75  / - (105 GB per array)   19 MB
The Z-order numbering and larger batches since (1b1fc8a) cut the passes over the data array at large K: V100,
N 400, d 5: 0.94 -> 0.31 s. Simulated Al 10 deg (99 x 99, K 3025 -> 2347 used, 3.8 % of the coefficients):
forward + adjoint 30 ms vs 132 ms (V100).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pyopencl as cl
import pyopencl.array as clarray

from ..utils.arrays import as_host, check_device
from ..utils.orientations import OrientationSet
from ..utils.support import fov_support_mask
from ._cfg import cfg_overrides, merge_cfg, resolve_cfg, with_material_wavelength
from .local_support import LocalSupport, build_patches
from .pf_generate import CAND_BYTES, NNZ_BYTES
from .single_phase_forward_operator import SinglePhaseForwardOperator

TY = 8          # detector lines per tile of the PF products (local_kernels.cl)
LS_PF = 256     # work-group size of the forward PF product (a work-item per segment)
COOP_MAX_PATCHES = None   # "auto": the cooperative adjoint for tiles of at most this many patches (None: always).
                          # With its data staged in local memory it wins at every batch size (slice 36 Oligoclase, chunked /
                          # coop at 12/32/60/116 patches: L40S 16.8/3.2, 9.1/2.1, 5.2/1.95, 3.2/2.0 s; V100 46/8.1, 25/5.4,
                          # 14/4.8, 8.3/4.8 s); unstaged it lost on the A40 from 32 patches on (the old limit 16)
LS_PA = 256     # work-group size of the adjoint PF product (a work-item per patch; V100: 8.8 ms vs 20.5 with 64)
LS_RADON = 32   # strip projection: work-items per angle (bins of one patch)
RADON_AB = 4    # strip projection: angles per work-group, in parallel
LS_BACK = 64    # pixels per work-group of the backprojection


def _morton(y, x):
    """Z-order (Morton) code of non-negative integer coordinates below 2^16."""
    def spread(v):
        v = np.asarray(v, dtype=np.uint64) & np.uint64(0xFFFF)
        v = (v | (v << np.uint64(8))) & np.uint64(0x00FF00FF)
        v = (v | (v << np.uint64(4))) & np.uint64(0x0F0F0F0F)
        v = (v | (v << np.uint64(2))) & np.uint64(0x33333333)
        v = (v | (v << np.uint64(1))) & np.uint64(0x55555555)
        return v
    return (spread(y) << np.uint64(1)) | spread(x)


def _grid_arrays(grid):
    """(K, 3, 3) rotation matrices and (K,) kernel widths of the grid's active leaves, in the operator's order."""
    return grid.matrices, grid.sigmas


def spatial_moments(k, iy, ix, v, K):
    """Per orientation (grid order, K of them) the mean (col, row) and the covariance (col-col, col-row, row-row) of its
    voxels, weighted by v (default 1): positions for the ``window_parallax`` option, e.g. from a fit's coefficients
    (``to_coo``). Orientations without weight get the image origin and no spread."""
    k = np.asarray(k, np.int64); x = np.asarray(ix, np.float64); y = np.asarray(iy, np.float64)
    w = np.ones(len(k)) if v is None else np.clip(np.asarray(v, np.float64), 0, None)
    W = np.bincount(k, w, minlength=K); Wn = np.maximum(W, 1e-300)
    mx, my = np.bincount(k, w * x, minlength=K) / Wn, np.bincount(k, w * y, minlength=K) / Wn
    dx, dy = x - mx[k], y - my[k]
    cov = np.stack([np.bincount(k, w * dx * dx, minlength=K), np.bincount(k, w * dx * dy, minlength=K),
                    np.bincount(k, w * dy * dy, minlength=K)], 1) / Wn[:, None]
    pos = np.stack([mx, my], 1)
    pos[W <= 0] = 0.0; cov[W <= 0] = 0.0
    return pos, cov


def local_layout(support, spatial_order=True, split_patches=True, merge_gap=2, min_box_fill=0.5):
    """The local operator's coefficient layout of a support, on the CPU: (orientation_index, patches), where
    orientation_index maps operator orientations to grid orientations and patches (build_patches) gives n_coef and
    pair_index (in the order of the support's pairs). LocalSinglePhaseForwardOperator uses it; diffractom.memory uses
    it to count the coefficients of a local basis without building the operator."""
    used = support.orientations_used()
    k_used = np.searchsorted(used, support.k)
    if spatial_order:
        # orientations numbered along a Z-order curve through their voxels' centroids: an orientation batch then
        # covers one part of the slice, and its PF products touch only the detector lines that part projects to
        cnt = np.bincount(k_used, minlength=len(used))
        cy = np.bincount(k_used, weights=support.iy, minlength=len(used)) / cnt
        cx = np.bincount(k_used, weights=support.ix, minlength=len(used)) / cnt
        order = np.argsort(_morton(cy.astype(np.int64), cx.astype(np.int64)), kind="stable")
    else:
        order = np.arange(len(used))
    rank = np.empty(len(used), dtype=np.int64)
    rank[order] = np.arange(len(used))
    k_int = rank[k_used]
    perm = np.lexsort((support.ix, support.iy, k_int))      # pairs sorted by operator orientation
    P = build_patches(k_int[perm], support.iy[perm], support.ix[perm], len(used), split=split_patches,
                      merge_gap=merge_gap, min_box_fill=min_box_fill)
    pair_index = np.empty_like(P["pair_index"])
    pair_index[perm] = P["pair_index"]                     # in the order of support's pairs
    P["pair_index"] = pair_index
    return used[order], P


_LOCAL_KERNELS = {}   # (context, build options) -> program and kernels, shared by the local operators of a process


class LocalSinglePhaseForwardOperator(SinglePhaseForwardOperator):
    """
    data = PF @ Radon(coeffs) with a local basis.

    Coefficients: a flat float32 vector of length n_coef (coeff_shape = (n_coef,)); to_dense / from_dense convert
    from and to (K, Ny, Nx) arrays in the grid's orientation order, to_coo gives (k, iy, ix, value) per allowed pair.
    NumPy and pyopencl arrays as with SinglePhaseForwardOperator (NumPy coefficients are uploaded whole: they are
    small). FISTA (LeastSquares, Huber) runs on it with the element-wise proxes (no TV, no streaming, no fused update: the
    four coefficient-sized arrays are small); the support constraint is part of the operator.

    Parameters besides those of SinglePhaseForwardOperator:

    support : LocalSupport for the grid's K orientations on the (Ny, Nx) grid. Restricted to the field of view
        unless restrict_to_fov=False. Orientations without any voxel are left out of the PF matrix.
    split_patches, merge_gap, min_box_fill : how the pairs are grouped into patches (build_patches): an
        orientation whose voxels fill less than min_box_fill of their bounding box is split into clusters
        (voxels within merge_gap of each other stay together). split_patches=False: one box per orientation.
    spatial_order : number the orientations internally along a Z-order curve through their voxels (default), so
        that an orientation batch covers one part of the slice: its PF products then read and write only the
        detector lines of that part instead of the whole data array. False: the grid's order. (Internal: the
        coefficients and to_dense / to_coo use the grid's order either way.)
    pf_chunk : segments per chunk of the PF products in local memory (default: as many as 32 KB hold for TY lines).

    Omega subsets (set_omega_subsets; direct_cl / adjoint_cl with subset=m) as SinglePhaseForwardOperator's: the strip
    kernels take the subset's angle list, so a subset costs its share of the angles; the subset rows and subset
    adjoints equal those of the full operator bitwise. SPDHG runs on it (all arrays on the GPU).

    Only the native projector (radon_kernel "trapezoid" or "hat"), the sparse PF modes ("auto", "sparse",
    "generated"; auto never switches to the dense path or to spots here) and, opt-in, pf_mode "spots" are supported.
    With "spots" (SinglePhaseForwardOperator's spot lists; window_parallax and PF gradients too) the batch's strips
    are summed per orientation into a transposed sinogram for the spot forward product and the spot adjoint writes
    into the strips directly; the batches are then limited by the strips and that sinogram (max_gb), not by PF memory.
    """

    # the local kernels project the patches themselves (only the radon geometry is used): no timing of radon modes
    _RADON_TILED = False

    coefficient_layout = "local"

    def __init__(self, cfg, material, grid, max_gb=None, support: LocalSupport = None, verbose=False, split_patches=True,
                 merge_gap=2, min_box_fill=0.5, restrict_to_fov=True, spatial_order=True, pf_chunk=None, **kwargs):
        t0 = time.perf_counter()
        if support is None:
            raise TypeError("LocalSinglePhaseForwardOperator needs support (a LocalSupport)")
        projector = kwargs.pop("projector", "native")
        if projector not in ("native", "auto"):
            raise ValueError("LocalSinglePhaseForwardOperator has its own projector (the native discretisation); "
                             f"projector={projector!r} is not supported")
        if kwargs.get("pf_mode", "auto") == "dense":
            raise ValueError("LocalSinglePhaseForwardOperator needs a sparse PF mode ('auto', 'sparse', 'generated') "
                             "or 'spots'")
        self._spots_requested = kwargs.get("pf_mode", "auto") == "spots"
        kwargs.setdefault("sparse_max_fill", 1.0)            # never the dense path
        kwargs.setdefault("sparse_max_fill_partial", 1.0)
        scan = resolve_cfg(with_material_wavelength(merge_cfg(cfg, cfg_overrides(kwargs), type(self).__name__), material),
                           warn=False)
        Nx, Ny, My = scan.Nx, scan.Ny, scan.My

        mats, sigmas = _grid_arrays(grid)
        if not isinstance(support, LocalSupport):
            raise TypeError("support must be a LocalSupport")
        if support.K != len(mats) or (support.Ny, support.Nx) != (Ny, Nx):
            raise ValueError(f"support is for K = {support.K} on {support.Ny} x {support.Nx}; the grid has "
                             f"{len(mats)} orientations, the geometry {Ny} x {Nx} voxels")
        if restrict_to_fov:
            fov = fov_support_mask(Nx, Ny, My, angles=scan.angles, image_width=scan.image_width, detector_width=My,
                                   detector_shift=scan.cor_offset)
            support = support.restrict(fov)
        if support.n_pairs == 0:
            raise ValueError("the support is empty (inside the field of view)")
        self.support = support
        self.K_basis = len(mats)
        self.orientation_index, P = local_layout(support, spatial_order=spatial_order, split_patches=split_patches,
                                                 merge_gap=merge_gap, min_box_fill=min_box_fill)
        self._patches = P
        self.n_coef = self._patches["n_coef"]
        self.n_patches = len(self._patches["pk"])
        self._pf_chunk = pf_chunk
        t_patch = time.perf_counter() - t0

        inner = OrientationSet(mats[self.orientation_index], sigmas[self.orientation_index])
        if kwargs.get("window_parallax") is not None:            # positions in grid order -> operator order
            wp = dict(kwargs["window_parallax"])
            if wp.get("positions") is None:                      # default: the support's centroid and spread
                wp["positions"], wp["covariances"] = spatial_moments(support.k, support.iy, support.ix, None, self.K_basis)
            pos = np.asarray(wp["positions"], np.float64).reshape(self.K_basis, 2)[self.orientation_index]
            cov = None if wp.get("covariances") is None else np.asarray(wp["covariances"], np.float64).reshape(self.K_basis, 3)[self.orientation_index]
            kwargs["window_parallax"] = {**wp, "positions": pos, "covariances": cov}
        super().__init__(cfg, material, inner, max_gb, verbose=verbose, projector="native", **kwargs)
        if self.pf_mode == "dense":
            self.free_memory()
            raise ValueError("LocalSinglePhaseForwardOperator: the PF matrix could not be set up sparse "
                             "(16-bit index range or widths of 20 degrees and more)")
        self._setup_local()
        if verbose:
            P = self._patches
            print(f"Local basis: {support.n_pairs} pairs ({100 * support.fill:.2f} % of K x Ny x Nx), "
                  f"{len(self.orientation_index)} of {self.K_basis} orientations, {self.n_patches} patches, "
                  f"{self.n_coef} coefficients ({100 * self.n_coef / (self.K_basis * Nx * Ny):.2f} %), "
                  f"strips {self._strip_bins / (self.N_Omega * self.My * len(self.orientation_index)) * 100:.1f} % "
                  f"of the sinograms; patches {t_patch:.1f} s, set up {time.perf_counter() - t0:.1f} s")

    # ------------------------------------------------------------------ base-class hooks

    _has_batch_image_buffers = False   # no image or sinogram batch buffers: their 2^31 check does not apply


    def allocate_coefficient_buffer(self, dense=True):
        """No image or sinogram batch buffers (the strips are allocated in _setup_local); the dense PF batch only
        while the sparse matrix is built from it."""
        self.coeffs_sino_C = None
        self._img_k = None
        self._basis_batch_kmax = None
        if dense:
            self._basis_batch_kmax = clarray.empty(self.queue, (self.N_Omega, self.K_batch_max, self.N_eta,
                                                                self.N_peaks), np.float32)

    def default_sparse_budget_gb(self):
        """As SinglePhaseForwardOperator's, with the solver's coefficient arrays (4, unfused FISTA) of n_coef."""
        coeff_bytes = 4 * self.n_coef
        data_bytes = 4 * self.N_Omega * self.My * self.N_seg
        from ..utils.device_memory import free_device_bytes
        available = self.queue.device.global_mem_size
        free_now = free_device_bytes(self.queue.device)
        if free_now is not None:
            available = min(available, free_now)
        strips = 4 * self.N_Omega * 64 * self.K_batch_max          # a guess (the strips are not known yet)
        free = available - 4 * coeff_bytes - 2 * data_bytes - strips - 1024**3
        from .single_phase.pf_matrix import budget_info
        self._pf_budget_info = budget_info(free_now, available)
        return 0.5 * max(free, 0) / 1024**3

    def resolved(self):
        """SinglePhaseForwardOperator.resolved(), with the adjoint PF kernel and the chunks of the PF products."""
        from ..utils.provenance import entry
        out = super().resolved()
        replay = out.pop("replay")
        out["pf_adjoint_kernel"] = entry(
            self._pfa_mode, "coop" if self._pfa_coop else "chunked",
            "the environment variable DIFFRACTOM_PF_ADJOINT (default auto: the cooperative kernel); the kernels add in "
            "different orders (~3e-7 relative)", True)
        out["pf_chunk"] = entry(
            self._pf_chunk, {"forward": self._jc, "adjoint": self._jc_coop if self._pfa_coop else self._jc},
            f"segments staged in local memory per chunk ({self.queue.device.local_mem_size // 1024} KB on this "
            "device) when pf_chunk is None; staging only, the sums run in the same order", False)
        out["replay"] = replay
        return out

    def sparse_batch_size(self, fill):
        """Orientations per batch: as many as max_gb holds of the strips (estimated at 64 bins per angle) and the
        generator's scratch at this fill, at most sparse_batch_max and what the forward PF product's table holds in
        local memory (TY x batch floats); no image buffers (unlike SinglePhaseForwardOperator) and no minimum
        number of batches (nothing is streamed). Fewer batches = fewer passes over the data array."""
        R, CP = self.N_Omega, self.N_seg
        if getattr(self, "_spots_requested", False):
            # pf_mode "spots": per orientation its strips (at most ~My bins per angle for one patch; a bound) and its
            # rows of the transposed sinogram of the forward product (My lines, padded); the spot lists are small
            My = int(self.My)
            bytes_per_k = 4 * R * (2 * My + 64)
            kb = int(self.pf_batch_max_gb * 1024**3 // bytes_per_k)
            limit = min(self.sparse_batch_max, (2**31 - 1) // (R * (My + 64)))
            return max(1, min(kb, limit, self.K))
        nnz_per_k = 1.1 * fill * R * CP
        bytes_per_k = 4 * R * 64 + 8 * R + (CAND_BYTES + NNZ_BYTES) * nnz_per_k
        kb = int(self.pf_batch_max_gb * 1024**3 // bytes_per_k)
        local_max = (self.queue.device.local_mem_size - 1024) // (4 * TY)
        limit = min(self.sparse_batch_max, local_max, (2**31 - 1) // max(R * self.My, int(nnz_per_k) + 1, R))
        return max(1, min(kb, limit, self.K))

    def adjoint_batches_cl(self, *args, **kwargs):
        raise NotImplementedError("the local-basis operator has no batched adjoint (no fused FISTA update)")

    @property
    def coeff_shape(self):
        """(n_coef,): the flat vector of the patches' coefficients."""
        return (self.n_coef,)

    # ------------------------------------------------------------------ set-up

    def _setup_local(self):
        q = self.queue
        P = self._patches
        R, My = int(self.N_Omega), int(self.My)
        geo = self.radon.geo_gpu.get().astype(np.float64)
        X, Y, T0 = geo[:, 0], geo[:, 1], geo[:, 2]
        trap = self.radon.kernel == "trapezoid"
        hw = 0.5 * (1.0 + np.maximum(np.abs(X), np.abs(Y))) if trap else np.zeros(R)
        ntap = int(self.radon.n_taps)
        n_tiles = -(-My // TY)
        self._n_tiles = n_tiles

        options = [f"-DNB={self.radon.bins_per_item}", f"-DTY={TY}"]
        if trap:
            options += ["-DTRAPEZOID", f"-DNTAP={ntap}"]
        key = (self.ctx.int_ptr, tuple(options))
        if key not in _LOCAL_KERNELS:        # one build per context and options and process (arguments are set at every call)
            src = Path(__file__).with_name("local_kernels.cl").read_text()
            prg = cl.Program(self.ctx, src).build(options=options)
            _LOCAL_KERNELS[key] = (prg, prg.local_radon_forward, prg.local_radon_backward, prg.local_pf_forward, prg.local_pf_adjoint,
                                   prg.local_pf_adjoint_coop, prg.local_pf_forward_cells, prg.local_pf_adjoint_cells)
        (self._lprg, self._k_rf, self._k_rb, self._k_pff, self._k_pfa, self._k_pfa_coop, self._k_pff_cells,
         self._k_pfa_cells) = _LOCAL_KERNELS[key]
        import os as _os
        # adjoint PF kernel: "auto" (cooperative where a tile has few patches, i.e. small orientation batches), "coop",
        # "chunked" (the earlier kernel: a work-item per patch)
        self._pfa_mode = _os.environ.get("DIFFRACTOM_PF_ADJOINT", "auto")
        self._pfa_coop = self._pfa_mode != "chunked"
        CP = int(self.N_seg)
        spots = self.pf_mode == "spots"
        if not spots and 4 * TY * self.K_batch_max > self.queue.device.local_mem_size - 1024:
            raise ValueError(f"orientation batches of {self.K_batch_max} need {4 * TY * self.K_batch_max} bytes of local "
                             f"memory (the device has {self.queue.device.local_mem_size}); lower sparse_batch_max")
        if self._pf_chunk is None:
            budget = min(32 * 1024, self.queue.device.local_mem_size - 2048)
            self._jc = int(min(CP, max(32, budget // (4 * TY))))
        else:
            self._jc = int(min(CP, self._pf_chunk))
        # the cooperative adjoint: its reduction buffer (LS_PA x TY floats) beside the staged data lines
        self._jc_coop = int(min(CP, max(32, (min(32 * 1024, self.queue.device.local_mem_size - 2048) - 4 * TY * LS_PA) // (4 * TY)))
                            if self._pf_chunk is None else min(CP, self._pf_chunk))

        bounds = np.searchsorted(P["pk"], [b["k_start"] for b in self.batches] + [self.K])
        self.local_batches = []
        max_strip = 0
        strip_bins = 0
        for ib, b in enumerate(self.batches):
            p0, p1 = int(bounds[ib]), int(bounds[ib + 1])
            if p1 == p0:
                self.local_batches.append(None)
                continue
            y0, x0, h, w = (P[n][p0:p1] for n in ("y0", "x0", "h", "w"))
            nb = p1 - p0
            # detector coordinate of the box corners at every angle
            ta, tb = np.outer(x0, X), np.outer(x0 + w - 1, X)
            ua, ub = np.outer(y0, Y), np.outer(y0 + h - 1, Y)
            tmin = np.minimum(ta, tb) + np.minimum(ua, ub) + T0
            tmax = np.maximum(ta, tb) + np.maximum(ua, ub) + T0
            if trap:
                off = np.floor(tmin - hw) - 1
                last = np.floor(tmax + hw) + ntap + 1
                lo, hi = np.floor(tmin - hw), np.floor(tmax + hw) + 1      # lines that can be non-zero (+ margin)
            else:
                off = np.floor(tmin) - 1
                last = np.floor(tmax) + 3
                lo, hi = np.floor(tmin) - 1, np.floor(tmax) + 2
            Wp = (last - off + 1).max(axis=1).astype(np.int64)
            soff = np.r_[0, np.cumsum(R * Wp)[:-1]].astype(np.int64)
            n_strip = int(R * Wp.sum())
            if n_strip >= 2**31:
                raise ValueError("too many strip bins in one batch for 32-bit indices; lower max_gb")
            strip_bins += int(Wp.sum()) * R
            # tiles of TY lines that every (patch, angle) reaches, in the order (angle, tile, patch)
            valid = (hi >= 0) & (lo <= My - 1)
            t_lo = (np.clip(lo, 0, My - 1) // TY).astype(np.int64)
            t_hi = (np.clip(hi, 0, My - 1) // TY).astype(np.int64)
            cnt = np.where(valid, t_hi - t_lo + 1, 0).ravel()
            n_ent = int(cnt.sum())
            first = np.r_[0, np.cumsum(cnt)[:-1]]
            pid = np.repeat(np.repeat(np.arange(nb), R), cnt)
            aid = np.repeat(np.tile(np.arange(R), nb), cnt)
            tid = np.repeat(t_lo.ravel(), cnt) + (np.arange(n_ent) - np.repeat(first, cnt))
            key = aid * n_tiles + tid
            order = np.argsort(key, kind="stable")                         # patches stay ascending per tile
            tile_patch = pid[order].astype(np.int32)
            tile_ptr = np.r_[0, np.cumsum(np.bincount(key, minlength=R * n_tiles))].astype(np.int32)
            # backprojection work-groups: (patch, first pixel)
            nblk = -(-(h * w) // LS_BACK)
            blk = np.stack([np.repeat(np.arange(nb), nblk),
                            np.concatenate([np.arange(n) * LS_BACK for n in nblk])], axis=1).astype(np.int32)
            box = np.stack([y0, x0, h, w], axis=1).astype(np.int32)
            dev = lambda a: clarray.to_device(q, np.ascontiguousarray(a))
            # pf_mode "spots": the batch's patches of each orientation (patches are sorted by orientation)
            kptr = np.searchsorted(P["pk"][p0:p1] - b["k_start"], np.arange(b["K_batch"] + 1)).astype(np.int32)
            self.local_batches.append(dict(kptr=dev(kptr) if spots else None,
                n=nb, n_strip=n_strip, box=dev(box), coff=dev(P["coff"][p0:p1].astype(np.int64)),
                W=dev(Wp.astype(np.int32)), soff=dev(soff.astype(np.int32)), off=dev(off.astype(np.int32)),
                pk=dev((P["pk"][p0:p1] - b["k_start"]).astype(np.int32)), tile_ptr=dev(tile_ptr),
                max_tile=int(np.diff(tile_ptr).max()) if len(tile_ptr) > 1 else 0,
                tile_patch=dev(tile_patch if n_ent else np.zeros(1, np.int32)), blk=dev(blk), n_blk=len(blk)))
            max_strip = max(max_strip, n_strip)
        self._strip_bins = strip_bins
        self._strips = clarray.empty(q, (max(max_strip, 1),), np.float32)
        self._mask = clarray.to_device(q, P["mask"])
        self._alpha = np.float32(R / np.pi)       # as SinglePhaseForwardOperator._adjoint_batch
        self._all_omegas = clarray.to_device(q, np.arange(R, dtype=np.int32))   # the angle list of the full operator
        if spots:
            sp = self.pf_spots
            if not (sp.t_ok and sp.edge and sp.fwd_variant in ("vt", "vt2") and sp.adj_variant == "g"):
                raise NotImplementedError("pf_mode='spots' with the local basis needs the transposed spot kernels "
                                          "('vt' / 'vt2' forward, 'g' adjoint), which this device cannot run")
            self._k_scatter = sp.k_scatter

    # ------------------------------------------------------------------ kernels

    def _angles(self, subset):
        """(angle list on the GPU, number of angles) of the full operator (subset None) or of subset m."""
        if subset is None:
            return self._all_omegas, int(self.N_Omega)
        m = self._subset(subset)
        return self._sub_omegas[m], len(self.omega_subsets[m])

    def _radon_forward(self, coeffs, lb, subset=None):
        R = int(self.N_Omega)
        om, Rs = self._angles(subset)
        nab = -(-Rs // RADON_AB)
        self._k_rf(self.queue, (LS_RADON, RADON_AB * lb["n"] * nab), (LS_RADON, RADON_AB), coeffs.data,
                   self._mask.data, self._strips.data, lb["box"].data, lb["coff"].data, lb["W"].data,
                   lb["soff"].data, lb["off"].data, self.radon.geo_gpu.data, np.int32(R), self.radon.scale,
                   om.data, np.int32(Rs))

    def _radon_backward(self, coeffs, lb, subset=None):
        om, Rs = self._angles(subset)
        self._k_rb(self.queue, (lb["n_blk"] * LS_BACK,), (LS_BACK,), self._strips.data, coeffs.data,
                   self._mask.data, lb["blk"].data, lb["box"].data, lb["coff"].data, lb["W"].data,
                   lb["soff"].data, lb["off"].data, self.radon.geo_gpu.data, np.int32(self.N_Omega),
                   np.int32(self.My), om.data, np.int32(Rs))

    def _pf_args(self, lb):
        return (lb["tile_ptr"].data, lb["tile_patch"].data, lb["pk"].data, lb["W"].data, lb["soff"].data,
                lb["off"].data)

    def _pf_forward(self, lb, sb, Kb, data, subset=None, compact=0):
        R = int(self.N_Omega)
        om, Rs = self._angles(subset)
        self._k_pff(self.queue, (LS_PF * Rs * self._n_tiles,), (LS_PF,), self._strips.data, *self._pf_args(lb),
                    sb["row_ptr_f"].data, sb["col_k"].data, sb["val_f"].data, data.data, np.int32(R),
                    np.int32(self.My), np.int32(self.N_seg), np.int32(Kb), np.int32(self._n_tiles),
                    cl.LocalMemory(4 * TY * Kb), om.data, np.int32(compact), np.int32(int(data.shape[0]) < R))

    def _pf_adjoint(self, lb, sb, Kb, data, subset=None, compact=0):
        R = int(self.N_Omega)
        om, Rs = self._angles(subset)
        if self._pfa_coop and (self._pfa_mode == "coop" or COOP_MAX_PATCHES is None
                                or lb["max_tile"] <= COOP_MAX_PATCHES):
            self._k_pfa_coop(self.queue, (LS_PA * Rs * self._n_tiles,), (LS_PA,), data.data, *self._pf_args(lb),
                             sb["row_ptr_a"].data, sb["col_j"].data, sb["val_a"].data, self._strips.data, np.int32(R),
                             np.int32(self.My), np.int32(self.N_seg), np.int32(Kb), np.int32(self._n_tiles), self._alpha,
                             cl.LocalMemory(4 * TY * LS_PA), om.data, np.int32(compact), np.int32(int(data.shape[0]) < R),
                             np.int32(self._jc_coop), cl.LocalMemory(4 * TY * self._jc_coop))
            return
        self._k_pfa(self.queue, (LS_PA * Rs * self._n_tiles,), (LS_PA,), data.data, *self._pf_args(lb),
                    sb["row_ptr_a"].data, sb["col_j"].data, sb["val_a"].data, self._strips.data, np.int32(R),
                    np.int32(self.My), np.int32(self.N_seg), np.int32(Kb), np.int32(self._n_tiles), np.int32(self._jc),
                    self._alpha, cl.LocalMemory(4 * TY * self._jc), om.data, np.int32(compact), np.int32(int(data.shape[0]) < R))

    def _spots_rows(self, subset):
        """(omegas, n_rows) for SpotPF's products: (None, None) for the full operator."""
        if subset is None:
            return None, None
        m = self._subset(subset)
        return self._sub_omegas[m], len(self.omega_subsets[m])

    def _spots_forward(self, ib, lb, data, subset):
        """data += PF(ib) S(strips): S sums the batch's strips per orientation into the transposed sinogram."""
        sp = self.pf_spots
        om, Rs = self._spots_rows(subset)
        Kb, R, My, MyP = int(self.batches[ib]["K_batch"]), int(self.N_Omega), int(self.My), int(sp.MyP)
        omd = self._all_omegas if om is None else om

        def fill(sT, rs0, nrows):
            self._k_scatter(self.queue, (-(-MyP // 64) * 64, Kb, nrows), (64, 1, 1), self._strips.data, sT.data,
                            lb["kptr"].data, lb["W"].data, lb["soff"].data, lb["off"].data, omd.data,
                            np.int32(om is not None), np.int32(rs0), np.int32(R), np.int32(My), np.int32(MyP),
                            np.int32(Kb))
        sp.forward(ib, None, Kb, data, omegas=om, n_rows=Rs, fill=fill)

    def _spots_adjoint(self, ib, lb, data, subset):
        """strips = S^T PF(ib)^T data (S^T: each strip gets its orientation's lines)."""
        om, Rs = self._spots_rows(subset)
        self.pf_spots.adjoint(ib, data, self._strips, 0, self._alpha, omegas=om, n_rows=Rs,
                              local=(lb["kptr"].data, lb["W"].data, lb["soff"].data, lb["off"].data,
                                     np.int32(self.N_Omega)))

    def _pf_batch_for(self, ib, forward, subset, full=True):
        """(CSR, compact) of batch ib for the full operator or subset m (full=False: a pruned matrix as stored)."""
        if subset is None:
            return self._pf_batch(ib, forward=forward, full=full), 0
        return self._pf_batch_sub(ib, forward, self._subset(subset), full=full)

    def _subset_projectors(self, subsets):
        """No projectors per subset: the strip kernels take the subset's angle list."""
        return []

    # ------------------------------------------------------------------ operator

    def direct_cl(self, coeffs, data, subset=None, accumulate=False):
        """data = PF @ Radon(coeffs) in place. coeffs: (n_coef,) float32; data: (N_Omega, My, N_eta, N_rings), overwritten
        (with subset=m only the rows of the angles of subset m, see set_omega_subsets; the other rows are left as
        they are; or a compact array of those rows, subset_data_shape(m))."""
        check_device(coeffs, self.coeff_shape, "coeffs")
        data, _ = self._subset_data(data, subset)
        if accumulate:                                  # add to data (a sum of operators without a scratch array)
            pass
        elif subset is None:
            data.fill(0.0)
        else:
            self.zero_subset_rows(data, subset)
        for ib, lb in enumerate(self.local_batches):
            if lb is None:
                continue
            self._radon_forward(coeffs, lb, subset)
            if self.pf_mode == "spots":
                self._spots_forward(ib, lb, data, subset)
                continue
            sb, compact = self._pf_batch_for(ib, True, subset)
            self._pf_forward(lb, sb, self.batches[ib]["K_batch"], data, subset, compact)

    def adjoint_cl(self, data, coeffs, subset=None):
        """coeffs = A^T data in place (zero outside the support); subset=m: A_m^T (only the rows of the angles of
        subset m are read; or a compact array of those rows, subset_data_shape(m))."""
        data, _ = self._subset_data(data, subset)
        check_device(coeffs, self.coeff_shape, "coeffs")
        for ib, lb in enumerate(self.local_batches):
            if lb is None:
                continue
            # bins the PF product does not write are read with weight 0 by the backprojection: keep them finite
            cl.enqueue_fill_buffer(self.queue, self._strips.data, np.float32(0), 0, 4 * lb["n_strip"])
            if self.pf_mode == "spots":
                self._spots_adjoint(ib, lb, data, subset)
            else:
                sb, compact = self._pf_batch_for(ib, False, subset)
                self._pf_adjoint(lb, sb, self.batches[ib]["K_batch"], data, subset, compact)
            self._radon_backward(coeffs, lb, subset)

    # ------------------------------------------------------------------ cell lists (sparse data)

    cell_tile_lines = TY

    def _cells_check(self, cells):
        if cells.lines != TY or cells.R != int(self.N_Omega) or cells.My != int(self.My) or cells.CP != int(self.N_seg):
            raise ValueError("this CellList was not built for this operator (operators.cells.cell_list(b, op))")

    def _cells_rows(self, subset):
        """(device angle list, number of angles, device rowmap (N_Omega,): compact row or -1) for all angles or subset m."""
        om_host = np.arange(int(self.N_Omega)) if subset is None else np.asarray(self.omega_subsets[self._subset(subset)])
        key = tuple(om_host.tolist())
        if getattr(self, "_cells_rowmap_key", None) != key:
            rm = np.full(int(self.N_Omega), -1, np.int32)
            rm[om_host] = np.arange(len(om_host), dtype=np.int32)
            self._cells_rowmap_key = key
            self._cells_rowmap = clarray.to_device(self.queue, rm)
            self._cells_om = clarray.to_device(self.queue, om_host.astype(np.int32))
        return self._cells_om, len(om_host), self._cells_rowmap

    def _cells_sino(self, Rs):
        """The batch projections of Rs angles for the spot cell products: (Rs, My, K_batch_max) float32 (kept)."""
        n = int(Rs) * int(self.My) * int(self.K_batch_max)
        if getattr(self, "_csino", None) is None or self._csino.size < n:
            self._csino = None
            self._csino = clarray.empty(self.queue, (n,), np.float32)
        return self._csino

    def _spots_cells(self, ib, lb, cells, subset, mode, values=None, out=None, delta=None):
        """The spot cell products of batch ib (mode 0: out += forward at the cells from the strips; 1 / 2: the
        strips = adjoint of the cell values / of a periodic pattern)."""
        sp = self.pf_spots
        b = sp.batches[ib]
        om, Rs, rowmap = self._cells_rows(subset)
        sino = self._cells_sino(Rs)
        My, Kmax = int(self.My), int(self.K_batch_max)
        n_s = lb["n_strip"]
        g_s = (-(-n_s // 256) * 256,)
        strip_args = (self._strips.data, sino.data, lb["W"].data, lb["soff"].data, lb["off"].data, lb["pk"].data,
                      np.int32(lb["n"]), np.int32(self.N_Omega), np.int32(My), np.int32(Kmax), np.int32(n_s),
                      rowmap.data)
        cl.enqueue_fill_buffer(self.queue, sino.data, np.float32(0), 0, 4 * Rs * My * Kmax)
        if mode == 0:
            sp.k_strips_sino(self.queue, g_s, (256,), *strip_args, np.int32(1), np.int32(0))
        colptr, col_y, col_c = cells.columns()
        CP = sp.C * sp.P
        dummy = cells.ctile_d
        sp.k_cells(self.queue, (-(-CP // 64) * 64, Rs), (64, 1), sino.data,
                   (out if out is not None else dummy).data, (values if values is not None else dummy).data,
                   b["bptr"].data, b["fk"].data, b["fa"].data, b["fc0"].data, b["fnr"].data, om.data,
                   np.int32(My), np.int32(sp.C), np.int32(sp.P), np.int32(Kmax), np.int32(b["k0"]), np.int32(sp.nr),
                   np.int32(b["LC"]), np.float32(sp.e_lo), np.float32(sp.de), np.int32(sp.full),
                   colptr.data, col_y.data, col_c.data, (delta if delta is not None else dummy).data,
                   np.int32(mode), self._alpha, *sp._spot_args())
        if mode != 0:
            sp.k_strips_sino(self.queue, g_s, (256,), *strip_args, np.int32(0), np.int32(mode == 2))

    def direct_cells_cl(self, coeffs, cells, out, subset=None):
        """out = (A coeffs) at the cells of `cells` (operators.cells.CellList) in place: the cells of all angles
        (b.values' layout) or, subset=m, of the angles of omega subset m (their compact layout, cells.delta). Only
        the PF products of listed cells are computed; no data-sized array."""
        check_device(coeffs, self.coeff_shape, "coeffs")
        self._cells_check(cells)
        om_host = None if subset is None else self.omega_subsets[self._subset(subset)]
        delta, n = cells.delta(om_host)
        if out.size < n or out.dtype != np.float32:
            raise ValueError(f"out must be float32 with at least {n} entries")
        out[:n].fill(0.0)
        R = int(self.N_Omega)
        om, Rs = self._angles(subset)
        for ib, lb in enumerate(self.local_batches):
            if lb is None:
                continue
            self._radon_forward(coeffs, lb, subset)
            if self.pf_mode == "spots":
                self._spots_cells(ib, lb, cells, subset, 0, out=out, delta=delta)
                continue
            sb, compact = self._pf_batch_for(ib, True, subset, full=False)
            Kb = self.batches[ib]["K_batch"]
            self._k_pff_cells(self.queue, (LS_PF * Rs * self._n_tiles,), (LS_PF,), self._strips.data, *self._pf_args(lb),
                              sb["row_ptr_f"].data, sb["col_k"].data, sb["val_f"].data, out.data, np.int32(R),
                              np.int32(self.My), np.int32(self.N_seg), np.int32(Kb), np.int32(self._n_tiles),
                              cl.LocalMemory(4 * TY * Kb), om.data, np.int32(compact), cells.ctile_d.data,
                              cells.idx_d.data, delta.data)
        return out

    def adjoint_cells_cl(self, values, cells, coeffs, subset=None, periodic=False):
        """coeffs = A^T d in place, d the data array that holds `values` at the cells of `cells` (layout as in
        direct_cells_cl) and 0 elsewhere. periodic=True: d = values (N_seg,) on every detector line of the angles
        (all, or those of subset m), e.g. the weight pattern w / g of the Poisson loss's linear term."""
        check_device(coeffs, self.coeff_shape, "coeffs")
        self._cells_check(cells)
        if periodic:
            if values.size != int(self.N_seg):
                raise ValueError(f"periodic values must have N_seg = {self.N_seg} entries")
            delta = cells.delta(None)[0]
        else:
            om_host = None if subset is None else self.omega_subsets[self._subset(subset)]
            delta, n = cells.delta(om_host)
            if values.size < n:
                raise ValueError(f"values must have at least {n} entries")
        R = int(self.N_Omega)
        om, Rs = self._angles(subset)
        for ib, lb in enumerate(self.local_batches):
            if lb is None:
                continue
            cl.enqueue_fill_buffer(self.queue, self._strips.data, np.float32(0), 0, 4 * lb["n_strip"])
            if self.pf_mode == "spots":
                self._spots_cells(ib, lb, cells, subset, 2 if periodic else 1, values=values,
                                  delta=None if periodic else delta)
                self._radon_backward(coeffs, lb, subset)
                continue
            sb, compact = self._pf_batch_for(ib, False, subset, full=bool(periodic))
            Kb = self.batches[ib]["K_batch"]
            self._k_pfa_cells(self.queue, (LS_PA * Rs * self._n_tiles,), (LS_PA,), values.data, *self._pf_args(lb),
                              sb["row_ptr_a"].data, sb["col_j"].data, sb["val_a"].data, self._strips.data, np.int32(R),
                              np.int32(self.My), np.int32(self.N_seg), np.int32(Kb), np.int32(self._n_tiles), self._alpha,
                              cl.LocalMemory(4 * TY * LS_PA), om.data, np.int32(compact), np.int32(self._jc_coop),
                              cl.LocalMemory(4 * TY * self._jc_coop), cells.ctile_d.data, cells.idx_d.data, delta.data,
                              np.int32(bool(periodic)))
            self._radon_backward(coeffs, lb, subset)
        return coeffs

    def direct(self, coeffs):
        """The forward operator, allocating its output: NumPy (n_coef,) -> NumPy (N_Omega, My, N_eta, N_rings), or pyopencl
        -> pyopencl."""
        if isinstance(coeffs, clarray.Array):
            data = clarray.empty(self.queue, self.data_shape, np.float32)
            self.direct_cl(coeffs, data)
            return data
        x = clarray.to_device(self.queue, as_host(coeffs, self.coeff_shape, "coeffs"))
        data = clarray.empty(self.queue, self.data_shape, np.float32)
        self.direct_cl(x, data)
        out = data.get()
        x.base_data.release()
        data.base_data.release()
        return out

    def adjoint(self, data):
        """The adjoint, allocating its output: NumPy (N_Omega, My, N_eta, N_rings) -> NumPy (n_coef,), or pyopencl ->
        pyopencl."""
        if isinstance(data, clarray.Array):
            coeffs = clarray.empty(self.queue, self.coeff_shape, np.float32)
            self.adjoint_cl(data, coeffs)
            return coeffs
        d = clarray.to_device(self.queue, as_host(data, self.data_shape, "data"))
        coeffs = clarray.empty(self.queue, self.coeff_shape, np.float32)
        self.adjoint_cl(d, coeffs)
        out = coeffs.get()
        d.base_data.release()
        coeffs.base_data.release()
        return out

    # ------------------------------------------------------------------ coefficients

    def _pairs(self):
        s = self.support
        return s.k, s.iy, s.ix, self._patches["pair_index"]

    def to_dense(self, x):
        """(K, Ny, Nx) float32 array in the grid's orientation order (zero outside the support)."""
        x = x.get() if isinstance(x, clarray.Array) else np.asarray(x)
        k, iy, ix, pi = self._pairs()
        out = np.zeros((self.K_basis, self.Ny, self.Nx), dtype=np.float32)
        out[k, iy, ix] = x[pi]
        return out

    def from_dense(self, coeffs):
        """The flat coefficients of a (K, Ny, Nx) array (its values outside the support are dropped)."""
        coeffs = np.asarray(coeffs)
        if coeffs.shape != (self.K_basis, self.Ny, self.Nx):
            raise ValueError(f"coeffs must have shape {(self.K_basis, self.Ny, self.Nx)}, not {coeffs.shape}")
        k, iy, ix, pi = self._pairs()
        x = np.zeros(self.n_coef, dtype=np.float32)
        x[pi] = coeffs[k, iy, ix]
        return x

    def to_coo(self, x):
        """(k, iy, ix, value) of every allowed pair (k in the grid's orientation order)."""
        x = x.get() if isinstance(x, clarray.Array) else np.asarray(x)
        k, iy, ix, pi = self._pairs()
        return k.copy(), iy.copy(), ix.copy(), x[pi].astype(np.float32)

    def coefficient_mask(self, mask=None):
        """(n_coef,) float32: 1 for the allowed coefficients (and, given an (Ny, Nx) mask, only where it is True)."""
        m = self._patches["mask"].astype(np.float32)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            k, iy, ix, pi = self._pairs()
            m[pi[~mask[iy, ix]]] = 0.0
        return m

    # ------------------------------------------------------------------ memory

    def device_bytes(self):
        n = super().device_bytes()
        for lb in getattr(self, "local_batches", None) or []:
            if lb is not None:
                n += sum(v.nbytes for v in lb.values() if isinstance(v, clarray.Array))
        for name in ("_strips", "_mask", "_csino"):
            a = getattr(self, name, None)
            if a is not None:
                n += a.nbytes
        return n

    def free_memory(self):
        for lb in getattr(self, "local_batches", None) or []:
            if lb is not None:
                for v in lb.values():
                    if isinstance(v, clarray.Array) and v.base_data is not None:
                        v.base_data.release()
        self.local_batches = None
        for name in ("_strips", "_mask", "_all_omegas"):
            a = getattr(self, name, None)
            if a is not None and a.base_data is not None:
                a.base_data.release()
            setattr(self, name, None)
        super().free_memory()
