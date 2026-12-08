"""Omega subsets of SinglePhaseForwardOperator: the operator restricted to subsets of the rotation angles (SPDHG, OSEM)."""
import numpy as np
import pyopencl as cl
import pyopencl.array as clarray

from ..parallel_radon import ParallelRadon
from .constants import SPMM_TY


# The sparse PF products of pf_kernels.cl restricted to a subset of the rotation angles: work-group dimension 2 runs
# over the subset; the sinogram is compact (subset angle s at row s), the data rows are those of the full operator
# (angle omegas[s]), and so are the CSR rows unless compact (a CSR of the subset's rows only, generated or transposed
# for it: row s). cdata: the data array is compact too (subset angle s at data row s, see subset_data_shape). The arithmetic is that of spmm_pf_forward_c / spmm_pf_adjoint_c.
SUBSET_KERNELS = r"""
#ifndef SPMM_TY
#define SPMM_TY 24
#endif
__kernel void spmm_pf_forward_sub(
    __global const float *sino, __global const int *row_ptr, __global const ushort *col_k, __global const float *val,
    __global float *data, __global const int *omegas, const int My, const int CP, const int Kstride, const int Kb,
    const int KC, __local float *lsino, const int compact, const int cdata)
{
    const int lid = get_local_id(0), ls = get_local_size(0);
    const int j = get_group_id(0) * ls + lid;
    const int y0 = get_group_id(1) * SPMM_TY;
    const int rs = get_group_id(2);
    const int r = omegas[rs];
    const int ny = min(SPMM_TY, My - y0);
    const size_t sline0 = (size_t)rs * My + y0, dline0 = (size_t)(cdata ? rs : r) * My + y0;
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
    const float alpha, const int JC, __local float *ldata, const int compact, const int cdata)
{
    const int lid = get_local_id(0), ls = get_local_size(0);
    const int k = get_group_id(0) * ls + lid;
    const int y0 = get_group_id(1) * SPMM_TY;
    const int rs = get_group_id(2);
    const int r = omegas[rs];
    const int ny = min(SPMM_TY, My - y0);
    const size_t sline0 = (size_t)rs * My + y0, dline0 = (size_t)(cdata ? rs : r) * My + y0;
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


class SubsetMixin:
    """Methods of SinglePhaseForwardOperator (see there for the attributes they use)."""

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
        if self.pf_mode not in ("sparse", "generated", "spots"):
            raise NotImplementedError(f"omega subsets need pf_mode 'sparse', 'generated' or 'spots' (this operator: "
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
        for ib, (b, sb) in enumerate(zip(self.batches, self.sparse_batches or [])):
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

    def subset_data_shape(self, subset):
        """Shape of a compact data array of subset m: (len(subset m), My, N_eta, N_rings), the data rows of the subset's
        angles only (row s = angle omega_subsets[m][s]). direct_cl / adjoint_cl with subset=m accept such an array in
        place of a full one, so a solver's per-subset temporaries need 1/M of the memory."""
        m = self._subset(subset)
        return (len(self.omega_subsets[m]),) + tuple(self.data_shape)[1:]

    def _subset_data(self, data, subset):
        """(data viewed with the full or the compact shape, 1 if compact) for the subset forms of the operator: compact
        if data has the rows of subset m only (subset_data_shape); a subset of all angles has the full rows anyway."""
        from ...utils.arrays import check_device
        full = tuple(self.data_shape)
        if subset is None:
            return check_device(data, full, "data"), 0
        cshape = self.subset_data_shape(subset)
        if cshape[0] < full[0] and isinstance(data, clarray.Array) and data.shape and int(data.shape[0]) == cshape[0]:
            return check_device(data, cshape, "data"), 1
        return check_device(data, full, "data"), 0

    def zero_subset_rows(self, data, subset):
        """data rows of the angles of subset m <- 0 (all of a compact array of the subset, see subset_data_shape)."""
        m = self._subset(subset)
        if int(data.shape[0]) == len(self.omega_subsets[m]) < int(self.N_Omega):
            data.fill(0.0)
            return
        row = int(self.My) * int(self.N_eta * self.N_peaks)
        n = len(self.omega_subsets[m]) * row
        g = (min(n, 1 << 24),)
        self._sub_k["zero_rows"](self.queue, g, None, data.data, self._sub_omegas[m].data, np.uint64(row), np.uint64(n))
