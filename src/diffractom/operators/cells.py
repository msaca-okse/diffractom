"""Cell lists: the cells of a data array that hold counts (SparseCounts), laid out for operators that evaluate the
forward model only there and take their adjoint from values there (direct_cells_cl / adjoint_cells_cl).

Why: with SparseCounts data the Poisson fit needs the prediction only at the cells with counts (the empty cells add
the linear term <A^T (w / g), x>, computed once by an adjoint of the weight pattern). Evaluating A x on the whole data
array, or on one subset's rows of it, then wastes memory (data-sized buffers) and time (PF products of empty cells)
in proportion to the zero share.

Layout: the cells of angle r are those of SparseCounts (indptr[r] .. indptr[r + 1] - 1, flat index y * N_seg + j
increasing). A vector of cell values over an omega subset holds the cells of the subset's angles one after the other
(subset_offsets), the layout of the sparse solvers' per-subset arrays; over all angles it is b.values' layout.
"""
from __future__ import annotations

import numpy as np
import pyopencl.array as clarray

from ..optimization.sparse_counts import SparseCounts, device_copy, subset_offsets


class CellList:
    """The cells with counts of b (SparseCounts) for an operator with data shape b.shape: the angle-ordered device
    copy (shared with the sparse solvers), per (angle, tile of `lines` detector lines) the range of cells, and per
    omega subset the offsets of its compact layout. Built once per data set and operator geometry."""

    def __init__(self, b: SparseCounts, queue, lines=8):
        self.b, self.queue, self.lines = b, queue, int(lines)
        self.shape = b.shape
        self.R, self.My = int(b.shape[0]), int(b.shape[1])
        self.CP = int(b.row // self.My)
        if self.CP * self.My != b.row:
            raise ValueError("SparseCounts rows must be My x N_seg")
        self.n_tiles = -(-self.My // self.lines)
        self.indptr_d, self.idx_d, self.val_d = device_copy(b, queue)
        ct = np.empty(self.R * self.n_tiles + 1, np.int64)
        edges = np.arange(self.n_tiles + 1) * self.lines * self.CP     # flat index where each tile starts
        for r in range(self.R):
            lo, hi = b.indptr[r], b.indptr[r + 1]
            ct[r * self.n_tiles:(r + 1) * self.n_tiles] = lo + np.searchsorted(b.indices[lo:hi], edges[:-1])
        ct[-1] = b.indptr[-1]
        self.ctile_d = clarray.to_device(queue, ct)
        self._delta = {}
        self.nnz = b.nnz

    def nbytes(self):
        n = int(self.ctile_d.nbytes)
        if getattr(self, "_cols", None) is not None:
            n += sum(int(a.nbytes) for a in self._cols)
        return n

    def columns(self):
        """The column view (built once): colptr (R * N_seg + 1, int64), per (angle r, segment j) the range of the
        cells of that segment, ordered by line; col_y (uint16) their line, col_c (int32) their global position.
        6 bytes per cell plus 8 per (angle, segment): what a gradient that sums over the lines at fixed (r, j) reads
        (PFGradient with cells)."""
        if getattr(self, "_cols", None) is None:
            b, CP, My = self.b, self.CP, self.My
            if My >= 2 ** 16 or b.nnz >= 2 ** 31:
                raise ValueError("the column view needs My < 65536 and fewer than 2^31 cells")
            colptr = np.empty(self.R * CP + 1, np.int64)
            col_y = np.empty(b.nnz, np.uint16)
            col_c = np.empty(b.nnz, np.int32)
            for r in range(self.R):
                lo, hi = int(b.indptr[r]), int(b.indptr[r + 1])
                f = b.indices[lo:hi]
                j = f % CP
                o = np.argsort(j, kind="stable")            # cells are ordered by line within an angle: stays so per j
                col_y[lo:hi] = (f[o] // CP).astype(np.uint16)
                col_c[lo:hi] = (lo + o).astype(np.int32)
                colptr[r * CP:(r + 1) * CP] = lo + np.r_[0, np.cumsum(np.bincount(j, minlength=CP))[:-1]]
            colptr[-1] = b.nnz
            q = self.queue
            one = lambda a, dt: clarray.to_device(q, a if a.size else np.zeros(1, dt))
            self._cols = (one(colptr, np.int64), one(col_y, np.uint16), one(col_c, np.int32))
        return self._cols

    def delta(self, omegas=None):
        """(device int64 per listed angle, number of cells): the shift from a cell's global position to its place in
        the compact vector of the angles omegas (None: all angles, shift 0)."""
        key = None if omegas is None else tuple(np.asarray(omegas, np.int64).tolist())
        if key not in self._delta:
            if omegas is None:
                d, n = np.zeros(self.R, np.int64), self.nnz
            else:
                o = np.asarray(omegas, np.int64)
                off = subset_offsets(self.b, o)
                d, n = off[:-1] - self.b.indptr[o], int(off[-1])
            self._delta[key] = (clarray.to_device(self.queue, d), n)
        return self._delta[key]

    def n_cells(self, omegas=None):
        return self.delta(omegas)[1]


def cell_list(b, op):
    """The CellList of b for operator op (cached on b per context and tile height)."""
    lines = int(getattr(op, "cell_tile_lines", 8))
    cache = b.__dict__.setdefault("_cell_lists", {})
    key = (int(op.queue.context.int_ptr), lines)
    if key not in cache:
        if tuple(b.shape[:2]) != tuple(op.data_shape[:2]) or b.row != int(np.prod(op.data_shape[1:])):
            raise ValueError(f"SparseCounts of shape {b.shape} do not match the operator's data {tuple(op.data_shape)}")
        cache[key] = CellList(b, op.queue, lines)
    return cache[key]


# ------------------------------------------------------------------ PF pruning
_PRUNE_SRC = r"""
// mode 0: adjoint rows (r * Kb + k) listing segments col; mode 1: forward rows (r * CP + j) listing orientations
inline int kept(const int row, const int col, __global const uchar *keep, const int Kb, const int CP, const int mode) {
    return mode == 0 ? keep[(size_t)(row / Kb) * CP + col] : keep[row];
}
__kernel void csr_prune_count(__global const int *ptr, __global const ushort *col, __global const uchar *keep,
                              __global int *cnt, const int n_rows, const int Kb, const int CP, const int mode)
{
    const int row = get_global_id(0);
    if (row >= n_rows) return;
    int n = 0;
    if (mode == 1) { if (keep[row]) n = ptr[row + 1] - ptr[row]; }
    else for (int e = ptr[row]; e < ptr[row + 1]; ++e) n += keep[(size_t)(row / Kb) * CP + col[e]] ? 1 : 0;
    cnt[row + 1] = n;
    if (row == 0) cnt[0] = 0;
}
__kernel void csr_prune_fill(__global const int *ptr, __global const ushort *col, __global const float *val,
                             __global const uchar *keep, __global const int *nptr, __global ushort *ocol,
                             __global float *oval, const int n_rows, const int Kb, const int CP, const int mode)
{
    const int row = get_global_id(0);
    if (row >= n_rows) return;
    int o = nptr[row];
    if (o == nptr[row + 1]) return;
    for (int e = ptr[row]; e < ptr[row + 1]; ++e)
        if (kept(row, col[e], keep, Kb, CP, mode)) { ocol[o] = col[e]; oval[o] = val[e]; ++o; }
}
"""
_PRUNE_PRG = {}


def _prune_kernels(ctx):
    import pyopencl as cl
    from pyopencl.scan import InclusiveScanKernel
    key = ctx.int_ptr
    if key not in _PRUNE_PRG:
        prg = cl.Program(ctx, _PRUNE_SRC).build()
        _PRUNE_PRG[key] = (cl.Kernel(prg, "csr_prune_count"), cl.Kernel(prg, "csr_prune_fill"),
                           InclusiveScanKernel(ctx, np.int32, "a+b", neutral="0"))
    return _PRUNE_PRG[key]


def prune_csr(queue, ptr, col, val, keep, n_rows, Kb, CP, mode):
    """The CSR (ptr int32, col uint16, val float32) without the entries outside keep (uint8 (R * CP,): the
    (angle, segment) columns kept). mode 0: adjoint rows (r, k); mode 1: forward rows (r, j). New arrays."""
    import pyopencl.array as clarray
    kc, kf, scan = _prune_kernels(queue.context)
    cnt = clarray.empty(queue, (n_rows + 1,), np.int32)
    g = (-(-n_rows // 256) * 256,)
    a = (np.int32(n_rows), np.int32(Kb), np.int32(CP), np.int32(mode))
    kc(queue, g, (256,), ptr.data, col.data, keep.data, cnt.data, *a)
    scan(cnt)
    nnz = int(cnt[n_rows:n_rows + 1].get()[0])
    ocol = clarray.empty(queue, (max(nnz, 1),), np.uint16)
    oval = clarray.empty(queue, (max(nnz, 1),), np.float32)
    kf(queue, g, (256,), ptr.data, col.data, val.data, keep.data, cnt.data, ocol.data, oval.data, *a)
    return cnt, ocol, oval, nnz


def pf_keep_mask(b, n_seg, angles=None):
    """(N_Omega * n_seg,) uint8: 1 for the (angle, segment) columns to keep in a pruned PF matrix: those with a
    count at some translation, and every column of the angles not pruned (angles: the pruned angles; default
    those with any count in b, so the held-out angles of a fit keep their whole PF)."""
    R = int(b.shape[0])
    keep = np.ones((R, int(n_seg)), np.uint8)
    rows = np.flatnonzero(np.diff(b.indptr) > 0) if angles is None else np.asarray(angles)
    for r in rows:
        keep[r] = 0
        keep[r, np.unique(b.indices[b.indptr[r]:b.indptr[r + 1]] % int(n_seg))] = 1
    return keep.ravel()


# ------------------------------------------------------------------ cell products of the (K, Ny, Nx) operator
_GLOBAL_SRC = r"""
// sino[(rs * My + y) * Kmax + k]: the batch's projections of the listed angles (row rs = angle om[rs]); the PF CSR of
// the batch: forward rows (r or rs, j) listing orientations, adjoint rows (r or rs, k) listing segments (cpf: rows
// of the listed angles only). Column view (CellList.columns): the cells of (angle r, segment j).
// out[col_c + cdelta[rs]] += sum_k PF[r, j, k] sino[rs, y, k] over the cells of (r, j)
__kernel void gcells_forward(__global const float *sino, __global const int *row_ptr, __global const ushort *col_k,
                             __global const float *val, __global const long *colptr, __global const ushort *col_y,
                             __global const int *col_c, __global const long *cdelta, __global const int *om,
                             __global float *out, const int Rs, const int CP, const int My, const int Kmax,
                             const int cpf)
{
    const int j = get_global_id(0), rs = get_global_id(1);
    if (j >= CP || rs >= Rs) return;
    const int r = om[rs];
    const long cb = colptr[(size_t)r * CP + j], ce = colptr[(size_t)r * CP + j + 1];
    if (cb == ce) return;
    const int pr = (cpf ? rs : r) * CP + j;
    const int e0 = row_ptr[pr], e1 = row_ptr[pr + 1];
    if (e0 == e1) return;
    const long dl = cdelta[rs];
    for (long c = cb; c < ce; ++c) {
        __global const float *s = sino + ((size_t)rs * My + col_y[c]) * Kmax;
        float acc = 0.0f;
        for (int e = e0; e < e1; ++e) acc += val[e] * s[col_k[e]];
        out[(long)col_c[c] + dl] += acc;
    }
}

// sino[rs, y, k] = alpha sum_j PF[r, j, k] d[r, y, j], d = v at the cells (periodic: d = vp[j] on every line)
__kernel void gcells_adjoint(__global const float *v, __global const float *vp, const int periodic,
                             __global const int *row_ptr, __global const ushort *col_j, __global const float *val,
                             __global const long *colptr, __global const ushort *col_y, __global const int *col_c,
                             __global const long *cdelta, __global const int *om, __global float *sino,
                             const int Rs, const int CP, const int My, const int Kmax, const int Kb, const int cpf,
                             const float alpha)
{
    const int k = get_global_id(0), rs = get_global_id(1);
    if (k >= Kb || rs >= Rs) return;
    const int r = om[rs];
    __global float *s = sino + (size_t)rs * My * Kmax + k;
    for (int y = 0; y < My; ++y) s[(size_t)y * Kmax] = 0.0f;
    const int pr = (cpf ? rs : r) * Kb + k;
    const long dl = cdelta[rs];
    float u = 0.0f;
    for (int e = row_ptr[pr]; e < row_ptr[pr + 1]; ++e) {
        const int j = col_j[e];
        const float a = alpha * val[e];
        if (periodic) { u += a * vp[j]; continue; }
        const long cb = colptr[(size_t)r * CP + j], ce = colptr[(size_t)r * CP + j + 1];
        for (long c = cb; c < ce; ++c) s[(size_t)col_y[c] * Kmax] += a * v[(long)col_c[c] + dl];
    }
    if (periodic) for (int y = 0; y < My; ++y) s[(size_t)y * Kmax] = u;
}

// spots, periodic: row (rs, 0) of sino spread over every line
__kernel void gcells_spread(__global float *sino, const int Rs, const int My, const int Kmax, const int Kb)
{
    const int k = get_global_id(0), rs = get_global_id(1);
    if (k >= Kb || rs >= Rs) return;
    __global float *s = sino + (size_t)rs * My * Kmax + k;
    const float u = s[0];
    for (int y = 1; y < My; ++y) s[(size_t)y * Kmax] = u;
}
"""
_GLOBAL_PRG = {}


def global_cell_kernels(ctx):
    import pyopencl as cl
    key = ctx.int_ptr
    if key not in _GLOBAL_PRG:
        prg = cl.Program(ctx, _GLOBAL_SRC).build()
        _GLOBAL_PRG[key] = {n: cl.Kernel(prg, n) for n in ("gcells_forward", "gcells_adjoint", "gcells_spread")}
    return _GLOBAL_PRG[key]
