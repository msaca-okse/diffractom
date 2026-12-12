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
