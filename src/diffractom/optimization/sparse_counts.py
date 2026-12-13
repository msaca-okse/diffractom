"""Photon counts stored sparsely: only the cells with counts (SparseCounts), and the Poisson fit on them.

Why (ID11 open data, 2026-12-11): integrated scanning-3DXRD data at the native resolution (every frame, 0.25 deg eta
bins) are 62-93 % zero cells (Cu2O 93 %, NMC 90 %, alumina 89 %, a Ni superalloy 62 %); at 4 frames x 0.5 deg still
13-60 %. The data-sized arrays of the solvers (SPDHG: the data, the dual variable and two step sizes, 16 bytes per
cell) then fill the GPU long before the information does.

Exact, without a threshold: a cell with b = 0 adds (w / g)(A x)_i + const to the Poisson deviance, a linear term.
In SPDHG its dual variable has the closed-form optimum y_i = w_i / g_i, and the dual update keeps it there
(y' = min(y + sigma (A x + bg), w / g) = w / g, since A x >= 0): such cells need no storage at all. Their share of
z = A^T y is A^T (w / g on the zero cells), computed once at the start. Only the nonzero cells keep y, the step size
sigma and b (and their index): 16 bytes per nonzero cell instead of 16 per cell, plus two compact buffers of one
subset's rows (operator.subset_data_shape) for the forward and the dual change.

The iterates are those of the dense SPDHG started from that dual variable (y = w / g on the zero cells, 0 elsewhere)
instead of y = 0; both converge to the same optimum (tests/test_sparse_counts.py compares them).

Thresholded sparse data (ImageD11's segmented frames keep only pixels above a cut, typically 1 count) are not exact
in this sense: the dropped cells are known to hold at most `cut` counts, not zero. With cut = 0 the format is exact.
"""
import numpy as np


class SparseCounts:
    """Counts of shape (N_Omega, My, N_eta, N_rings) (or flat (N_Omega, My, N_seg)) stored by angle: for angle a,
    the flat indices within its row (0 .. My * N_seg - 1, increasing) of the nonzero cells, and their values.

    indptr: (N_Omega + 1,) int64; indices: (nnz,) int32; values: (nnz,) float32 (any non-negative data, e.g. counts
    scaled by a ring factor; only exact zeros are left out)."""

    def __init__(self, shape, indptr, indices, values):
        self.shape = tuple(int(s) for s in shape)
        self.row = int(np.prod(self.shape[1:]))
        self.indptr = np.ascontiguousarray(indptr, np.int64)
        self.indices = np.ascontiguousarray(indices, np.int32)
        self.values = np.ascontiguousarray(values, np.float32)
        if self.indptr.shape != (self.shape[0] + 1,) or self.indptr[0] != 0 or self.indptr[-1] != self.values.size \
                or self.indices.size != self.values.size:
            raise ValueError("indptr must have N_Omega + 1 entries from 0 to nnz, indices and values nnz each")
        if self.row >= 2 ** 31:
            raise ValueError("one angle's row must have fewer than 2^31 cells")

    dtype = np.dtype(np.float32)
    ndim = property(lambda self: len(self.shape))
    size = property(lambda self: int(np.prod(self.shape)))
    nnz = property(lambda self: int(self.values.size))

    @classmethod
    def from_dense(cls, b):
        """From a dense array (NumPy, or anything np.asarray takes), angle by angle (no second dense copy)."""
        b = np.asarray(b)
        n = b.shape[0]
        indptr = np.zeros(n + 1, np.int64)
        idx, val = [], []
        for a in range(n):
            r = np.asarray(b[a], np.float32).ravel()
            nz = np.flatnonzero(r)
            idx.append(nz.astype(np.int32))
            val.append(r[nz])
            indptr[a + 1] = indptr[a] + nz.size
        return cls(b.shape, indptr, np.concatenate(idx) if idx else np.zeros(0, np.int32),
                   np.concatenate(val) if val else np.zeros(0, np.float32))

    def to_dense(self):
        out = np.zeros((self.shape[0], self.row), np.float32)
        for a in range(self.shape[0]):
            s, e = self.indptr[a], self.indptr[a + 1]
            out[a, self.indices[s:e]] = self.values[s:e]
        return out.reshape(self.shape)

    def __array__(self, dtype=None, copy=None):
        d = self.to_dense()
        return d if dtype is None else d.astype(dtype)

    def zero_share(self):
        """The share of cells without counts."""
        return 1.0 - self.nnz / max(self.size, 1)

    def subset_entries(self, omegas):
        """The nonzero cells of the angles omegas (in that order) as (compact index s * row + index, value): the
        layout of a compact array of those angles' rows (operator.subset_data_shape)."""
        t, v = [], []
        for s, a in enumerate(np.asarray(omegas, np.int64)):
            lo, hi = self.indptr[a], self.indptr[a + 1]
            t.append(self.indices[lo:hi].astype(np.int64) + s * self.row)
            v.append(self.values[lo:hi])
        tt = np.concatenate(t) if t else np.zeros(0, np.int64)
        if tt.size and tt.max() >= 2 ** 31:
            raise ValueError("a subset's compact array has more than 2^31 cells; use more subsets")
        return tt.astype(np.int32), (np.concatenate(v) if v else np.zeros(0, np.float32))

    def release_device(self):
        """Free the device copies kept on this object (SparseOSEM's per-subset entries, device_copy)."""
        self.__dict__.pop("_device_entries", None)
        self.__dict__.pop("_device_by_angle", None)
        self.__dict__.pop("_cell_lists", None)

    def __repr__(self):
        return f"SparseCounts(shape={self.shape}, nnz={self.nnz}, zero share {100 * self.zero_share():.1f} %)"


def device_copy(b, queue):
    """The device copy of b's cells with counts, by angle (indptr int64, indices int32, values float32), kept on b
    per OpenCL context: one copy for every subset split of the angles (refiner, refits), 16 bytes per angle plus 8
    per nonzero cell. Freed by b.release_device()."""
    import pyopencl.array as clarray
    cache = b.__dict__.setdefault("_device_by_angle", {})
    key = int(queue.context.int_ptr)
    if key not in cache:
        one = lambda a, dt: clarray.to_device(queue, a if a.size else np.zeros(1, dt))
        cache[key] = (one(b.indptr, np.int64), one(b.indices, np.int32), one(b.values, np.float32))
    return cache[key]


def subset_offsets(b, omegas):
    """(n + 1,) int64: the running count of b's nonzero cells over the angles omegas (in that order)."""
    o = np.asarray(omegas, np.int64)
    return np.concatenate([[0], np.cumsum(b.indptr[o + 1] - b.indptr[o])]).astype(np.int64)
