"""The Poisson data term on the GPU for the solvers and refiners that work with a prediction pred = A x (PoissonTerm):
the deviance on the fitted angles, the EM ratio, and the gradient and Fisher curvature with respect to the prediction.

    f = sum_i fit_i w_i / g_i [ mu_i - b_i + b_i log(b_i / mu_i) ],   mu_i = max(pred_i, 0) + bg_i + eps_counts g_i

(the Poisson loss; fit_i: the angle of point i is fitted). w, g, bg: per segment, per (translation, segment) or
data-shaped (the Poisson loss's conventions; None: w = g = 1, bg = 0).
"""
import numpy as np
import pyopencl.array as clarray
from pyopencl.elementwise import ElementwiseKernel
from pyopencl.reduction import ReductionKernel

from .fista_poisson import _periodic
from ..utils.arrays import as_host, check_device, per_point_host
from ..utils.transfer import to_device as to_dev

_PRE_F32 = r"""
#define PER(a, p, i) ((p) ? (a)[(i) % (p)] : 0.0f)
#define LDB(a, i) ((a)[i])
#define PERB(a, p, i) PER(a, p, i)
typedef float dtype_t;
"""
_PRE_BF16 = r"""
#define PER(a, p, i) ((p) ? (a)[(i) % (p)] : 0.0f)
#define LDB(a, i) as_float(((uint)(a)[i]) << 16)
#define PERB(a, p, i) ((p) ? LDB(a, (i) % (p)) : 0.0f)
typedef ushort dtype_t;
"""
_PRE = _PRE_F32
_COMMON_T = ("const {t} *b, const float *w, unsigned long pw, const float *g, unsigned long pg, const {t} *bg, "
             "unsigned long pbg, const unsigned char *fit, unsigned long row, float eps")
_COMMON = _COMMON_T.format(t="float")


_DEV_FN = r"""
double pt_dev(long i, long t, __global const float *pred, __global const dtype_t *b, __global const float *w,
              unsigned long pw, __global const float *g, unsigned long pg, __global const dtype_t *bg,
              unsigned long pbg, __global const unsigned char *fit, unsigned long row, float eps)
{   // point i of the full data, its prediction at index t (t = i, or the index in a compact array of rows)
    if (!fit[i / row]) return 0.0;
    const float wi = PER(w, pw, i);
    if (wi == 0.0f) return 0.0;
    const float gi = PER(g, pg, i);
    const double mu = (double)fmax(pred[t], 0.0f) + PERB(bg, pbg, i) + eps * gi;
    const double bi = LDB(b, i);
    return wi / gi * (mu - bi + (bi > 0.0 ? bi * log(bi / mu) : 0.0));
}"""


def to_bfloat16(a):
    """float32 -> bfloat16 bit patterns (uint16, round to nearest even): the float32 range with an 8-bit mantissa
    (relative rounding <= 2^-9), half the memory. NaN and inf are kept."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    r = ((u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    special = (u & 0x7F800000) == 0x7F800000
    if special.any():
        r[special] = (u[special] >> 16).astype(np.uint16) | np.uint16(0x40) * ((u[special] & 0x7FFFFF) != 0)
    return r


_BF16_KERNELS = {}


def device_bfloat16(queue, a, shape, name, chunk=1 << 26):
    """to_bfloat16 on the GPU (the same rounding, bit for bit): a pyopencl float32 array is converted in place on the
    device, a NumPy array is uploaded as float32 in chunks of `chunk` values (one staging buffer) and converted there.
    The host conversion took 3.3 s per GB (NWA slice 36: most of OSEM's 20 s of data setup per call)."""
    ctx = queue.context
    k = _BF16_KERNELS.get(ctx)
    if k is None:
        k = _BF16_KERNELS[ctx] = ElementwiseKernel(
            ctx, "const float *a, unsigned short *out, unsigned long off",   # size: the chunk a
            "const uint u = as_uint(a[i]); "
            "out[off + i] = ((u & 0x7F800000u) == 0x7F800000u) ? "
            "(ushort)((u >> 16) | (((u & 0x7FFFFFu) != 0u) ? 0x40u : 0u)) : "
            "(ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16)", "to_bf16")
    if isinstance(a, clarray.Array):
        a = check_device(a, shape, name)
        out = clarray.empty(queue, a.shape, np.uint16)
        k(a, out, np.uint64(0), queue=queue)
        return out
    h = as_host(a, shape, name).ravel()
    out = clarray.empty(queue, tuple(shape), np.uint16)
    stage = clarray.empty(queue, (min(chunk, h.size),), np.float32)
    for i0 in range(0, h.size, chunk):
        n = min(chunk, h.size - i0)
        st = stage[:n]
        st.set(h[i0:i0 + n])
        k(st, out, np.uint64(i0), queue=queue)
    queue.finish()
    return out


def from_bfloat16(a):
    return (np.asarray(a, np.uint16).astype(np.uint32) << 16).view(np.float32)


class PoissonTerm:
    def __init__(self, queue, data_shape, b, weights=None, gain=None, background=None, fit_rows=None,
                 eps_counts=1e-3, storage="float32"):
        """fit_rows: bool (N_Omega,) or indices of the fitted angles (None: all). storage: "float32", or "bfloat16"
        (the data b and the background kept as bfloat16 on the GPU, half the memory; computing stays in float32;
        rounding <= 2^-9 relative, far below the Poisson noise of any count that large: on Al1050 the held-out
        deviance changed by 6e-7 relative)."""
        if storage not in ("float32", "bfloat16"):
            raise ValueError("storage must be 'float32' or 'bfloat16'")
        self.storage = storage
        self.queue = q = queue
        ctx = q.context
        self.dshape = dshape = tuple(int(d) for d in data_shape)
        self._up = []
        one = np.ones(1, np.float32)
        if storage == "bfloat16":
            self.b = device_bfloat16(q, b, dshape, "b")
            self.bg, self.pbg = None, 0
            if background is not None:
                if isinstance(background, clarray.Array) and background.size == int(np.prod(dshape)):
                    self.bg, self.pbg = device_bfloat16(q, background.reshape(dshape), dshape, "background"), \
                        int(background.size)
                else:
                    bgh = background.get() if isinstance(background, clarray.Array) else background
                    h = per_point_host(bgh, dshape, "background")
                    self.bg, self.pbg = device_bfloat16(q, h, h.shape, "background"), int(h.size)
        else:
            self.b = check_device(b, dshape, "b") if isinstance(b, clarray.Array) else \
                to_dev(q, as_host(b, dshape, "b"))
            self.bg, self.pbg = _periodic(q, background, dshape, "background", self._up)
        self.w, self.pw = _periodic(q, weights if weights is not None else one, dshape, "weights", self._up)
        self.g, self.pg = _periodic(q, gain if gain is not None else one, dshape, "gain", self._up)
        if self.bg is None:
            self.bg = clarray.zeros(q, (1,), np.uint16 if storage == "bfloat16" else np.float32)
        self.row = int(np.prod(dshape[1:]))
        fit = np.ones(dshape[0], np.uint8)
        if fit_rows is not None:
            r = np.asarray(fit_rows)
            fit[:] = 0
            fit[np.flatnonzero(r) if r.dtype == bool else r.astype(np.int64)] = 1
        self.fit_host = fit.astype(bool)
        self.fit = clarray.to_device(q, fit)
        self.eps = np.float32(eps_counts)
        pre = _PRE_BF16 if storage == "bfloat16" else _PRE_F32
        _COMMON = _COMMON_T.format(t="ushort" if storage == "bfloat16" else "float")
        self._common = _COMMON
        head = ("const unsigned long a = i / row; const float wi = fit[a] ? PER(w, pw, i) : 0.0f; "
                "const float gi = PER(g, pg, i); const float mu = fmax(pred[i], 0.0f) + PERB(bg, pbg, i) + eps * gi; ")
        self._ratio = ElementwiseKernel(ctx, "float *out, const float *pred, " + _COMMON,
                                        head + "out[i] = wi / gi * LDB(b, i) / mu", "pt_ratio", preamble=pre)
        self._wg = ElementwiseKernel(ctx, "float *out, " + _COMMON,
                                     "const unsigned long a = i / row; "
                                     "out[i] = fit[a] ? PER(w, pw, i) / PER(g, pg, i) : 0.0f", "pt_wg",
                                     preamble=pre)
        self._gc = ElementwiseKernel(ctx, "float *r, float *c, const float *pred, float floor, " + _COMMON,
                                     head + "r[i] = wi / gi * (1.0f - LDB(b, i) / mu); "
                                            "c[i] = wi / (gi * fmax(mu, floor * gi))", "pt_grad_curv",
                                     preamble=pre)
        self._dev = ReductionKernel(
            ctx, np.float64, neutral="0", reduce_expr="a+b",
            map_expr="pt_dev(i, i, pred, b, w, pw, g, pg, bg, pbg, fit, row, eps)",
            arguments="const float *pred, " + _COMMON,
            preamble=pre + _DEV_FN)

        # the same on a compact array of some angles' rows (pred, out: row s = angle rows[s]; b, w, g, bg full):
        # index t of the compact array <-> j = rows[t / row] row + t % row of the full one
        self._mk_mapped(ctx, pre)

    def _mk_mapped(self, ctx, pre):
        _COMMON = self._common
        idx = ("const unsigned long t = i; const unsigned long a = rows[t / row]; "
               "const unsigned long j = a * row + t % row; ")
        head = (idx + "const float wi = fit[a] ? PER(w, pw, j) : 0.0f; const float gi = PER(g, pg, j); "
                "const float mu = fmax(pred[t], 0.0f) + PERB(bg, pbg, j) + eps * gi; ")
        self._ratio_m = ElementwiseKernel(ctx, "float *out, const float *pred, const int *rows, " + _COMMON,
                                          head + "out[t] = wi / gi * LDB(b, j) / mu", "pt_ratio_m", preamble=pre)
        self._wg_m = ElementwiseKernel(ctx, "float *out, const int *rows, " + _COMMON,
                                       idx + "out[t] = fit[a] ? PER(w, pw, j) / PER(g, pg, j) : 0.0f", "pt_wg_m",
                                       preamble=pre)
        self._gc_m = ElementwiseKernel(ctx, "float *r, float *c, const float *pred, float floor, const int *rows, "
                                       + _COMMON, head + "r[t] = wi / gi * (1.0f - LDB(b, j) / mu); "
                                       "c[t] = wi / (gi * fmax(mu, floor * gi))", "pt_grad_curv_m", preamble=pre)
        self._dev_m = ReductionKernel(
            ctx, np.float64, neutral="0", reduce_expr="a+b",
            map_expr="pt_dev((long)rows[i / row] * row + i % row, i, pred, b, w, pw, g, pg, bg, pbg, fit, row, eps)",
            arguments="const float *pred, const int *rows, " + _COMMON,
            preamble=pre + _DEV_FN)
        # sum over the fitted points of w / g (b - bg): the counts EM's flat start matches (no data-sized scratch)
        self._tot = ReductionKernel(
            ctx, np.float64, neutral="0", reduce_expr="a+b",
            map_expr="fit[i / row] ? (double)(PER(w, pw, i) / PER(g, pg, i)) * "
                     "((double)LDB(b, i) - (double)PERB(bg, pbg, i)) : 0.0",
            arguments=_COMMON, preamble=pre)

    def _args(self):
        return (self.b, self.w, np.uint64(self.pw), self.g, np.uint64(self.pg), self.bg, np.uint64(self.pbg),
                self.fit, np.uint64(self.row), self.eps)

    def deviance(self, pred, rows=None):
        """The deviance of the prediction pred (= A x, data-shaped GPU array) on the fitted angles. rows: a GPU int32
        array of angle indices; pred then holds those angles' rows only (compact, row s = angle rows[s])."""
        if rows is not None:
            return float(self._dev_m(pred, rows, *self._args(), queue=self.queue).get())
        return float(self._dev(pred, *self._args(), queue=self.queue).get())

    def fitted_total(self):
        """sum over the fitted points of w / g (b - bg)."""
        return float(self._tot(*self._args(), queue=self.queue).get())

    def n_points(self):
        """The number of counted data points (fitted angle, weight != 0)."""
        w = self.w.get()
        wf = np.resize(w, int(np.prod(self.dshape))).reshape(self.dshape[0], -1)[self.fit_host]
        return int(np.count_nonzero(wf))

    def em_ratio(self, pred, out, rows=None):
        """out = w b / (g mu) on the fitted angles (0 elsewhere): A^T of it is EM's back-projection. rows: pred and
        out compact (the rows of these angles only, see deviance)."""
        if rows is not None:
            self._ratio_m(out, pred, rows, *self._args())
            return
        self._ratio(out, pred, *self._args())

    def weight_over_gain(self, out, rows=None):
        """out = w / g on the fitted angles (0 elsewhere): A^T of it is EM's sensitivity. rows: out compact."""
        if rows is not None:
            self._wg_m(out, rows, *self._args())
            return
        self._wg(out, *self._args())

    def grad_curv(self, pred, r, c, floor_counts=0.25, rows=None):
        """r = d f / d pred = w/g (1 - b/mu) and c = w / (g max(mu, floor_counts g)) (the Fisher information, mu at
        least floor_counts photons) on the fitted angles, 0 elsewhere. rows: pred, r, c compact."""
        if rows is not None:
            self._gc_m(r, c, pred, np.float32(floor_counts), rows, *self._args())
            return
        self._gc(r, c, pred, np.float32(floor_counts), *self._args())


_SPARSE_PRE = r"""
#define PER(a, p, i) ((p) ? (a)[(i) % (p)] : 0.0f)
inline long find_sub(__global const long *off, const long n, const long i)
{   // the largest s with off[s] <= i (off increasing, off[0] = 0, i < off[n])
    long lo = 0, hi = n;
    while (hi - lo > 1) { const long mid = (lo + hi) >> 1; if (off[mid] <= i) lo = mid; else hi = mid; }
    return lo;
}
"""
_SP_ARGS = ("const float *w, unsigned long pw, const float *g, unsigned long pg, const float *bg, unsigned long pbg, "
            "const unsigned char *fit, unsigned long row, float eps")
_SP_ENT = ("const long s = find_sub(off, nr, (long)i); const long a = rows[s]; "
           "const long e = indptr[a] + ((long)i - off[s]); const long cell = idx[e]; "
           "const long t = s * (long)row + cell; const long j = a * (long)row + cell; "
           "const float wi = fit[a] ? PER(w, pw, j) : 0.0f; const float gi = PER(g, pg, j); "
           "const float mu = fmax(pred[t], 0.0f) + PER(bg, pbg, j) + eps * gi; const float bi = val[e]; ")
_SP_DENSE = ("const long t = i; const long a = rows[t / row]; const long j = a * (long)row + t % row; "
             "const float wi = fit[a] ? PER(w, pw, j) : 0.0f; const float gi = PER(g, pg, j); "
             "const float mu = fmax(pred[t], 0.0f) + PER(bg, pbg, j) + eps * gi; ")


class SparsePoissonTerm:
    """PoissonTerm's compact-row methods (deviance, grad_curv with rows=) on SparseCounts data, without a dense copy:
    every cell of the rows gets the b = 0 part (w/g mu; r = w/g, c as PoissonTerm), then the cells with counts add
    their b terms (- b + b log(b / mu); r -= w/g b / mu), read from the angle-ordered device copy
    (sparse_counts.device_copy, shared by every subset split). The same values as PoissonTerm up to float rounding."""

    storage = "sparse"

    def __init__(self, queue, data_shape, b, weights=None, gain=None, background=None, fit_rows=None,
                 eps_counts=1e-3):
        from .sparse_counts import device_copy
        self.queue = q = queue
        ctx = q.context
        self.dshape = dshape = tuple(int(d) for d in data_shape)
        if b.shape[0] != dshape[0] or b.row != int(np.prod(dshape[1:])):
            raise ValueError(f"b has shape {b.shape}, the operator's data {dshape}")
        self.b = b
        self._up = []
        one = np.ones(1, np.float32)
        self.w, self.pw = _periodic(q, weights if weights is not None else one, dshape, "weights", self._up)
        self.g, self.pg = _periodic(q, gain if gain is not None else one, dshape, "gain", self._up)
        self.bg, self.pbg = _periodic(q, background, dshape, "background", self._up)
        if self.bg is None:
            self.bg = clarray.zeros(q, (1,), np.float32)
        self.row = int(np.prod(dshape[1:]))
        fit = np.ones(dshape[0], np.uint8)
        if fit_rows is not None:
            r = np.asarray(fit_rows)
            fit[:] = 0
            fit[np.flatnonzero(r) if r.dtype == bool else r.astype(np.int64)] = 1
        self.fit_host = fit.astype(bool)
        self.fit = clarray.to_device(q, fit)
        self.eps = np.float32(eps_counts)
        self.indptr, self.idx, self.val = device_copy(b, q)
        self._offs = {}
        ent = "const long *off, const long nr, const int *rows, const long *indptr, const int *idx, const float *val, "
        self._dev0 = ReductionKernel(ctx, np.float64, neutral="0", reduce_expr="a+b",
                                     map_expr="pt_sp_dev0(i, pred, rows, w, pw, g, pg, bg, pbg, fit, row, eps)",
                                     arguments="const float *pred, const int *rows, " + _SP_ARGS,
                                     preamble=_SPARSE_PRE + r"""
double pt_sp_dev0(long i, __global const float *pred, __global const int *rows, __global const float *w,
                  unsigned long pw, __global const float *g, unsigned long pg, __global const float *bg,
                  unsigned long pbg, __global const unsigned char *fit, unsigned long row, float eps)
{ """ + _SP_DENSE + " return wi == 0.0f ? 0.0 : (double)wi / gi * mu; }")
        self._dev1 = ReductionKernel(ctx, np.float64, neutral="0", reduce_expr="a+b",
                                     map_expr="pt_sp_dev1(i, off, nr, rows, indptr, idx, val, pred, w, pw, g, pg, bg, "
                                              "pbg, fit, row, eps)",
                                     arguments=ent + "const float *pred, " + _SP_ARGS,
                                     preamble=_SPARSE_PRE + r"""
double pt_sp_dev1(long i, __global const long *off, const long nr, __global const int *rows,
                  __global const long *indptr, __global const int *idx, __global const float *val,
                  __global const float *pred, __global const float *w, unsigned long pw, __global const float *g,
                  unsigned long pg, __global const float *bg, unsigned long pbg, __global const unsigned char *fit,
                  unsigned long row, float eps)
{ """ + _SP_ENT + " return wi == 0.0f ? 0.0 : (double)wi / gi * (-(double)bi + (double)bi * log((double)bi / (double)mu)); }")
        self._gc0 = ElementwiseKernel(ctx, "float *r, float *c, const float *pred, float floor, const int *rows, "
                                      + _SP_ARGS, _SP_DENSE + "r[t] = wi / gi; c[t] = wi / (gi * fmax(mu, floor * gi))",
                                      "pt_sp_gc0", preamble=_SPARSE_PRE)
        self._gc1 = ElementwiseKernel(ctx, ent + "float *r, const float *pred, " + _SP_ARGS,
                                      _SP_ENT + "r[t] -= wi / gi * bi / mu", "pt_sp_gc1", preamble=_SPARSE_PRE)
        # cell vectors (operators/cells.py: pred, r, c at the subset's cells with counts, entry i)
        ent_c = _SP_ENT.replace("fmax(pred[t], 0.0f)", "fmax(pred[i], 0.0f)")
        self._dev1c = ReductionKernel(ctx, np.float64, neutral="0", reduce_expr="a+b",
                                      map_expr="pt_sp_dev1c(i, off, nr, rows, indptr, idx, val, pred, w, pw, g, pg, bg, "
                                               "pbg, fit, row, eps)",
                                      arguments=ent + "const float *pred, " + _SP_ARGS,
                                      preamble=_SPARSE_PRE + r"""
double pt_sp_dev1c(long i, __global const long *off, const long nr, __global const int *rows,
                   __global const long *indptr, __global const int *idx, __global const float *val,
                   __global const float *pred, __global const float *w, unsigned long pw, __global const float *g,
                   unsigned long pg, __global const float *bg, unsigned long pbg, __global const unsigned char *fit,
                   unsigned long row, float eps)
{ """ + ent_c + " return wi == 0.0f ? 0.0 : (double)wi / gi * (-(double)bi + (double)bi * log((double)bi / (double)mu)); }")
        self._gcc = ElementwiseKernel(ctx, ent + "float *r, float *c, const float *pred, float floor, " + _SP_ARGS,
                                      ent_c + "const float mf = fmax(mu, floor * gi); r[i] = -wi / gi * bi / mu; "
                                      "c[i] = wi / gi * bi / (mf * mf)", "pt_sp_gcc", preamble=_SPARSE_PRE)
        # Fisher: c = w / (g max(mu, floor g)) at the cells minus the empty-cell value w / (g max(bg + eps g, floor g))
        # (a row added on every cell by the caller: periodic_curvature)
        self._gcf = ElementwiseKernel(ctx, ent + "float *r, float *c, const float *pred, float floor, " + _SP_ARGS,
                                      ent_c + "r[i] = -wi / gi * bi / mu; const float m0 = PER(bg, pbg, j) + eps * gi; "
                                      "c[i] = wi == 0.0f ? 0.0f : wi / (gi * fmax(mu, floor * gi)) - wi / (gi * fmax(m0, floor * gi))",
                                      "pt_sp_gcf", preamble=_SPARSE_PRE)
        self._gcn = ElementwiseKernel(ctx, ent + "float *r, float *c, const float *pred, float floor, " + _SP_ARGS,
                                      ent_c + "r[i] = -wi / gi * bi / mu; c[i] = wi / (gi * fmax(mu, floor * gi))",
                                      "pt_sp_gcn", preamble=_SPARSE_PRE)

    def _sub(self, rows):
        """(device offsets, n rows, nnz) of the subset whose angles are the device array rows (cached)."""
        k = int(rows.data.int_ptr)
        if k not in self._offs:
            from .sparse_counts import subset_offsets
            o = subset_offsets(self.b, rows.get())
            self._offs[k] = (clarray.to_device(self.queue, o), np.int64(len(o) - 1), int(o[-1]), rows)
        return self._offs[k][:3]

    def _args(self):
        return (self.w, np.uint64(self.pw), self.g, np.uint64(self.pg), self.bg, np.uint64(self.pbg), self.fit,
                np.uint64(self.row), self.eps)

    def _ent(self, rows):
        off, nr, nnz = self._sub(rows)
        return (off, nr, rows, self.indptr, self.idx, self.val), nnz

    def deviance(self, pred, rows=None):
        if rows is None:
            raise ValueError("SparsePoissonTerm works on compact rows only (rows=)")
        f = float(self._dev0(pred, rows, *self._args(), queue=self.queue).get())
        ent, nnz = self._ent(rows)
        if nnz:
            f += float(self._dev1(*ent, pred, *self._args(), range=slice(nnz), queue=self.queue).get())
        return f

    def deviance_cells(self, pred, rows):
        """The cells-with-counts part of the deviance, sum (w/g)(-b + b log(b / mu)), from the prediction at the cells
        of the subset whose angles are rows (pred: a cell vector, operator.direct_cells_cl). The rest of the deviance
        is linear in the coefficients: <A^T (w/g), x> + linear_constant."""
        ent, nnz = self._ent(rows)
        if not nnz:
            return 0.0
        return float(self._dev1c(*ent, pred, *self._args(), range=slice(nnz), queue=self.queue).get())

    def periodic_curvature(self, floor_counts=0.25):
        """(My x N_seg) float32 on the host: w / (g max(bg + eps g, floor g)), the Fisher curvature of an empty cell
        whose prediction is its background (weights, gain and background repeating along the rows); None when the
        background varies along the angles."""
        row = self.row
        if self.pbg and row % self.pbg:
            return None
        res = lambda a, p, d: np.resize(a.get().astype(np.float64), row) if p else np.full(row, d)
        w, g, bg = res(self.w, self.pw, 1.0), res(self.g, self.pg, 1.0), res(self.bg, self.pbg, 0.0)
        return (w / (g * np.maximum(bg + float(self.eps) * g, floor_counts * g))).astype(np.float32)

    def grad_curv_cells_fisher(self, pred, r, c, floor_counts=0.25, rows=None):
        """r as grad_curv_cells; c = the Fisher curvature w / (g max(mu, floor g)) at the cells minus that of an empty
        cell (periodic_curvature), which the caller adds on every cell: the dense Fisher curvature except that an empty
        cell's prediction counts as its background."""
        ent, nnz = self._ent(rows)
        if nnz:
            self._gcf(*ent, r, c, pred, np.float32(floor_counts), *self._args(), range=slice(nnz))

    def grad_curv_cells_counted(self, pred, r, c, floor_counts=0.25, rows=None):
        """r as grad_curv_cells; c = w / (g max(mu, floor g)) at the cells with counts (Fisher there; 0 at empty cells)."""
        ent, nnz = self._ent(rows)
        if nnz:
            self._gcn(*ent, r, c, pred, np.float32(floor_counts), *self._args(), range=slice(nnz))

    def grad_curv_cells(self, pred, r, c, floor_counts=0.25, rows=None):
        """At the subset's cells with counts: r = -(w/g) b / mu (the derivative of the deviance in the prediction
        without the constant w/g of every cell, which a caller adds as a periodic pattern), c = (w/g) b / max(mu,
        floor g)^2, the observed second derivative (zero at the empty cells; its expectation is PoissonTerm's
        w / (g mu))."""
        ent, nnz = self._ent(rows)
        if nnz:
            self._gcc(*ent, r, c, pred, np.float32(floor_counts), *self._args(), range=slice(nnz))

    def linear_constant(self, n_angles):
        """sum over the rows of n_angles fitted angles of (w/g)(bg + eps g), the constant of the empty cells' part
        (weights and gain per (eta, ring), background per line or per (eta, ring))."""
        row = self.row
        res = lambda a, p: np.resize(a.get().astype(np.float64), row) if p else np.zeros(row)
        w = res(self.w, self.pw) if self.pw else np.ones(row)
        g = res(self.g, self.pg) if self.pg else np.ones(row)
        return float(n_angles) * float((w / g * (res(self.bg, self.pbg) + float(self.eps) * g)).sum())

    def grad_curv(self, pred, r, c, floor_counts=0.25, rows=None):
        if rows is None:
            raise ValueError("SparsePoissonTerm works on compact rows only (rows=)")
        self._gc0(r, c, pred, np.float32(floor_counts), rows, *self._args())
        ent, nnz = self._ent(rows)
        if nnz:
            self._gc1(*ent, r, pred, *self._args(), range=slice(nnz))
