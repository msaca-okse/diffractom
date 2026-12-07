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
            bh = b.get() if isinstance(b, clarray.Array) else b
            self.b = clarray.to_device(q, to_bfloat16(as_host(bh, dshape, "b")))
            bgh = background.get() if isinstance(background, clarray.Array) else background
            self.bg, self.pbg = None, 0
            if bgh is not None:
                h = per_point_host(bgh, dshape, "background")
                self.bg, self.pbg = clarray.to_device(q, to_bfloat16(h)), int(h.size)
        else:
            self.b = check_device(b, dshape, "b") if isinstance(b, clarray.Array) else \
                clarray.to_device(q, as_host(b, dshape, "b"))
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
