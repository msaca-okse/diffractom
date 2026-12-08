"""The Poisson likelihood problem of FISTAPoisson / SPDHGPoisson solved with the EM algorithm (MLEM; with subsets of the
rotation angles, ordered-subsets EM, OSEM; Shepp & Vardi 1982, Hudson & Larkin 1994) (OSEMPoisson).

Model and loss as in FISTAPoisson: mu_i = (A x)_i + bg_i, data b_i with gain g_i (data units per count) and weights w_i,

    f(x) = sum_i w_i / g_i [ mu_i' - b_i + b_i log(b_i / mu_i') ],   mu_i' = max((A x)_i, 0) + bg_i + eps_counts g_i,

over x >= 0 (+ lam sum(x) with lam > 0). For the next subset m (a random permutation every epoch):

    x <- x A_m^T(w b / (g mu')) / (A_m^T(w / g) + lam)

The update is multiplicative: no step size to choose, x stays non-negative, and (without background and lam) the
total prediction on the fitted angles matches the data after every MLEM iteration. With M subsets an epoch costs about
one forward and one adjoint (as an SPDHG epoch) and advances about M times further than an MLEM iteration early on;
OSEM does not converge to the maximum-likelihood point (it cycles near it, more with more subsets), and a coefficient
that is zero stays zero (start from a positive x: start_floor).

When to use it (rock fits, DanMAX 2026): on dense problems where many orientations overlap in every column (phyllite:
micas and chlorite, local basis), SPDHG barely moved at any rho, while 10 OSEM epochs (8 subsets, 40 s) lowered the
held-out deviance 45.6 -> 41.7, more than 20 SPDHG epochs + 6 Gauss-Newton steps (42.06). Elsewhere SPDHGPoisson
remains the default. Without regularization EM (as every maximum-likelihood fit) puts material where the data barely
constrain it (basalt: into the vesicles); lam > 0 (an l1 penalty, as prox_kind="nonneg_l1" in the other solvers)
damps it. (A one-step-late TV, tried on the phyllite, did not change the held-out deviance; not included.)

Regularization: lam sum(x) + tv sum_k TV(x_k), the same objective as the other solvers. With M subsets every
subset update treats its data as 1 / M of the problem, so the weights enter per subset as lam / M and tv / M (with
lam alone per subset, as before diffractom 0.4 and still in the deprecated name OSEMPoisson, OSEM's fixed point
had M x lam). TV (Sawatzky et al. 2008, EM-TV):
after the EM step x_EM, the proximal step of tv / M TV in the EM surrogate's metric (weights (s + lam / M) / x),
solved as in optimization.tv_metric (warm-started dual, tv_niter inner iterations). The metric takes x at no less
than 1e-3 x the mean of the start, so that a coefficient the TV step has set to zero can grow again (EM alone cannot
move a zero).

Least squares and Huber (loss="least_squares" / "huber"): the multiplicative update of nonnegative least squares
(ISRA; Daube-Witherspoon & Muehllehner 1986, De Pierro 1987),

    x <- max(0, x A_m^T(om (b - bg)) / (A_m^T(om A_m x) + lam / M)),   om = w (least squares)
                                                                        or w min(1, delta / |A x + bg - b|) (Huber)

(the Huber weights om are those of iteratively reweighted least squares: the quadratic through the current residual
majorizes the Huber function). Two subset adjoints per update instead of one; no step size; the same start.

Memory: x and the back-projection (coefficient-sized, on the GPU), one sensitivity A_m^T(w / g) per subset
(store_sensitivities=True; False recomputes it in every iteration: an extra subset adjoint), and the data-sized
arrays: b and the background (if data-shaped) plus, for the Poisson loss with subsets, two arrays of one subset's rows
(compact=True; 1 / M each), else three full ones. The coefficients are not streamed: they must fit on the GPU with these arrays.
"""
import time

import numpy as np
import pyopencl.array as clarray
from pyopencl.elementwise import ElementwiseKernel

from .poisson_term import PoissonTerm
from .prox import support_mask_to_gpu
from ..utils.arrays import as_host, check_device


class OSEMPoisson:
    """Ordered-subsets EM for the Poisson deviance (module docstring)."""

    _legacy = False      # True in the deprecated public name (diffractom.OSEMPoisson): lam per subset

    def __init__(self, operator, *, subsets=8, lam=0.0, support="fov", eps_counts=1e-3, seed=0,
                 store_sensitivities=True, loss="poisson", huber_delta=np.inf, tv=0.0, tv_niter=20, compact=True,
                 data_storage="float32"):
        """subsets: the number of interleaved angle subsets, or a list of angle-index arrays (passed to
        operator.set_omega_subsets, as SPDHGPoisson's; evaluation.interleaved_subsets builds them from a held-out
        split; angles in no subset are not fitted), or None: MLEM over all angles (subset=None in the operator calls;
        any operator with direct_cl / adjoint_cl; hold data out with zero weights). lam: weight of the l1 penalty
        lam sum(x) (photons per coefficient unit, as the deviance). support: "fov", None or an (Ny, Nx) array (dense
        layout, as in the other solvers); the local-basis operator uses its own allowed coefficients
        (coefficient_mask). seed: the order of the subsets within each epoch. loss: "poisson", "least_squares" or
        "huber" (huber_delta in data units). tv, tv_niter: the TV weight (0: none; dense layout) and the inner
        iterations of its proximal step (module docstring). compact: with subsets and the Poisson loss, keep the
        prediction and the EM ratio for the current subset's rows only (1 / M of a data array each; the same
        iterates; False: full data-sized arrays, as before diffractom 0.4.1). data_storage: "float32" or "bfloat16"
        (Poisson loss: b and a data-shaped background stored in 16 bits on the GPU, half their memory; see
        PoissonTerm)."""
        if loss not in ("poisson", "least_squares", "huber"):
            raise ValueError("loss must be 'poisson', 'least_squares' or 'huber'")
        self.loss_kind = loss
        self.huber_delta = float(huber_delta) if loss == "huber" else np.inf
        self.tv = float(tv)
        self.tv_niter = int(tv_niter)
        if self.tv < 0:
            raise ValueError("tv must be >= 0")
        if self.tv > 0 and getattr(operator, "coefficient_layout", "dense") == "local":
            raise NotImplementedError("OSEM with TV needs (K, Ny, Nx) coefficient images (the dense layout)")
        self.op = operator
        self.ctx, self.queue = operator.ctx, operator.queue
        if subsets is None:
            self.subsets = None
            self.M = 1
        else:
            self.subsets = operator.set_omega_subsets(subsets)
            self.M = len(self.subsets)
        self.lam = float(lam)
        if self.lam < 0:
            raise ValueError("lam must be >= 0")
        self.eps_counts = float(eps_counts)
        self.rng = np.random.default_rng(seed)
        self.store_sensitivities = bool(store_sensitivities)
        self.compact = bool(compact)
        if data_storage != "float32" and loss != "poisson":
            raise ValueError("data_storage='bfloat16' is for the Poisson loss")
        self.data_storage = data_storage
        q = self.queue
        if getattr(operator, "coefficient_layout", "dense") == "local":
            self.mask = clarray.to_device(q, (np.asarray(operator.coefficient_mask()) > 0).astype(np.uint8))
        else:
            self.mask = support_mask_to_gpu(q, operator, support)
        self.pmask = int(self.mask.size) if self.mask is not None else 0
        if self.mask is None:
            self.mask = clarray.zeros(q, (1,), np.uint8)
        self._update = ElementwiseKernel(
            self.ctx, "float *x, const float *back, const float *sens, const unsigned char *mask, unsigned long pm, "
                      "float lam",
            "const int ok = pm ? mask[i % pm] : 1; const float s = sens[i]; "
            "x[i] = !ok ? 0.0f : (s > 0.0f ? x[i] * back[i] / (s + lam) : x[i])", "osem_update")
        # the EM (or ISRA) step into xem and the metric E = x / (den + lam) of the TV step (0: not free)
        self._em_metric = ElementwiseKernel(
            self.ctx, "float *xem, float *E, const float *x, const float *num, const float *den, "
                      "const unsigned char *mask, unsigned long pm, float lam, float xmin",
            "const int ok = pm ? mask[i % pm] : 1; const float d = den[i] + lam; const float xi = x[i]; "
            "xem[i] = !ok ? 0.0f : (d > 0.0f ? fmax(0.0f, xi * num[i] / d) : xi); "
            "E[i] = (ok && d > 0.0f) ? fmax(xi, xmin) / d : 0.0f", "osem_em_metric")
        # ISRA: x = max(0, x num / (den + lam))
        self._isra = ElementwiseKernel(
            self.ctx, "float *x, const float *num, const float *den, const unsigned char *mask, unsigned long pm, "
                      "float lam",
            "const int ok = pm ? mask[i % pm] : 1; const float d = den[i] + lam; "
            "x[i] = !ok ? 0.0f : (d > 0.0f ? fmax(0.0f, x[i] * num[i] / d) : x[i])", "osem_isra")
        # least squares / Huber weights om = w min(1, delta / |pred - c|): r1 = om c, r2 = om pred
        self._irls = ElementwiseKernel(
            self.ctx, "float *r1, float *r2, const float *pred, const float *c, const float *w, float delta",
            "const float res = fabs(pred[i] - c[i]); "
            "const float om = w[i] * ((res > delta) ? delta / res : 1.0f); r1[i] = om * c[i]; r2[i] = om * pred[i]",
            "osem_irls")
        from pyopencl.reduction import ReductionKernel
        self._huber_value = ReductionKernel(
            self.ctx, np.float64, neutral="0", reduce_expr="a+b",
            map_expr="w[i] * ((fabs((double)pred[i] - (double)c[i]) <= delta) ? "
                     "0.5 * ((double)pred[i] - (double)c[i]) * ((double)pred[i] - (double)c[i]) : "
                     "delta * (fabs((double)pred[i] - (double)c[i]) - 0.5 * delta))",
            arguments="const float *pred, const float *c, const float *w, const double delta")
        self.iter_stats = []
        self.final_f = None
        self.start_floor_used = None

    def _tv_value(self, tvm, x):
        """TV(x) over the allowed coefficients (support)."""
        ok = clarray.to_device(self.queue, np.resize(self.mask.get().astype(np.float32), int(np.prod(x.shape)))
                               .reshape(x.shape)) if self.pmask else clarray.zeros(self.queue, x.shape, np.float32) + 1
        return tvm.value(x, ok)

    def _fwd(self, x, out, m):
        if self.subsets is None:
            self.op.direct_cl(x, out)
        else:
            self.op.direct_cl(x, out, subset=m)

    def _adj(self, r, out, m):
        if self.subsets is None:
            self.op.adjoint_cl(r, out)
        else:
            self.op.adjoint_cl(r, out, subset=m)

    def run(self, x0, b, n_epochs, *, weights=None, gain=None, background=None, start_floor=0.01, verbose=0,
            diagnostics_interval=1, callback=None):
        """n_epochs passes over all subsets. x0: a pyopencl array (updated in place and returned) or a NumPy array (a
        new NumPy array is returned); shape op.coeff_shape. b, weights, gain, background: as SPDHGPoisson.run.

        start_floor: EM cannot move a zero coefficient. Every allowed coefficient (support / local mask) starts at
        least at start_floor x the median of the positive allowed ones of x0 (0 or None: x0 as given, outside the
        allowed set zeroed; the rock fits used 0.01). If x0 has no positive allowed coefficient, x starts flat at the
        value whose prediction matches the fitted data's total (background subtracted), as MLEM does.

        Diagnostics: the deviance on the fitted angles (a full forward each time) every diagnostics_interval epochs
        and at the end, in iter_stats (epoch, f, time) and final_f; diagnostics_interval=0: none (final_f None). callback(epoch, x, stats) after every epoch
        (x a host copy for a NumPy x0); a true return value stops the run."""
        t0 = time.perf_counter()
        q, op = self.queue, self.op
        cshape, dshape = tuple(op.coeff_shape), tuple(op.data_shape)
        on_gpu = isinstance(x0, clarray.Array)
        x = check_device(x0, cshape, "x0") if on_gpu else clarray.to_device(q, as_host(x0, cshape, "x0"))
        fit = None
        if self.subsets is not None:
            fit = np.zeros(dshape[0], bool)
            for s in self.subsets:
                fit[np.asarray(s, np.int64)] = True
        poisson = self.loss_kind == "poisson"
        # the weights per subset update (module docstring); the deprecated name keeps lam per subset (<= 0.3)
        lam_m = np.float32(self.lam if self._legacy else self.lam / self.M)
        # compact (Poisson with subsets): the prediction and the ratio hold the current subset's rows only
        # (operator.subset_data_shape), so these temporaries take 1 / M of a data array each
        compact = (self.compact and poisson and self.subsets is not None and self.M > 1
                   and hasattr(op, "subset_data_shape"))
        if compact:
            row = int(np.prod(dshape[1:]))
            nmax = max(len(s_) for s_ in self.subsets)
            pbuf = clarray.empty(q, (nmax * row,), np.float32)
            rbuf = clarray.empty(q, (nmax * row,), np.float32)
            rows_d = [clarray.to_device(q, np.asarray(s_, np.int32)) for s_ in self.subsets]
            sub_view = lambda buf, m: buf[:len(self.subsets[m]) * row].reshape((len(self.subsets[m]),) + dshape[1:])
            pred = r = None
        else:
            pred = clarray.zeros(q, dshape, np.float32)
            r = clarray.empty(q, dshape, np.float32)
        back = clarray.empty(q, cshape, np.float32)
        if poisson:
            pt = PoissonTerm(q, dshape, b, weights, gain, background, fit, self.eps_counts,
                             storage=self.data_storage)
            n_sens = self.M if self.store_sensitivities else 1
            sens = [clarray.empty(q, cshape, np.float32) for _ in range(n_sens)]
            if compact:
                wg = None

                def sens_of(m, out):           # A_m^T (w / g) through the compact ratio buffer
                    rv = sub_view(rbuf, m)
                    pt.weight_over_gain(rv, rows_d[m])
                    self._adj(rv, out, m)
            else:
                wg = clarray.empty(q, dshape, np.float32)
                pt.weight_over_gain(wg)

                def sens_of(m, out):
                    self._adj(wg, out, m)
            if self.store_sensitivities:
                for m in range(self.M):
                    sens_of(m, sens[m])
        else:  # least squares / Huber: c = b - bg, data-shaped weights (0 on the angles not fitted)
            from ..optimization.losses import _broadcast
            bh = np.asarray(b.get() if isinstance(b, clarray.Array) else b, np.float32).reshape(dshape)
            ch = bh - (_broadcast(np.asarray(background.get() if hasattr(background, "get") else background,
                                             np.float32), dshape, "background") if background is not None else 0.0)
            wh = (np.ones(dshape, np.float32) if weights is None else
                  np.array(_broadcast(np.asarray(weights.get() if hasattr(weights, "get") else weights, np.float32),
                                      dshape, "weights"), np.float32))
            if fit is not None:
                wh = wh * fit.reshape((-1,) + (1,) * (len(dshape) - 1))
            c_dev = clarray.to_device(q, np.ascontiguousarray(ch, np.float32))
            w_dev = clarray.to_device(q, np.ascontiguousarray(wh, np.float32))
            r2 = clarray.empty(q, dshape, np.float32)
            den = clarray.empty(q, cshape, np.float32)
            delta = np.float32(self.huber_delta if np.isfinite(self.huber_delta) else np.finfo(np.float32).max)

        def full_value():
            """The data term on the fitted angles at the current x (a full forward; compact: subset by subset)."""
            if compact:
                f_ = 0.0
                for m_ in range(self.M):
                    pv = sub_view(pbuf, m_)
                    op.direct_cl(x, pv, subset=m_)
                    f_ += pt.deviance(pv, rows_d[m_])
                return f_
            op.direct_cl(x, pred)
            return data_value(pred)

        def data_value(p_):
            if poisson:
                return pt.deviance(p_)
            return float(self._huber_value(p_, c_dev, w_dev, np.float64(self.huber_delta)).get())

        tvm = None
        if self.tv > 0:
            from .tv_metric import MetricTV
            tvm = MetricTV(q, cshape, self.tv / self.M, self.tv_niter)
            xem = clarray.empty(q, cshape, np.float32)
            E = clarray.empty(q, cshape, np.float32)

        # start
        n = int(np.prod(cshape))
        xh = x.get().ravel()
        allowed = np.resize(self.mask.get().astype(bool), n) if self.pmask else np.ones(n, bool)
        xh = np.where(allowed, xh, 0.0)
        if start_floor:
            pos = xh[xh > 0]
            if pos.size:
                floor = float(start_floor) * float(np.median(pos))
            elif not poisson:
                # flat start c minimizing the weighted misfit of c A 1: c = <A 1, w (b - bg)> / <A 1, w A 1>
                ones = clarray.to_device(q, allowed.astype(np.float32).reshape(cshape))
                op.direct_cl(ones, pred)
                num_ = float(clarray.dot(pred * w_dev, c_dev, dtype=np.float64).get())
                den_ = float(clarray.dot(pred * w_dev, pred, dtype=np.float64).get())
                floor = max(num_, 0.0) / den_ if den_ > 0 else 1.0
                floor = floor if floor > 0 else 1.0
            else:
                # flat start c: c sum_j (A_fit^T(w/g))_j = sum_fitted (w/g)(b - bg), the sum over the allowed j
                st = 0.0
                for m in range(self.M):
                    if not self.store_sensitivities:
                        sens_of(m, sens[0])
                    st += float(sens[m if self.store_sensitivities else 0].get().ravel()[allowed].sum(dtype=np.float64))
                if compact or pt.storage != "float32":
                    tot = pt.fitted_total()
                else:
                    tot = float(clarray.dot(wg, pt.b, dtype=np.float64).get())
                    if pt.pbg:
                        tot -= float((wg.get().ravel().astype(np.float64)
                                      * np.resize(pt.bg.get(), int(np.prod(dshape)))).sum())
                floor = max(tot, 0.0) / st if st > 0 else 1.0
            xh = np.where(allowed, np.maximum(xh, floor), 0.0)
            self.start_floor_used = floor
        x.set(xh.astype(np.float32).reshape(cshape))
        xmin = np.float32(1e-3 * float(xh[allowed].mean()) if allowed.any() else 0.0)

        self.iter_stats = []
        f = None
        for ep in range(int(n_epochs)):
            order = self.rng.permutation(self.M) if self.M > 1 else [0]
            for m in order:
                m = int(m)
                if compact:
                    pv, rv = sub_view(pbuf, m), sub_view(rbuf, m)
                    self._fwd(x, pv, m)
                    pt.em_ratio(pv, rv, rows_d[m])
                    self._adj(rv, back, m)
                else:
                    self._fwd(x, pred, m)
                if poisson:
                    if not compact:
                        pt.em_ratio(pred, r)
                        self._adj(r, back, m)
                    if self.store_sensitivities:
                        s = sens[m]
                    else:
                        sens_of(m, sens[0])
                        s = sens[0]
                else:
                    self._irls(r, r2, pred, c_dev, w_dev, delta)
                    self._adj(r, back, m)
                    self._adj(r2, den, m)
                    s = den
                if tvm is None and poisson:
                    self._update(x, back, s, self.mask, np.uint64(self.pmask), lam_m)
                elif tvm is None:
                    self._isra(x, back, s, self.mask, np.uint64(self.pmask), lam_m)
                else:  # EM-TV: the EM (ISRA) step, then the TV step in its metric
                    self._em_metric(xem, E, x, back, s, self.mask, np.uint64(self.pmask), lam_m, xmin)
                    tvm.prox(x, xem, None, E, keep=True)
            stats = {"epoch": ep + 1, "time": time.perf_counter() - t0}
            f = None
            if diagnostics_interval and ((ep + 1) % int(diagnostics_interval) == 0 or ep + 1 == int(n_epochs)):
                f = full_value()
                stats["f"] = f
                if self.lam or tvm is not None:
                    stats["obj"] = f + self.lam * float(clarray.sum(x, dtype=np.float64).get()) + (
                        self.tv * self._tv_value(tvm, x) if tvm is not None else 0.0)
                if verbose:
                    print(f"OSEM epoch {ep + 1}: deviance {f:.6g} ({stats['time']:.1f} s)", flush=True)
            self.iter_stats.append(stats)
            if callback is not None and callback(ep + 1, x if on_gpu else x.get(), stats):
                break
        if f is None and diagnostics_interval:
            f = full_value()
        self.final_f = f              # None with diagnostics_interval=0 (no extra full forward)
        if tvm is not None:
            tvm.free()
        return x if on_gpu else x.get()
