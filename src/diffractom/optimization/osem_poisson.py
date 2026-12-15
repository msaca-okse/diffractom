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

Memory, planned before the run allocates anything (from the free device memory, with a margin of MARGIN_GB): x and
the back-projection (coefficient-sized) on the GPU; the data arrays: b and the background (if data-shaped; 2 bytes
per point with data_storage="bfloat16") plus, for the Poisson loss with subsets, two arrays of one subset's rows
(compact=True; 1 / M of a data array each), else three full ones; and the sensitivities A_m^T(w / g) of as many
subsets as fit (store_sensitivities="auto"; the others are recomputed in every update of their subset: an extra
subset adjoint; True: all subsets, False: none). When the coefficient arrays do not fit (or one is larger than the
device's largest buffer), x stays in host memory and is streamed through the GPU batch by batch (resident="auto";
"all" / "none" force one; dense layout without TV): per subset a forward pass (x up) and an update pass (x up and
down, the subset's sensitivity recomputed per batch). Every choice gives the same iterates (bitwise, also the flat start
of a streamed run). A problem that fits neither way raises MemoryError before the run starts.
"""
import time

import numpy as np
import pyopencl.array as clarray
from pyopencl.elementwise import ElementwiseKernel

from .poisson_term import PoissonTerm
from .prox import support_mask_to_gpu
from .streaming import batch_pass, streamer_for
from ..utils.arrays import as_host, check_device, supports_streaming
from ..utils.transfer import to_device as to_dev, to_host

MARGIN_GB = 1.5   # device memory the memory plan leaves free (the operator's scratch, the driver)


class OSEMPoisson:
    """Ordered-subsets EM for the Poisson deviance (module docstring)."""

    _legacy = False      # True in the deprecated public name (diffractom.OSEMPoisson): lam per subset

    def __init__(self, operator, *, subsets=8, lam=0.0, support="fov", eps_counts=1e-3, seed=0,
                 store_sensitivities="auto", loss="poisson", huber_delta=np.inf, tv=0.0, tv_niter=20, compact=True,
                 data_storage="float32", resident="auto"):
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
        PoissonTerm). store_sensitivities ("auto", True, False) and resident ("auto": x on the GPU if it fits there,
        else streamed from host memory; "all"; "none"): memory (module docstring); the plan of the last run is in
        memory_plan."""
        if loss not in ("poisson", "least_squares", "huber"):
            raise ValueError("loss must be 'poisson', 'least_squares' or 'huber'")
        self.loss_kind = loss
        self.huber_delta = float(huber_delta) if loss == "huber" else np.inf
        self.tv = float(tv)
        self.tv_niter = int(tv_niter)
        if self.tv < 0:
            raise ValueError("tv must be >= 0")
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
        self.compact = bool(compact)
        if data_storage != "float32" and loss != "poisson":
            raise ValueError("data_storage='bfloat16' is for the Poisson loss")
        self.data_storage = data_storage
        if isinstance(store_sensitivities, str) and store_sensitivities != "auto":
            raise ValueError("store_sensitivities must be 'auto', True or False")
        self.store_sensitivities = store_sensitivities if isinstance(store_sensitivities, str) \
            else bool(store_sensitivities)
        if resident not in ("auto", "all", "none"):
            raise ValueError("resident must be 'auto', 'all' or 'none'")
        self.resident = resident
        self.memory_plan = None
        self._st = None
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

    def _compact(self, poisson):
        """Compact subset data arrays in this run (compact=True, the Poisson loss, M > 1 subsets, an operator with
        subset_data_shape)."""
        return (self.compact and poisson and self.subsets is not None and self.M > 1
                and hasattr(self.op, "subset_data_shape"))

    def plan_memory(self, x0=None, b=None, weights=None, gain=None, background=None, device=None):
        """The MemoryPlan of a run with these inputs, without allocating or running anything (diffractom.memory).
        x0: as for run (None: a NumPy start); b etc.: the run's inputs (None: b counted as a host array of the data
        shape). device: a diffractom.memory.Device or a GPU name (KNOWN_GPUS) to plan for another GPU. A plan that
        that does not fit is returned (plan.fits False, plan.problems() says why); run raises MemoryError."""
        dshape = tuple(self.op.data_shape)
        if b is None:
            b = np.broadcast_to(np.float32(0), dshape)
        from ..memory import dry
        return dry(lambda: self._plan(isinstance(x0, clarray.Array), tuple(self.op.coeff_shape), dshape,
                                      self.loss_kind == "poisson", (b, weights, gain, background), device=device,
                                      dry=True))

    def _plan(self, on_gpu, cshape, dshape, poisson, inputs, device=None, dry=False):
        """The memory plan of a run (module docstring; diffractom.memory): a MemoryPlan with the decisions
        {"streamed", "sensitivities_stored", "free_gb", "coefficient_gb"} and the buffers. Raises MemoryError when the
        problem fits neither on the GPU nor streamed. device: a diffractom.memory.Device (or GPU name) to plan for
        instead of the queue's device; dry: allocate nothing (the streamer's staging is counted, not made)."""
        from ..memory import MemoryPlan, device_for, fail, operator_bytes
        from .streaming import staging_bytes
        op, M = self.op, self.M
        gb = 1024 ** 3
        dv = device_for(self.queue, device)
        npts = int(np.prod(dshape))
        coef, data = 4 * int(np.prod(cshape)), 4 * npts
        plan = MemoryPlan("OSEM", dv, held=operator_bytes(op), margin_gb=MARGIN_GB)
        free = plan.available
        max_buf = dv.max_alloc
        # data arrays. Poisson: the inputs PoissonTerm stores (b and the background in 2 bytes per point with
        # data_storage="bfloat16", converted also when given on the GPU; float32 inputs given on the GPU are used in
        # place) and the temporaries: compact, the prediction and the ratio of one subset's rows (+ w / g of them
        # when streamed), else the prediction, the ratio and w / g. Least squares, Huber: the prediction, two IRLS
        # arrays, the data and the weights.
        data_bufs = []                               # (name, bytes)
        if poisson:
            b16 = self.data_storage == "bfloat16"
            for nm, a, half in zip(("data b", "weights", "gain", "background"), inputs, (True, False, False, True)):
                if a is None:
                    continue
                if half and b16:
                    data_bufs.append((nm + " (bfloat16)", 2 * int(np.size(a))))
                elif not isinstance(a, clarray.Array):
                    data_bufs.append((nm, 4 * int(np.size(a))))
            part = 4 * max(len(s_) for s_ in self.subsets) * (npts // dshape[0]) if self._compact(poisson) else 0
            temps = [("prediction (one subset)", part), ("EM ratio (one subset)", part)] if part else \
                [("prediction", data), ("EM ratio", data), ("weight / gain", data)]
            temps_streamed = temps + ([("weight / gain (one subset)", part)] if part else [])
            largest = max([b for _, b in data_bufs] + [part if part else data])
        else:
            data_bufs, temps = [], [("prediction", data), ("IRLS array", data), ("IRLS array", data),
                                    ("data b", data), ("weights", data)]
            temps_streamed = temps
            largest = data
        data_need = sum(b for _, b in data_bufs) + sum(b for _, b in temps)
        data_need_streamed = sum(b for _, b in data_bufs) + sum(b for _, b in temps_streamed)

        def add_data(tmp):
            for nm, b in data_bufs + tmp:
                plan.add(nm, b)
        if largest > max_buf:
            add_data(temps)
            plan.check(hint="bin the data (fewer angles, eta bins or translations), or use more angle subsets")
        # coefficient-sized arrays besides the stored sensitivities: x (unless given on the GPU), the
        # back-projection, one sensitivity (Poisson) or the ISRA denominator, and with TV x_EM, the metric, the TV
        # step's three arrays and the support mask of its value
        n_core = (0 if on_gpu else 1) + 2 + (6 if self.tv > 0 else 0)
        fits = coef <= max_buf and data_need + n_core * coef <= free
        streamable = supports_streaming(op) and self.tv == 0 and not on_gpu
        if on_gpu or self.resident == "all":
            streamed = False
        elif self.resident == "none":
            streamed = True
        else:
            streamed = not fits and streamable
        if streamed and not streamable:
            raise ValueError("resident='none' (x streamed from host memory) needs a NumPy x0, an operator with "
                             "orientation batches and the dense layout, and no TV")
        plan.update({"streamed": streamed, "sensitivities_stored": 0, "free_gb": free / gb, "coefficient_gb": coef / gb})
        if streamed:
            add_data(temps_streamed)
            batch = 4 * op.Nx * op.Ny * op.K_batch_max
            plan.add("batch arrays (back-projection, sensitivity, ones)", batch, 3)
            plan.add("streamer staging (4 slots + 8 pinned)", staging_bytes(op))
            need = data_need_streamed + 3 * batch
            stb = staging_bytes(op)
            if stb + need > free:
                raise fail(plan, f"OSEM: even with x streamed from host memory the GPU needs {need / gb:.2f} GB "
                                  f"(data-sized arrays) + {stb / gb:.2f} GB (staging), {free / gb:.2f} GB "
                                  f"free after a {MARGIN_GB} GB margin; bin the data, or build the operator with a "
                                  f"smaller max_gb (smaller orientation batches)\n{plan.table()}")
            if not dry:
                self._st = streamer_for(op)   # allocates its staging buffers (counted above)
            return plan
        add_data(temps)
        plan.add("coefficient arrays (x, back-projection, sensitivity" + (", TV" if self.tv > 0 else "") + ")",
                 coef, n_core)
        if not fits:
            hint = ("; pass a NumPy x0 to stream it from host memory" if on_gpu and supports_streaming(op)
                    and self.tv == 0 else "; with TV OSEM runs on the GPU only (SPDHG with TV streams)"
                    if self.tv > 0 else "; resident='auto' streams x from host memory" if streamable else "")
            big = (f"one coefficient array ({coef / gb:.2f} GB) is larger than the device's largest buffer "
                   f"({max_buf / gb:.2f} GB)" if coef > max_buf else
                   f"{n_core} coefficient arrays of {coef / gb:.2f} GB and {data_need / gb:.2f} GB of data arrays "
                   f"need {(n_core * coef + data_need) / gb:.2f} GB, {free / gb:.2f} GB free after a {MARGIN_GB} GB "
                   f"margin")
            raise fail(plan, f"OSEM: the arrays do not fit on the GPU: {big}{hint}\n{plan.table()}")
        if poisson and self.store_sensitivities is not False:
            spare = free - data_need - n_core * coef     # for the sensitivities beyond the one counted
            if (M - 1) * coef <= spare:
                plan["sensitivities_stored"] = M
            elif self.store_sensitivities is True:
                raise fail(plan, f"OSEM: store_sensitivities=True needs {M} sensitivity arrays of {coef / gb:.2f} GB, "
                                  f"{(spare + coef) / gb:.2f} GB free for them; store_sensitivities='auto' stores "
                                  f"those that fit and recomputes the others\n{plan.table()}")
            else:
                plan["sensitivities_stored"] = int(max(spare, 0) // coef)
            plan.add("stored subset sensitivities (beyond the one counted)", coef, max(plan["sensitivities_stored"] - 1, 0))
        return plan

    def _fwd_streamed(self, xh, out, sub):
        """out = A_sub x (sub None: all angles) with x in host memory (flat), batch by batch."""
        op, st = self.op, self._st
        kmax = op.K_batch_max
        if sub is None:
            out.fill(0.0)
        else:
            op.zero_subset_rows(out, sub)
        batch_pass(st, [(xh, st.pin_up["x"], st.xs)], [],
                   lambda ib, s, n: op._direct_batch(st.xs[s], 0, kmax, ib, out, sub))

    def _update_streamed(self, xh, sub, r, num2, back, aux, lam_m, poisson):
        """The EM (Poisson; aux: the sensitivity A_sub^T(w / g) of the batch, num2 = w / g) or ISRA (aux: the
        denominator, num2 the weighted prediction) update of x in host memory, batch by batch."""
        op, st = self.op, self._st
        kmax, pm = op.K_batch_max, np.uint64(self.pmask)

        def compute(ib, s, n):
            xs = st.xs[s]
            op._adjoint_batch(r, ib, back, 0, kmax, sub)
            op._adjoint_batch(num2, ib, aux, 0, kmax, sub)
            kern = self._update if poisson else self._isra
            kern(xs[:n], back[:n], aux[:n], self.mask, pm, lam_m)
        batch_pass(st, [(xh, st.pin_up["x"], st.xs)], [(xh, st.pin_dn["x"], st.xs)], compute)

    def run(self, x0, b, n_epochs, *, weights=None, gain=None, background=None, start_floor=0.01, verbose=0,
            diagnostics_interval=1, callback=None):
        """n_epochs passes over all subsets. x0: a pyopencl array (updated in place and returned) or a NumPy array (a
        new NumPy array is returned); shape op.coeff_shape. b, weights, gain, background: as SPDHGPoisson.run.

        start_floor: EM cannot move a zero coefficient. Every allowed coefficient (support / local mask) starts at
        least at start_floor x the median of the positive allowed ones of x0 (0 or None: x0 as given, outside the
        allowed set zeroed; the rock fits used 0.01). If x0 has no positive allowed coefficient, x starts flat at the
        value whose prediction matches the fitted data's total (background subtracted), as MLEM does.

        Diagnostics: the deviance on the fitted angles (a full forward each time) every diagnostics_interval epochs
        and at the end, in iter_stats (epoch, f, time) and final_f; diagnostics_interval=0: none (final_f None).
        callback(epoch, x, stats) after every epoch (x a host copy for a NumPy x0; with x streamed, the solver's own
        host array); a true return value stops the run. Memory: module docstring (memory_plan: the plan of this run)."""
        t0 = time.perf_counter()
        q, op = self.queue, self.op
        cshape, dshape = tuple(op.coeff_shape), tuple(op.data_shape)
        on_gpu = isinstance(x0, clarray.Array)
        poisson = self.loss_kind == "poisson"
        plan = self.memory_plan = self._plan(on_gpu, cshape, dshape, poisson, (b, weights, gain, background))
        streamed = plan["streamed"]
        if on_gpu:
            x = check_device(x0, cshape, "x0")
        elif streamed:
            x = None
        else:
            x = to_dev(q, as_host(x0, cshape, "x0"))
        fit = None
        if self.subsets is not None:
            fit = np.zeros(dshape[0], bool)
            for s in self.subsets:
                fit[np.asarray(s, np.int64)] = True
        # the weights per subset update (module docstring); the deprecated name keeps lam per subset (<= 0.3)
        lam_m = np.float32(self.lam if self._legacy else self.lam / self.M)
        # compact (Poisson with subsets): the prediction and the ratio hold the current subset's rows only
        # (operator.subset_data_shape), so these temporaries take 1 / M of a data array each
        compact = self._compact(poisson)
        # back-projection, sensitivities and the ISRA denominator: coefficient-sized, or batch-sized when streamed
        csz = (op.Nx * op.Ny * op.K_batch_max,) if streamed else cshape
        n_keep = plan["sensitivities_stored"]

        def wg_rows(m, buf):
            """w / g on the data rows of subset m (compact: computed into buf), else the full array."""
            if not compact:
                return wg
            v = sub_view(buf, m)
            pt.weight_over_gain(v, rows_d[m])
            return v

        def sensitivity(m):
            """The sensitivity of subset m: stored, or recomputed into the spare buffer."""
            if m < n_keep:
                return sens[m]
            self._adj(wg_rows(m, rbuf), sens[-1], m)
            return sens[-1]

        def subset_of(m):
            return None if self.subsets is None else m

        def views(m):
            """The prediction and the ratio of subset m's update (compact: views of its rows)."""
            return (sub_view(pbuf, m), sub_view(rbuf, m)) if compact else (pred, r)

        def em_ratio(m, pv, rv):
            if compact:
                pt.em_ratio(pv, rv, rows_d[m])
            else:
                pt.em_ratio(pv, rv)

        wg = wbuf = pbuf = rbuf = None
        if compact:
            row = int(np.prod(dshape[1:]))
            nmax = max(len(s_) for s_ in self.subsets)
            pbuf = clarray.empty(q, (nmax * row,), np.float32)
            rbuf = clarray.empty(q, (nmax * row,), np.float32)
            if streamed:      # w / g of the subset's rows during the streamed update pass (rbuf holds the ratio)
                wbuf = clarray.empty(q, (nmax * row,), np.float32)
            rows_d = [clarray.to_device(q, np.asarray(s_, np.int32)) for s_ in self.subsets]
            sub_view = lambda buf, m: buf[:len(self.subsets[m]) * row].reshape((len(self.subsets[m]),) + dshape[1:])
            pred = r = None
        else:
            pred = clarray.zeros(q, dshape, np.float32)
            r = clarray.empty(q, dshape, np.float32)
        back = clarray.empty(q, csz, np.float32)
        if poisson:
            pt = PoissonTerm(q, dshape, b, weights, gain, background, fit, self.eps_counts,
                             storage=self.data_storage)
            if not compact:
                wg = clarray.empty(q, dshape, np.float32)
                pt.weight_over_gain(wg)
            sens = [clarray.empty(q, csz, np.float32) for _ in range(n_keep if n_keep == self.M else n_keep + 1)]
            for m in range(n_keep):
                self._adj(wg_rows(m, rbuf), sens[m], m)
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
            den = clarray.empty(q, csz, np.float32)
            delta = np.float32(self.huber_delta if np.isfinite(self.huber_delta) else np.finfo(np.float32).max)

        def full_value():
            """The data term on the fitted angles at the current x (a full forward; compact: subset by subset)."""
            if compact:
                f_ = 0.0
                for m_ in range(self.M):
                    pv = sub_view(pbuf, m_)
                    if streamed:
                        self._fwd_streamed(xh, pv, m_)
                    else:
                        op.direct_cl(x, pv, subset=m_)
                    f_ += pt.deviance(pv, rows_d[m_])
                return f_
            if streamed:
                self._fwd_streamed(xh, pred, None)
            else:
                op.direct_cl(x, pred)
            return data_value(pred)

        def fitted_total():
            """The sum over the fitted data of (w / g)(b - bg) (the flat start)."""
            if compact or pt.storage != "float32":
                return pt.fitted_total()
            tot = float(clarray.dot(wg, pt.b, dtype=np.float64).get())
            if pt.pbg:
                tot -= float((wg.get().ravel().astype(np.float64)
                              * np.resize(pt.bg.get(), int(np.prod(dshape)))).sum())
            return tot

        def data_value(p_):
            if poisson:
                return pt.deviance(p_)
            return float(self._huber_value(p_, c_dev, w_dev, np.float64(self.huber_delta)).get())

        tvm = None
        if self.tv > 0:
            from .tv_metric import metric_tv_for
            tvm = metric_tv_for(self.op, cshape, self.tv / self.M, self.tv_niter)
            xem = clarray.empty(q, cshape, np.float32)
            E = clarray.empty(q, cshape, np.float32)

        # start
        n = int(np.prod(cshape))
        if streamed:
            xh = self._streamed_start(x0, cshape, start_floor, pred, None if poisson else (c_dev, w_dev),
                                      (lambda m: wg_rows(m, wbuf)) if poisson else None,
                                      fitted_total if poisson else None, sens[-1] if poisson else None)
        else:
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
                        st += float(sensitivity(m).get().ravel()[allowed].sum(dtype=np.float64))
                    tot = fitted_total()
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
                pv, rv = views(m)
                if streamed:
                    self._fwd_streamed(xh, pv, subset_of(m))
                    if poisson:
                        em_ratio(m, pv, rv)
                        self._update_streamed(xh, subset_of(m), rv, wg_rows(m, wbuf), back, sens[-1], lam_m, True)
                    else:
                        self._irls(r, r2, pred, c_dev, w_dev, delta)
                        self._update_streamed(xh, subset_of(m), r, r2, back, den, lam_m, False)
                    continue
                self._fwd(x, pv, m)
                if poisson:
                    em_ratio(m, pv, rv)
                    self._adj(rv, back, m)
                    s = sensitivity(m)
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
                    xsum = float(xh.sum(dtype=np.float64)) if streamed else \
                        float(clarray.sum(x, dtype=np.float64).get())
                    stats["obj"] = f + self.lam * xsum + (self.tv * self._tv_value(tvm, x) if tvm is not None else 0.0)
                if verbose:
                    print(f"OSEM epoch {ep + 1}: deviance {f:.6g} ({stats['time']:.1f} s)", flush=True)
            self.iter_stats.append(stats)
            if callback is not None:
                xc = xh.reshape(cshape) if streamed else x if on_gpu else to_host(x)
                if callback(ep + 1, xc, stats):
                    break
        if f is None and diagnostics_interval:
            f = full_value()
        self.final_f = f              # None with diagnostics_interval=0 (no extra full forward)
        if tvm is not None:
            tvm.free()
        if streamed:
            return xh.reshape(cshape)
        return x if on_gpu else to_host(x)

    def _streamed_start(self, x0, cshape, start_floor, pred, ls, wg_of, total, sens_b):
        """The start of a streamed run (as in run: x0 on the allowed coefficients, at least start_floor x the median
        of its positive ones, or flat) as a new flat host array. Least squares / Huber: ls = (c, w) on the GPU;
        Poisson: wg_of(m) w / g on the rows of subset m, total() the fitted total, sens_b a batch-sized buffer."""
        op, q, st = self.op, self.queue, self._st
        npix, kmax = op.Nx * op.Ny, op.K_batch_max
        xh = np.array(as_host(x0, cshape, "x0"), np.float32).reshape(-1)
        X = xh.reshape(-1, npix)
        inside = self.mask.get().astype(bool) if self.pmask else np.ones(npix, bool)
        X[:, ~inside] = 0.0
        if not start_floor:
            return xh
        pos = xh[xh > 0]
        if pos.size:
            floor = float(start_floor) * float(np.median(pos))
        elif wg_of is None:
            # flat start c = <A 1, w (b - bg)> / <A 1, w A 1>, A 1 over the allowed coefficients
            c_dev, w_dev = ls
            ones = clarray.to_device(q, np.tile(inside.astype(np.float32), kmax))
            pred.fill(0.0)
            for ib in range(len(op.batches)):
                op._direct_batch(ones, 0, kmax, ib, pred, None)
            num_ = float(clarray.dot(pred * w_dev, c_dev, dtype=np.float64).get())
            den_ = float(clarray.dot(pred * w_dev, pred, dtype=np.float64).get())
            floor = max(num_, 0.0) / den_ if den_ > 0 else 1.0
            floor = floor if floor > 0 else 1.0
            del ones
        else:
            # flat start c: c sum_j (A_fit^T(w/g))_j = sum_fitted (w/g)(b - bg). The allowed sensitivities of a subset
            # are gathered batch by batch into one host vector, in the order of the resident run, and summed as there:
            # the same float64 rounding, so the streamed start equals the resident one bitwise (per-batch partial sums
            # rounded differently). Host memory: one coefficient-sized float32 vector at most, during the start.
            n_in = int(inside.sum())
            vals = np.empty(sum(int(bt["K_batch"]) for bt in op.batches) * n_in, np.float32)
            tot_s = 0.0
            for m in range(self.M):
                sub = None if self.subsets is None else m
                wv = wg_of(m)
                o = 0
                for ib, bt in enumerate(op.batches):
                    op._adjoint_batch(wv, ib, sens_b, 0, kmax, sub)
                    nb = npix * bt["K_batch"]
                    v = sens_b[:nb].get().reshape(-1, npix)[:, inside].ravel()
                    vals[o:o + v.size] = v
                    o += v.size
                tot_s += float(vals.sum(dtype=np.float64))
            del vals
            tot = total()
            floor = max(tot, 0.0) / tot_s if tot_s > 0 else 1.0
        X[:, inside] = np.maximum(X[:, inside], floor)
        self.start_floor_used = floor
        return xh
