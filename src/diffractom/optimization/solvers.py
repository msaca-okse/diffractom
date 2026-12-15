"""Solvers: an algorithm, given an operator, a loss and optional regularizers.

Example::

    solver = SPDHG(op, Poisson(b, gain=g, weights=w))           # build
    x = solver.run(30)                                           # 30 epochs from zero; x: (K, Ny, Nx) coefficients
    held_out = solver.loss(op.direct(x), rows=held)              # score

The coefficients are non-negative and zero outside `support` ("fov": the disk seen at every angle; None: no
constraint; or an (Ny, Nx) bool array). Step sizes are set automatically ("auto"); solver.describe() says what runs
and with which steps. Advanced options of the algorithms go through ``**options`` (see each class).

Every solver takes every loss (Poisson; Huber, with least squares as LeastSquares = Huber with delta = inf) and the
regularizers L1 and TV, alone or together; all minimize the same objective (loss + L1 + TV, x >= 0 on the support).
TreeTV (experimental, with the local basis) is available with SPDHG only. Steps and cost::

    algorithm  steps                                              per iteration
    FISTA      Huber: 1 / L, L = 1.1 x ||A||^2 x max(w) (power      one forward, one adjoint (TV: its prox, inner
               iteration); Poisson: diagonal (SQS) metric with      iterations on the coefficients)
               backtracking
    PDHG       diagonal preconditioning, rho = sigma / tau           one forward, one adjoint
    SPDHG      as PDHG, over angle subsets (held-out angles in       an epoch: about one forward and one adjoint
               no subset)
    OSEM       multiplicative updates (EM for Poisson, ISRA for      an epoch: one forward and one adjoint (Huber:
               Huber), no step size                                 two adjoints)

Coefficients x0 (or the returned x): a NumPy array (streamed from host memory through the GPU for operators with
orientation batches: build the operator with reserve_coefficient_arrays=0) or a pyopencl array (everything on the GPU).
With TV, FISTA and PDHG cannot stream: a NumPy x0 is copied to the GPU and the result returned as a NumPy array (OSEM
always works on the GPU; SPDHG streams with TV).

The algorithms are the engines FISTAHuber, FISTAPoisson, PDHGPoisson, SPDHGPoisson and OSEMPoisson. FISTA with TV uses
the exact proximal step of the TV weight (FISTAHuber's prox_kind "tv_metric"); the deprecated FISTAHuber with
prox_kind "nonneg_tv" kept the step of diffractom <= 0.3, whose TV weight was lam x L (FISTAHuber(lam=c) matches
FISTA(TV(c * L)) approximately).
"""
from __future__ import annotations

import numpy as np

from .losses import Huber, LeastSquares, Loss, Poisson
from .regularizers import L1, TV, TreeTV, as_list
from ..utils.transfer import to_device, to_host


def _zeros(op):
    return np.zeros(op.coeff_shape, np.float32)


def _weights(regs, algorithm, tree=False):
    """The L1 weight, the TV weight and the TreeTV regularizer (or None) of a list of regularizers."""
    kinds = {type(r): r for r in regs}
    if TreeTV in kinds and not tree:
        raise NotImplementedError(f"{algorithm} does not support TreeTV (experimental, with the local basis: SPDHG "
                                  f"only)")
    if TV in kinds and TreeTV in kinds:
        raise NotImplementedError("TV and TreeTV together are not available")
    l1 = kinds[L1].weight if L1 in kinds else 0.0
    tv = kinds[TV].weight if TV in kinds else 0.0
    return l1, tv, kinds.get(TreeTV)


def _check_loss(loss, algorithm):
    if not isinstance(loss, Loss):
        raise TypeError(f"{algorithm}: the loss must be Poisson, Huber or LeastSquares, not {type(loss).__name__}")
    from .sparse_counts import SparseCounts
    if not isinstance(loss, Poisson) and isinstance(getattr(loss, "b", None), SparseCounts):
        import warnings
        warnings.warn(f"{algorithm} with {type(loss).__name__}: least squares and Huber need the residual at every cell, "
                      "so SparseCounts are expanded to a dense array (only the Poisson loss runs on the counted cells)",
                      stacklevel=3)


def _loss_kind(loss):
    """The engines' name of the loss: "poisson", "least_squares" or "huber"."""
    if isinstance(loss, Poisson):
        return "poisson"
    return "least_squares" if not np.isfinite(loss.huber_delta) else "huber"


def _on_gpu(op, x0, run):
    """run(x) with x on the GPU: a NumPy x0 is uploaded and the result returned as NumPy (x0 unchanged)."""
    import pyopencl.array as clarray
    if isinstance(x0, clarray.Array):
        return run(x0)
    xd = to_device(op.queue, np.ascontiguousarray(x0, np.float32).reshape(op.coeff_shape))
    x = run(xd)
    return to_host(x) if isinstance(x, clarray.Array) else x


class _Solver:
    algorithm = ""
    _diag_default = "at the end"      # diagnostics_interval=None without verbose

    def __init__(self, operator, loss, regularizer=None, *, support="fov"):
        self.op = operator
        self.loss = loss
        self.regularizers = as_list(regularizer)
        self.support = support
        self.engine = None
        self._options = {}          # the engine options as given (resolved())
        self._run = {}              # the options of the last run (resolved())

    def __getattr__(self, name):
        """Results of the last run come from the engine: iter_stats (per iteration: objective "f", time, ...),
        final_stats, rho_used, ..."""
        engine = self.__dict__.get("engine")
        if engine is None or name.startswith("_"):
            raise AttributeError(name)
        return getattr(engine, name)

    def plan_memory(self, x0=None, device=None, **inputs):
        """The GPU memory plan of the next run (diffractom.memory.MemoryPlan), without allocating or running anything:
        the named buffers, the totals, and whether they fit the device (the queue's own, or `device`: a
        diffractom.memory.Device or a GPU name such as "L40S", "V100-16"). print(plan) gives a table; plan.fits and
        plan.problems() say whether and why not. Solvers without a memory plan raise NotImplementedError."""
        f = getattr(self.engine, "plan_memory", None)
        if f is None:
            raise NotImplementedError(f"{type(self.engine).__name__} has no memory plan yet")
        loss = self.loss
        kw = dict(b=loss.b, weights=self._plan_weights(), gain=getattr(loss, "gain", None),
                  background=getattr(loss, "background", None))
        kw.update(inputs)
        return f(x0, device=device, **kw)

    def _plan_weights(self):
        return self.loss.weights

    def describe(self):
        regs = ", ".join(repr(r) for r in self.regularizers) or "none"
        sup = self.support if isinstance(self.support, str) or self.support is None else "mask"
        return (f"{self.algorithm}: {type(self.loss).__name__} loss, regularizers {regs}, x >= 0 on support {sup}; "
                f"{self._steps()}; engine {type(self.engine).__name__}")

    def _steps(self):
        return ""

    def resolved(self):
        """What the solver's "auto" (and memory-derived) options resolved to: {option: {"requested", "used",
        "reason", "affects_results"}}, and "replay": the keyword arguments that give the same result-affecting values
        on any machine. Values computed in run() (rho, the memory plan) appear after the first run. The operator's
        choices: op.resolved(); both with the versions: diffractom.provenance(op, solver)."""
        from ..utils.provenance import entry
        out = self._resolved(entry)
        out["replay"] = self._replay()
        return out

    def _resolved(self, entry):
        return {}

    def _replay(self):
        return {}

    def _rho_entry(self, entry):
        req = self._rho_requested
        used = getattr(self.engine, "rho_used", None)
        if isinstance(req, str):
            why = ("auto: 3e4 / mean(b)^2 over the counted data" if isinstance(self.loss, Poisson) else
                   "auto: 1e-4 x (the mean over the counted data of w (A 1))^2")
        else:
            why = "given"
        return entry(req, used, why + ("" if used is not None else "; computed at the first run"), True)

    def _subset_entries(self, entry, mlem=False):
        req = self._subsets_requested
        req = req if req is None or isinstance(req, (int, np.integer)) else f"{len(req)} lists of angles"
        out = {"subsets": entry(req, None if mlem else self.engine.M, "MLEM over the fitted angles" if mlem else
                                "interleaved angle subsets of the loss's fitted rows", True),
               "seed": entry(self._options.get("seed"), self._options.get("seed", 0),
                             "default 0: the order of the subsets in each epoch", True)}
        di = self._run.get("diagnostics_interval")
        if self._run:
            used = di if di is not None else ("every epoch" if self._run.get("verbose") else self._diag_default)
            out["diagnostics_interval"] = entry(di, used, "the objective (a full forward) at these epochs; the "
                                                "iterates do not depend on it", False)
        return out

    def __repr__(self):
        return self.describe()


class FISTA(_Solver):
    """FISTA (accelerated proximal gradient) for any loss with L1 and / or TV.

    L : "auto" (1.1 x ||A||^2 x max(w), power iteration from a random start), "bound" (an upper bound of ||A||^2 x
        max(w), guaranteed for the non-negative native projector: power steps from the all-ones vector,
        operators.power.lipschitz_bound) or the Lipschitz constant of the gradient (LeastSquares, Huber; or give the
        step tau = 1 / L as an option); the Poisson loss uses a diagonal majorizer instead (no L).
    power_iterations : the power iterations of L = "auto" (default 6) or "bound" (default 2); each costs a forward
        and an adjoint pass, about a FISTA iteration.
    options : passed to the engine: FISTAHuber (tv_niter, fused, stream_threads, fuse_next_forward) or FISTAPoisson
        (floor_counts, refresh, refresh_on_failure, max_backtracks, start, n_start, tv_niter). tv_niter: inner
        iterations of the TV prox (warm-started; default 50 for Huber, 20 for Poisson).

    run(n_iter, x0=None) -> x
    """
    algorithm = "FISTA"

    def __init__(self, operator, loss, regularizer=None, *, support="fov", L="auto", power_iterations=None, **options):
        super().__init__(operator, loss, regularizer, support=support)
        _check_loss(loss, "FISTA")
        if isinstance(L, str) and L not in ("auto", "bound"):
            raise ValueError(f"L must be 'auto', 'bound' or a number, not {L!r}")
        self._L_requested = L
        self._options = dict(options)
        self.power_iterations = power_iterations
        l1, tv, _ = _weights(self.regularizers, "FISTA")
        self._tv = tv
        from .sparse_counts import SparseCounts
        if isinstance(getattr(loss, "b", None), SparseCounts):
            import warnings
            warnings.warn("FISTA has no sparse path (its step metric needs the curvature at every cell): the counts "
                          f"are expanded to a dense {loss.b.shape} array ({4 * np.prod(loss.b.shape) / 1024**3:.2f} GB "
                          "float32 per data-sized array). OSEM, SPDHG and PDHG work on the counted cells.",
                          stacklevel=2)
        if isinstance(loss, Poisson):
            from .fista_poisson import FISTAPoisson
            self.engine = FISTAPoisson(operator, prox_kind="nonneg_l1" if l1 else "nonneg", lam=l1, support=support,
                                       eps_counts=loss.eps_counts, tv=tv, **options)
            self.L = None
        else:
            from .fista_huber import FISTAHuber
            if tv:
                prox_kind, lam, extra = "tv_metric", tv, {"l1": l1}
            else:
                prox_kind, lam, extra = ("nonneg_l1" if l1 else "nonneg"), l1, {}
            auto = isinstance(L, str)
            if auto and options.get("tau") is not None:
                self.L = None                       # a given step tau (= 1 / L)
            else:
                self.L = self._lipschitz(L) if auto else float(L)
            self.engine = FISTAHuber(operator, prox_kind=prox_kind, lam=lam, L=self.L, huber_delta=loss.huber_delta,
                                     support=support, **extra, **options)

    def _lipschitz(self, kind="auto"):
        from ..utils.arrays import supports_streaming
        margin = 1.1
        n = self.power_iterations
        if kind == "bound":
            from ..operators.power import lipschitz_bound
            norm2, margin = lipschitz_bound(self.op, iterations=2 if n is None else int(n)), 1.0
        elif supports_streaming(self.op):
            from .streaming import estimate_L_power_streamed
            norm2 = estimate_L_power_streamed(self.op, niter=6 if n is None else int(n), seed=0, verbose=0)
        else:
            from ..operators.power import estimate_L_power
            norm2 = estimate_L_power(self.op, niter=6 if n is None else int(n), seed=0)
        w = self.loss.weights
        wmax = 1.0 if w is None else float(np.max(w.get() if hasattr(w, "get") else w))
        return margin * norm2 * max(wmax, 0.0)

    def _steps(self):
        if isinstance(self.loss, Poisson):
            return "diagonal majorizer metric, backtracking"
        return f"step 1/L, L = {self.L:.4g}" if self.L is not None else f"step tau = {self.engine.tau:.4g}"

    def _resolved(self, entry):
        req = self._L_requested
        if isinstance(self.loss, Poisson):
            return {"L": entry(req, None, "Poisson loss: a diagonal majorizer with backtracking, no L", False)}
        if self.L is None:
            return {"L": entry(req, None, f"step tau = {self.engine.tau:.6g} given", True)}
        n = self.power_iterations
        how = {"auto": f"auto: 1.1 x ||A||^2 x max(w), {6 if n is None else n} power iterations from a random start "
                       "(seed 0)",
               "bound": f"bound: an upper bound of ||A||^2 x max(w), {2 if n is None else n} power steps from the "
                        "all-ones vector"}.get(req, "given") if isinstance(req, str) else "given"
        return {"L": entry(req, self.L, how, True)}

    def _replay(self):
        return {} if self.L is None else {"L": float(self.L)}

    def run(self, n_iter, x0=None, **run_options):
        """n_iter iterations from x0 (default zeros); returns x. run_options: verbose, diagnostics_interval (and for
        the Poisson loss state, callback)."""
        x0 = _zeros(self.op) if x0 is None else x0
        w = self.loss.solver_weights()
        if isinstance(self.loss, Poisson):
            def run(x):
                return self.engine.run(x, self.loss.b, n_iter, weights=w, gain=self.loss.gain,
                                       background=self.loss.background, **run_options)
            return _on_gpu(self.op, x0, run) if self._tv else run(x0)
        import pyopencl.array as clarray
        if not self.engine.fused and not isinstance(x0, clarray.Array):
            # TV (or fused=False) cannot stream the coefficients: run on the GPU, NumPy in and out (x0 unchanged)
            xd = to_device(self.op.queue, np.ascontiguousarray(x0, np.float32).reshape(self.op.coeff_shape))
            x = self.engine.run(xd, self.loss.b, n_iter, weights=w, **run_options)
            return to_host(x) if isinstance(x, clarray.Array) else x
        return self.engine.run(x0, self.loss.b, n_iter, weights=w, **run_options)


class PDHG(_Solver):
    """Primal-dual hybrid gradient (Chambolle-Pock, diagonal preconditioning) for any loss with L1 and / or TV (a second
    dual block). No step size to choose and no power iteration.

    rho : "auto" or sigma / tau. Poisson: 3e4 / mean(b)^2 (the mean over the counted data); Huber and least squares:
        1e-4 x (the mean over the counted data of w (A 1))^2.

    run(n_iter, x0=None) -> x
    """
    algorithm = "PDHG"

    def __init__(self, operator, loss, regularizer=None, *, support="fov", rho="auto"):
        super().__init__(operator, loss, regularizer, support=support)
        _check_loss(loss, "PDHG")
        self._rho_requested = rho
        l1, tv, _ = _weights(self.regularizers, "PDHG")
        self._tv = tv
        prox_kind = "nonneg_l1" if l1 else "nonneg"
        from .pdhg_poisson import PDHGPoisson
        from .sparse_counts import SparseCounts
        if isinstance(loss, Poisson) and isinstance(loss.b, SparseCounts):
            # counts stored sparsely: PDHG = SPDHG with one subset (all fitted angles), on the cells with counts
            from .spdhg_sparse import SparseSPDHG
            rows = loss.fitted_rows() if loss.rows is not None else np.arange(int(operator.N_Omega))
            self.engine = SparseSPDHG(operator, subsets=[np.asarray(rows)], lam=l1, support=support,
                                      eps_counts=loss.eps_counts, rho=rho, tv=tv)
            return
        if isinstance(loss, Poisson):
            self.engine = PDHGPoisson(operator, prox_kind=prox_kind, lam=l1, support=support,
                                      eps_counts=loss.eps_counts, rho=rho, tv=tv)
        else:
            self.engine = PDHGPoisson(operator, prox_kind=prox_kind, lam=l1, support=support, rho=rho,
                                      loss=_loss_kind(loss), huber_delta=loss.huber_delta, tv=tv)

    @property
    def rho(self):
        return getattr(self.engine, "rho_used", self.engine.rho)

    def _steps(self):
        return f"rho = {self.rho}" if isinstance(self.rho, str) else f"rho = {self.rho:.4g}"

    def _resolved(self, entry):
        return {"rho": self._rho_entry(entry)}

    def _replay(self):
        rho = getattr(self.engine, "rho_used", None)
        return {} if rho is None else {"rho": float(rho)}

    def run(self, n_iter, x0=None, **run_options):
        """n_iter iterations from x0 (default zeros); returns x. run_options: verbose, diagnostics_interval, callback,
        state."""
        x0 = _zeros(self.op) if x0 is None else x0
        if type(self.engine).__name__ == "SparseSPDHG":
            return self.engine.run(x0, self.loss.b, n_iter, weights=self.loss.weights, gain=self.loss.gain,
                                   background=self.loss.background, verbose=run_options.get("verbose", 0),
                                   callback=run_options.get("callback"))

        def run(x):
            return self.engine.run(x, self.loss.b, n_iter, weights=self.loss.solver_weights(),
                                   gain=getattr(self.loss, "gain", None),
                                   background=getattr(self.loss, "background", None), **run_options)
        return _on_gpu(self.op, x0, run) if self._tv else run(x0)


def _subsets(loss, subsets):
    from ..evaluation import interleaved_subsets
    if loss.rows is None or subsets is None:
        return subsets
    if isinstance(subsets, (int, np.integer)):
        return interleaved_subsets(loss.fitted_rows(), int(subsets))
    raise ValueError("give the fitted angles either as the loss's rows (with subsets = a number) or as subsets "
                     "(lists of angle indices), not both")


class SPDHG(_Solver):
    """Stochastic PDHG over interleaved subsets of the rotation angles for any loss with L1 and / or TV (or TreeTV,
    experimental, with the local basis). An epoch costs about one forward and one adjoint.

    subsets : the number of interleaved angle subsets (of the loss's fitted rows), or a list of angle-index arrays.
    rho : "auto" (as PDHG's) or sigma / tau.
    options : passed to SPDHGPoisson (seed, resident, tv_prob).
    Poisson loss with b given as SparseCounts: SparseSPDHG on the cells with counts (L1 and / or TV; no TreeTV).

    run(n_epochs, x0=None) -> x
    """
    algorithm = "SPDHG"

    def __init__(self, operator, loss, regularizer=None, *, subsets=8, support="fov", rho="auto", **options):
        super().__init__(operator, loss, regularizer, support=support)
        _check_loss(loss, "SPDHG")
        self._rho_requested, self._subsets_requested, self._options = rho, subsets, dict(options)
        l1, tv, tree = _weights(self.regularizers, "SPDHG", tree=True)
        if tree is not None:
            tv = tree.weight
        from .sparse_counts import SparseCounts
        if isinstance(loss, Poisson) and isinstance(loss.b, SparseCounts):
            # counts stored sparsely: the SPDHG on the cells with counts (optimization.spdhg_sparse)
            if tree is not None:
                raise NotImplementedError("SPDHG with sparse counts (SparseCounts): TreeTV is not available; use TV")
            from .spdhg_sparse import SparseSPDHG
            opts = {k: v for k, v in options.items() if k in ("seed", "cells")}
            self.engine = SparseSPDHG(operator, subsets=_subsets(loss, subsets), lam=l1, support=support,
                                      eps_counts=loss.eps_counts, rho=rho, tv=tv, **opts)
            return
        from .spdhg_poisson import SPDHGPoisson
        extra = {"eps_counts": loss.eps_counts} if isinstance(loss, Poisson) else \
            {"loss": _loss_kind(loss), "huber_delta": loss.huber_delta}
        self.engine = SPDHGPoisson(operator, subsets=_subsets(loss, subsets),
                                   prox_kind="nonneg_l1" if l1 else "nonneg", lam=l1, support=support,
                                   rho=rho, tv=tv, tv_tree=tree.tree if tree is not None else None, **extra, **options)

    @property
    def rho(self):
        return getattr(self.engine, "rho_used", self.engine.rho)

    def _steps(self):
        r = self.rho
        return f"{self.engine.M} angle subsets, rho = {r}" if isinstance(r, str) else \
            f"{self.engine.M} angle subsets, rho = {r:.4g}"

    def _resolved(self, entry):
        e = self.engine
        out = {"rho": self._rho_entry(entry), **self._subset_entries(entry)}
        if e.tv > 0:
            out["tv_prob"] = entry(self._options.get("tv_prob"), e.tv_prob, "default 1 / (subsets + 1): the share "
                                   "of the TV block's steps", True)
        res = self._options.get("resident", "auto")
        out["resident"] = entry(res if isinstance(res, str) else list(res), getattr(e, "resident_used", None),
                                "auto: as many of the coefficient arrays (x, z, T) on the GPU as fit in the free device "
                                "memory, the others streamed through host memory (None: before the first run); "
                                "memory only, the same iterates", False)
        return out

    def _replay(self):
        rho = getattr(self.engine, "rho_used", None)
        return {} if rho is None else {"rho": float(rho)}

    def run(self, n_epochs, x0=None, **run_options):
        """n_epochs passes over all subsets from x0 (default zeros); returns x. run_options: verbose,
        diagnostics_interval, callback, state."""
        x0 = _zeros(self.op) if x0 is None else x0
        self._run = {"n_epochs": n_epochs, "verbose": run_options.get("verbose", 0),
                     "diagnostics_interval": run_options.get("diagnostics_interval")}
        if type(self.engine).__name__ == "SparseSPDHG":
            return self.engine.run(x0, self.loss.b, n_epochs, weights=self.loss.weights, gain=self.loss.gain,
                                   background=self.loss.background, verbose=run_options.get("verbose", 0),
                                   callback=run_options.get("callback"))
        return self.engine.run(x0, self.loss.b, n_epochs, weights=self.loss.weights,
                               gain=getattr(self.loss, "gain", None),
                               background=getattr(self.loss, "background", None), **run_options)


class OSEM(_Solver):
    """Ordered-subsets EM (MLEM with subsets=None) for any loss with L1 and / or TV: multiplicative updates (EM for
    the Poisson loss, ISRA for Huber and least squares), no step size, x stays non-negative. TV: the EM-TV step
    (optimization.osem_poisson). The weights enter per subset as weight / M (the same objective as the other
    solvers).

    subsets : the number of interleaved angle subsets (of the loss's fitted rows; default 2, 8 before 2026-12-11), a
        list of angle-index arrays, or None (MLEM over the fitted angles). On five ID11 datasets 2 subsets reached a
        lower held-out deviance than 8 at the same epochs (alumina 109.2 vs 114.6); the per-subset arrays are 4x
        larger (alumina 0.5 x 0.25 deg: peak GPU 26.7 vs 24.8 GB in a full refinement).
    options : passed to OSEMPoisson
        (seed, store_sensitivities, resident, tv_niter, compact, data_storage). Memory is planned before the run:
        the subset sensitivities that fit are stored, x is streamed from host memory when it does not fit on the GPU
        (see optimization.osem_poisson).
    Poisson loss with b given as SparseCounts (optimization.sparse_counts): EM on the cells with counts only
    (SparseOSEM; L1 and / or TV): the data stay sparse on the GPU, for binnings whose dense arrays do not fit.
    Measured on ID11 ring data (2026-12-11): at equal epochs OSEM reached 15-26 % lower held-out deviance than SPDHG,
    and M = 1-2 subsets beat M = 8.

    run(n_epochs, x0=None, start_floor=0.01) -> x
    """
    algorithm = "OSEM"
    _diag_default = "none (final_f computed on access)"

    def __init__(self, operator, loss, regularizer=None, *, subsets=2, support="fov", **options):
        super().__init__(operator, loss, regularizer, support=support)
        _check_loss(loss, "OSEM")
        self._subsets_requested, self._options = subsets, dict(options)
        l1, tv, _ = _weights(self.regularizers, "OSEM")
        from .osem_poisson import OSEMPoisson
        self._mlem = subsets is None
        from .sparse_counts import SparseCounts
        if isinstance(loss, Poisson) and isinstance(loss.b, SparseCounts):
            # counts stored sparsely: EM on the cells with counts (optimization.spdhg_sparse.SparseOSEM); MLEM =
            # one subset of the fitted angles
            from .spdhg_sparse import SparseOSEM
            subs = _subsets(loss, subsets) if subsets is not None else \
                [loss.fitted_rows() if loss.rows is not None else np.arange(operator.N_Omega)]
            opts = {k: v for k, v in options.items() if k in ("seed", "cells", "tv_niter")}
            self.engine = SparseOSEM(operator, subsets=subs, lam=l1, support=support, eps_counts=loss.eps_counts,
                                     tv=tv, **opts)
            return
        extra = {"eps_counts": loss.eps_counts} if isinstance(loss, Poisson) else \
            {"loss": _loss_kind(loss), "huber_delta": loss.huber_delta}
        self.engine = OSEMPoisson(operator, subsets=_subsets(loss, subsets), lam=l1, support=support, tv=tv,
                                  **extra, **options)

    def _plan_weights(self):
        return self.loss.solver_weights() if self._mlem else self.loss.weights

    def _steps(self):
        return "MLEM (all fitted angles)" if self._mlem else f"{self.engine.M} angle subsets"

    def _resolved(self, entry):
        e, plan = self.engine, self.engine.memory_plan or {}
        out = self._subset_entries(entry, mlem=self._mlem)
        out["compact"] = entry(self._options.get("compact"), e.compact, "default True: the prediction and the EM ratio "
                               "of the current subset's rows only (Poisson loss with subsets); the same iterates", False)
        out["data_storage"] = entry(self._options.get("data_storage"), e.data_storage, "default float32; bfloat16 "
                                    "stores the data (and a data-shaped background) rounded to 16 bits",
                                    e.data_storage != "float32")
        out["store_sensitivities"] = entry(
            self._options.get("store_sensitivities", "auto"), plan.get("sensitivities_stored"),
            "auto: the subset sensitivities that fit in the free device memory, the others recomputed (None: before "
            "the first run); memory only, the same iterates", False)
        streamed = plan.get("streamed")
        out["resident"] = entry(
            self._options.get("resident", "auto"), None if streamed is None else ("none" if streamed else "all"),
            "auto: x on the GPU if it fits, else streamed from host memory (None: before the first run); memory only, "
            "the same iterates (bitwise)", False)
        return out

    def run(self, n_epochs, x0=None, **run_options):
        """n_epochs passes over all subsets from x0 (default zeros: every allowed coefficient starts at start_floor
        (default 0.01) x the uniform level, EM cannot move a zero); returns x. run_options: start_floor, verbose,
        diagnostics_interval (default None: the deviance every epoch when verbose, otherwise none; each costs a full
        forward), callback.
        final_f: the deviance of the returned x, computed on first access (a full forward) unless diagnostics gave it."""
        x0 = _zeros(self.op) if x0 is None else x0
        w = self.loss.solver_weights() if self._mlem else self.loss.weights
        self._run = {"n_epochs": n_epochs, "verbose": run_options.get("verbose", 0),
                     "diagnostics_interval": run_options.get("diagnostics_interval")}
        if type(self.engine).__name__ == "SparseOSEM":
            self._x_last = self.engine.run(x0, self.loss.b, n_epochs, weights=self.loss.weights, gain=self.loss.gain,
                                           background=self.loss.background,
                                           start_floor=run_options.get("start_floor", 0.01),
                                           verbose=run_options.get("verbose", 0), callback=run_options.get("callback"))
            return self._x_last
        if run_options.get("diagnostics_interval") is None:          # as SPDHG: per epoch only when verbose
            run_options["diagnostics_interval"] = 1 if run_options.get("verbose") else 0
        self._x_last = self.engine.run(x0, self.loss.b, n_epochs, weights=w, gain=getattr(self.loss, "gain", None),
                                       background=getattr(self.loss, "background", None), **run_options)
        return self._x_last

    @property
    def final_f(self):
        """The data term (deviance) of the last run's result on the fitted angles; computed here on first access
        (a full forward of the returned x as it is now) when the run had no diagnostics."""
        if self.engine.final_f is None and self.__dict__.get("_x_last") is not None:
            subs = self.engine.subsets
            rows = "fitted" if subs is None else np.unique(np.concatenate([np.asarray(s_, np.int64) for s_ in subs]))
            self.engine.final_f = float(self.loss(self.op.direct(self._x_last), rows=rows))
        return self.engine.final_f