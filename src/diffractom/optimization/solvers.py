"""Solvers: an algorithm, given an operator, a loss and optional regularizers.

Example::

    solver = SPDHG(op, Poisson(b, gain=g, weights=w))           # build
    x = solver.run(30)                                           # 30 epochs from zero; x: (K, Ny, Nx) coefficients
    held_out = solver.loss(op.direct(x), rows=held)              # score

The coefficients are non-negative and zero outside `support` ("fov": the disk seen at every angle; None: no
constraint; or an (Ny, Nx) bool array). Step sizes are set automatically ("auto"); solver.describe() says what runs
and with which steps. Advanced options of the algorithms go through ``**options`` (see each class).

Available combinations (others raise NotImplementedError)::

    algorithm  loss                         regularizers        notes
    FISTA      LeastSquares, Huber          L1 or TV            step 1 / L, L = 1.1 x ||A||^2 x max(w) by power iteration
    FISTA      Poisson                      L1                  diagonal majorizer (SQS) metric with backtracking
    PDHG       Poisson, LeastSquares        L1                  diagonal preconditioning, rho = sigma / tau
    SPDHG      Poisson                      L1, TV, TreeTV      angle subsets; held-out angles in no subset
    OSEM       Poisson                      L1                  multiplicative EM updates: no step size

Coefficients x0 (or the returned x): a NumPy array (streamed from host memory through the GPU for operators with
orientation batches: build the operator with reserve_coefficient_arrays=0) or a pyopencl array (everything on the GPU).
FISTA with TV cannot stream: a NumPy x0 is copied to the GPU and the result returned as a NumPy array.

The algorithms are the engines FISTAHuber, FISTAPoisson, PDHGPoisson, SPDHGPoisson and OSEMPoisson (same results).
"""
from __future__ import annotations

import numpy as np

from .losses import Huber, LeastSquares, Loss, Poisson
from .regularizers import L1, TV, TreeTV, as_list


def _zeros(op):
    return np.zeros(op.coeff_shape, np.float32)


def _prox(regs, allowed, algorithm, loss):
    """prox_kind and lam of the engines from the regularizers."""
    for r in regs:
        if type(r) not in allowed:
            raise NotImplementedError(f"{algorithm} with a {type(loss).__name__} loss does not support {type(r).__name__}"
                                      f" (available: {', '.join(t.__name__ for t in allowed) or 'none'})")
    kinds = {type(r): r for r in regs}
    if L1 in kinds and TV in kinds:
        raise NotImplementedError("L1 and TV together are not available")
    if TV in kinds and algorithm == "FISTA":
        return "nonneg_tv", kinds[TV].weight
    if L1 in kinds:
        return "nonneg_l1", kinds[L1].weight
    return "nonneg", 0.0


def _check_loss(loss, kinds, algorithm):
    if not isinstance(loss, Loss):
        raise TypeError(f"{algorithm}: the loss must be LeastSquares, Huber or Poisson, not {type(loss).__name__}")
    if not isinstance(loss, kinds):
        raise NotImplementedError(f"{algorithm} with a {type(loss).__name__} loss is not available "
                                  f"({algorithm} supports {', '.join(k.__name__ for k in kinds)})")


class _Solver:
    algorithm = ""

    def __init__(self, operator, loss, regularizer=None, *, support="fov"):
        self.op = operator
        self.loss = loss
        self.regularizers = as_list(regularizer)
        self.support = support
        self.engine = None

    def __getattr__(self, name):
        """Results of the last run come from the engine: iter_stats (per iteration: objective "f", time, ...),
        final_stats, rho_used, ..."""
        engine = self.__dict__.get("engine")
        if engine is None or name.startswith("_"):
            raise AttributeError(name)
        return getattr(engine, name)

    def describe(self):
        regs = ", ".join(repr(r) for r in self.regularizers) or "none"
        sup = self.support if isinstance(self.support, str) or self.support is None else "mask"
        return (f"{self.algorithm}: {type(self.loss).__name__} loss, regularizers {regs}, x >= 0 on support {sup}; "
                f"{self._steps()}; engine {type(self.engine).__name__}")

    def _steps(self):
        return ""

    def __repr__(self):
        return self.describe()


class FISTA(_Solver):
    """FISTA (accelerated proximal gradient) for LeastSquares, Huber (with L1 or TV) or Poisson (with L1).

    L : "auto" (1.1 x ||A||^2 x max(w), power iteration) or the Lipschitz constant of the gradient (LeastSquares,
        Huber; or give the step tau = 1 / L as an option); the Poisson loss uses a diagonal majorizer instead (no L).
    options : passed to the engine: FISTAHuber (tv_niter, fused, stream_threads, fuse_next_forward) or FISTAPoisson
        (floor_counts, refresh, refresh_on_failure, max_backtracks, start, n_start).

    run(n_iter, x0=None) -> x
    """
    algorithm = "FISTA"

    def __init__(self, operator, loss, regularizer=None, *, support="fov", L="auto", **options):
        super().__init__(operator, loss, regularizer, support=support)
        _check_loss(loss, (LeastSquares, Huber, Poisson), "FISTA")
        if isinstance(loss, Poisson):
            from .fista_poisson import FISTAPoisson
            prox_kind, lam = _prox(self.regularizers, (L1,), "FISTA", loss)
            self.engine = FISTAPoisson(operator, prox_kind=prox_kind, lam=lam, support=support,
                                       eps_counts=loss.eps_counts, **options)
            self.L = None
        else:
            from .fista_huber import FISTAHuber
            prox_kind, lam = _prox(self.regularizers, (L1, TV), "FISTA", loss)
            auto = isinstance(L, str) and L == "auto"
            if auto and options.get("tau") is not None:
                self.L = None                       # a given step tau (= 1 / L)
            else:
                self.L = self._lipschitz() if auto else float(L)
            self.engine = FISTAHuber(operator, prox_kind=prox_kind, lam=lam, L=self.L, huber_delta=loss.huber_delta,
                                     support=support, **options)

    def _lipschitz(self):
        from ..utils.arrays import supports_streaming
        if supports_streaming(self.op):
            from .streaming import estimate_L_power_streamed
            norm2 = estimate_L_power_streamed(self.op, niter=6, seed=0, verbose=0)
        else:
            from ..operators.power import estimate_L_power
            norm2 = estimate_L_power(self.op, niter=6, seed=0)
        w = self.loss.weights
        wmax = 1.0 if w is None else float(np.max(w.get() if hasattr(w, "get") else w))
        return 1.1 * norm2 * max(wmax, 0.0)

    def _steps(self):
        if isinstance(self.loss, Poisson):
            return "diagonal majorizer metric, backtracking"
        return f"step 1/L, L = {self.L:.4g}" if self.L is not None else f"step tau = {self.engine.tau:.4g}"

    def run(self, n_iter, x0=None, **run_options):
        """n_iter iterations from x0 (default zeros); returns x. run_options: verbose, diagnostics_interval (and for
        the Poisson loss state, callback)."""
        x0 = _zeros(self.op) if x0 is None else x0
        w = self.loss.solver_weights()
        if isinstance(self.loss, Poisson):
            return self.engine.run(x0, self.loss.b, n_iter, weights=w, gain=self.loss.gain,
                                   background=self.loss.background, **run_options)
        import pyopencl.array as clarray
        if not self.engine.fused and not isinstance(x0, clarray.Array):
            # TV (or fused=False) cannot stream the coefficients: run on the GPU, NumPy in and out (x0 unchanged)
            xd = clarray.to_device(self.op.queue, np.ascontiguousarray(x0, np.float32).reshape(self.op.coeff_shape))
            x = self.engine.run(xd, self.loss.b, n_iter, weights=w, **run_options)
            return x.get() if isinstance(x, clarray.Array) else x
        return self.engine.run(x0, self.loss.b, n_iter, weights=w, **run_options)


class PDHG(_Solver):
    """Primal-dual hybrid gradient (Chambolle-Pock, diagonal preconditioning) for the Poisson or the least-squares loss
    (with L1). No step size to choose and no power iteration.

    rho : "auto" or sigma / tau. Poisson: 3e4 / mean(b)^2 (the mean over the counted data); least squares: 1e-4 x (the
        mean over the counted data of w (A 1))^2.

    run(n_iter, x0=None) -> x
    """
    algorithm = "PDHG"

    def __init__(self, operator, loss, regularizer=None, *, support="fov", rho="auto"):
        super().__init__(operator, loss, regularizer, support=support)
        _check_loss(loss, (Poisson, LeastSquares), "PDHG")
        prox_kind, lam = _prox(self.regularizers, (L1,), "PDHG", loss)
        from .pdhg_poisson import PDHGPoisson
        if isinstance(loss, Poisson):
            self.engine = PDHGPoisson(operator, prox_kind=prox_kind, lam=lam, support=support,
                                      eps_counts=loss.eps_counts, rho=rho)
        else:
            self.engine = PDHGPoisson(operator, prox_kind=prox_kind, lam=lam, support=support, rho=rho,
                                      loss="least_squares")

    @property
    def rho(self):
        return getattr(self.engine, "rho_used", self.engine.rho)

    def _steps(self):
        return f"rho = {self.rho}" if isinstance(self.rho, str) else f"rho = {self.rho:.4g}"

    def run(self, n_iter, x0=None, **run_options):
        """n_iter iterations from x0 (default zeros); returns x. run_options: verbose, diagnostics_interval, callback,
        state."""
        x0 = _zeros(self.op) if x0 is None else x0
        return self.engine.run(x0, self.loss.b, n_iter, weights=self.loss.solver_weights(),
                               gain=getattr(self.loss, "gain", None), background=getattr(self.loss, "background", None),
                               **run_options)


def _subsets(loss, subsets):
    from ..evaluation import interleaved_subsets
    if loss.rows is None or subsets is None:
        return subsets
    if isinstance(subsets, (int, np.integer)):
        return interleaved_subsets(loss.fitted_rows(), int(subsets))
    raise ValueError("give the fitted angles either as the loss's rows (with subsets = a number) or as subsets "
                     "(lists of angle indices), not both")


class SPDHG(_Solver):
    """Stochastic PDHG over interleaved subsets of the rotation angles for the Poisson loss (with L1, TV or TreeTV).
    An epoch costs about one forward and one adjoint.

    subsets : the number of interleaved angle subsets (of the loss's fitted rows), or a list of angle-index arrays.
    rho : "auto" (3e4 / mean(b)^2) or sigma / tau.
    options : passed to SPDHGPoisson (seed, resident, tv_prob).

    run(n_epochs, x0=None) -> x
    """
    algorithm = "SPDHG"

    def __init__(self, operator, loss, regularizer=None, *, subsets=8, support="fov", rho="auto", **options):
        super().__init__(operator, loss, regularizer, support=support)
        _check_loss(loss, (Poisson,), "SPDHG")
        regs = {type(r): r for r in self.regularizers}
        for t in regs:
            if t not in (L1, TV, TreeTV):
                raise NotImplementedError(f"SPDHG does not support {t.__name__}")
        if TV in regs and TreeTV in regs:
            raise NotImplementedError("TV and TreeTV together are not available")
        tv = regs[TV].weight if TV in regs else regs[TreeTV].weight if TreeTV in regs else 0.0
        tv_tree = regs[TreeTV].tree if TreeTV in regs else None
        from .spdhg_poisson import SPDHGPoisson
        self.engine = SPDHGPoisson(operator, subsets=_subsets(loss, subsets),
                                   prox_kind="nonneg_l1" if L1 in regs else "nonneg",
                                   lam=regs[L1].weight if L1 in regs else 0.0, support=support,
                                   eps_counts=loss.eps_counts, rho=rho, tv=tv, tv_tree=tv_tree, **options)

    @property
    def rho(self):
        return getattr(self.engine, "rho_used", self.engine.rho)

    def _steps(self):
        r = self.rho
        return f"{self.engine.M} angle subsets, rho = {r}" if isinstance(r, str) else \
            f"{self.engine.M} angle subsets, rho = {r:.4g}"

    def run(self, n_epochs, x0=None, **run_options):
        """n_epochs passes over all subsets from x0 (default zeros); returns x. run_options: verbose,
        diagnostics_interval, callback, state."""
        x0 = _zeros(self.op) if x0 is None else x0
        return self.engine.run(x0, self.loss.b, n_epochs, weights=self.loss.weights, gain=self.loss.gain,
                               background=self.loss.background, **run_options)


class OSEM(_Solver):
    """Ordered-subsets EM (MLEM with subsets=None) for the Poisson loss (with L1): multiplicative updates, no step
    size, x stays non-negative.

    subsets : the number of interleaved angle subsets (of the loss's fitted rows), a list of angle-index arrays, or
        None (MLEM over the fitted angles).
    options : passed to OSEMPoisson
        (seed, store_sensitivities).

    run(n_epochs, x0=None, start_floor=0.01) -> x
    """
    algorithm = "OSEM"

    def __init__(self, operator, loss, regularizer=None, *, subsets=8, support="fov", **options):
        super().__init__(operator, loss, regularizer, support=support)
        _check_loss(loss, (Poisson,), "OSEM")
        prox_kind, lam = _prox(self.regularizers, (L1,), "OSEM", loss)
        from .osem_poisson import OSEMPoisson
        self._mlem = subsets is None
        self.engine = OSEMPoisson(operator, subsets=_subsets(loss, subsets), lam=lam, support=support,
                                  eps_counts=loss.eps_counts, **options)

    def _steps(self):
        return "MLEM (all fitted angles)" if self._mlem else f"{self.engine.M} angle subsets"

    def run(self, n_epochs, x0=None, **run_options):
        """n_epochs passes over all subsets from x0 (default zeros: every allowed coefficient starts at start_floor
        (default 0.01) x the uniform level, EM cannot move a zero); returns x. run_options: start_floor, verbose,
        diagnostics_interval, callback."""
        x0 = _zeros(self.op) if x0 is None else x0
        w = self.loss.solver_weights() if self._mlem else self.loss.weights
        return self.engine.run(x0, self.loss.b, n_epochs, weights=w, gain=self.loss.gain,
                               background=self.loss.background, **run_options)
