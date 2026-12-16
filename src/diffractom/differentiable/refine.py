"""Gauss-Newton refinement of the basis orientations and their kernel widths, alternated with coefficient fits
(OrientationRefiner).

Each step, at the current coefficients x and Poisson deviance f (optimization.poisson_term; on the fitted angles):
1. r = df/dpred and the Fisher curvature c = w / (g mu) of the prediction; PFGradient gives the gradient of f with
   respect to every orientation's rotation (3, a left increment) and width sigma, and the 4 x 4 Gauss-Newton block
   J_k^T diag(c) J_k of each orientation (the coupling between orientations ignored).
2. A damped Newton step per orientation (H_k + damping diag(H_k))^-1 grad_k, the rotation limited to max_rot (radians;
   a trust region) and the width change to max_dsigma x sigma, the width kept in [sigma_min, sigma_max] (radians).
3. A backtracking line search over the step length (alphas) at fixed x: the first that lowers f is kept, else the
   old parameters are restored.
Then the coefficients are refit (solve(x), e.g. some SPDHG or OSEM epochs; start a new solver each time: the dual
variable of an earlier SPDHG run diverged after the spots had moved, see optimization.spdhg_poisson).

Measured (docs/differentiable_model.md): simulated 1 deg mosaicity, median misorientation to the truth 0.216 -> 0.097
deg; Al1050 (basis from the bulk ODF, max_rot 0.2 deg, run() until it stops: 10 steps) held-out Poisson
deviance 97.0 -> 72.5 photons per data point, 23.5 % below an equally long fit with the kernels fixed. The rock fits (DanMAX 2026) used max_rot 0.2 deg, max_dsigma 0.3, width floors 0.05-0.3 deg, 4-12 steps
between SPDHG or OSEM epochs.

The operator needs pf_mode "sparse", "generated" or "spots" (PFGradient), dense or local coefficient layout.
"""
import time

import numpy as np
import pyopencl.array as clarray

from .gradients import PFGradient
from .update import rotate_orientations, set_pf_parameters, set_quadrature
from ..optimization.poisson_term import PoissonTerm, SparsePoissonTerm
from ..utils.angles import check_radians, renamed_degree_keywords
from ..utils.arrays import as_host


def width_floor(op):
    """The default smallest kernel width of a refinement (radians): a quarter of the smaller bin width (rotation or
    azimuth). Much narrower kernels put all their intensity into one bin, where the data no longer tell their width
    (the bin integral hardly changes with it). On Al1050 (bins 1.44 x 1 deg, ODF basis at 0.6 deg) the floor 0.25 deg
    predicted the held-out angles better than 0.52 deg (held-out deviance 74.2 vs 75.5 after 8 steps)."""
    if op.angle_range is not None:
        d_omega = abs(float(op.angle_range[1]) - float(op.angle_range[0])) / op.N_Omega
    elif op.rotation_motion == "step" and op.N_Omega > 1:     # bins without width: their spacing
        d_omega = float(np.median(np.abs(np.diff(np.asarray(op.angles, np.float64)))))
    else:
        d_omega = float(np.min(op.rotation_widths))
    d_eta = abs(float(op.eta_angle_range[1]) - float(op.eta_angle_range[0])) / op.N_eta
    return 0.25 * min(d_omega, d_eta)


def quadrature_sigma_min(op):
    """The smallest kernel width (radians) that op's quadrature rule integrates within op.quadrature_tol (the bound
    of operators/quadrature.py, with the cut): narrower kernels need an operator built with a finer rule."""
    from ..operators.quadrature import cut_share, omega_bin_width
    rule = op.quadrature
    d_omega = omega_bin_width(op)
    d_eta = (float(op.eta_angle_range[1]) - float(op.eta_angle_range[0])) / op.N_eta
    share = cut_share(getattr(op, "pf_cutoff_sigma", None))
    tol = float(getattr(op, "quadrature_tol", 0.05))
    lo, hi = np.radians(1e-3), np.radians(30.0)
    if rule.bound(d_omega, d_eta, hi) + share > tol:
        return hi
    for _ in range(60):                     # the bound falls as sigma grows: bisection on log sigma
        mid = np.sqrt(lo * hi)
        lo, hi = (lo, mid) if rule.bound(d_omega, d_eta, mid) + share <= tol else (mid, hi)
    return hi



def _memory_plan(op, b, weights, gain, background, buffer_rows=None, cell_rows=None, cells=None, device=None):
    """The GPU memory a refinement needs beyond the operator, checked before anything is allocated: the data (unless
    given on the GPU; SparseCounts: the angle-ordered device copy of the counted cells, unless already there) and the
    host weights, gain and background (PoissonTerm's copies), the prediction and the gradient and curvature buffers
    (lent to the default refit; with cell lists one subset's cells, the tile ranges and the column view), and two
    coefficient arrays (x on the GPU and the refit's z). Raises MemoryError when that does not fit in the free memory
    (NVML, else the device size minus the operator's buffers) after the solvers' margin, or when one buffer exceeds
    the device's largest. Returns a diffractom.memory.MemoryPlan ({"data_gb", "coefficient_gb", "free_gb"} with the
    buffers). device: plan for another GPU (diffractom.memory.Device or a name)."""
    from ..memory import MemoryPlan, device_for, fail, operator_bytes
    from ..optimization.spdhg_poisson import MARGIN_GB
    from ..optimization.sparse_counts import SparseCounts
    gb = 1024 ** 3
    plan = MemoryPlan("OrientationRefiner", device_for(op.queue, device), held=operator_bytes(op), margin_gb=MARGIN_GB)
    n = int(np.prod(op.data_shape))
    nb = n if buffer_rows is None else int(buffer_rows) * int(np.prod(op.data_shape[1:]))   # subsets: compact buffers
    ncoef = int(np.prod(op.coeff_shape))
    if cell_rows is not None:          # cell lists: one subset's cells, the tile ranges and the column view
        nb = int(cell_rows)
        plan.add("counted cells by angle (indptr, cells)", 16 * (b.shape[0] + 1) + 8 * b.nnz)
        plan.add("cell lists (row ranges, column view)", 8 * (int(op.N_Omega) * int(op.N_seg) + 1) + 6 * int(b.nnz))
        plan.add("cell tiles", int(cells.ctile_d.nbytes))
        plan.add("coefficient scratch of the cell products", 4 * ncoef)
    elif isinstance(b, SparseCounts):  # the angle-ordered device copy of the cells with counts (if not there yet)
        if "_device_by_angle" not in b.__dict__:
            plan.add("counted cells by angle (indptr, cells)", 16 * (b.shape[0] + 1) + 8 * b.nnz)
    elif not isinstance(b, clarray.Array):
        plan.add("data b", 4 * n)
    plan.add("prediction, gradient and curvature buffers", 4 * nb, 3)
    for nm, a in (("weights", weights), ("gain", gain), ("background", background)):
        if a is not None and not isinstance(a, clarray.Array):
            plan.add(nm, 4 * int(np.size(a)))
    need = plan.need
    plan.add("coefficient arrays (x, the refit's z)", 4 * ncoef, 2)
    free = plan.available
    plan.update({"data_gb": need / gb, "coefficient_gb": 2 * 4 * ncoef / gb, "free_gb": free / gb})
    if not plan.fits:
        raise fail(plan, f"OrientationRefiner: {'; '.join(plan.problems())} (the refinement's gradient buffers come "
                         f"on top); bin the data, refine over angle subsets, or use a larger GPU\n{plan.table()}")
    return plan

class OrientationRefiner:
    """Gauss-Newton steps on the orientations and widths of op's basis (module docstring)."""

    @renamed_degree_keywords(max_rot_deg="max_rot", sigma_min_deg="sigma_min", sigma_max_deg="sigma_max")
    def __init__(self, op, loss, weights=None, gain=None, background=None, fit_rows=None, eps_counts=1e-3,
                 max_rot=np.deg2rad(1.0), max_dsigma=0.3, sigma_min="auto", sigma_max=np.deg2rad(5.0), damping=1e-3,
                 alphas=(1.0, 0.5, 0.25, 0.1), refine_sigma=True, curv_floor_counts=0.25, subsets=None, cells="auto",
                 cell_curvature=None):
        """loss: the Poisson loss of the fit (its data, gain, weights, background and fitted rows; the held-out
        rows must not steer the refinement), or the data b, with weights, gain, background as in the Poisson
        solvers and fit_rows (bool (N_Omega,) or indices of the fitted angles; None: all).
        max_rot, sigma_min, sigma_max: radians. max_rot: the largest rotation of one step, 1 deg (0.2 deg before
        2026-12-16: on four of seven data sets the median orientation moved by exactly that limit in the first 4 to 10
        steps). Held-out deviance after the same time, 1 deg against 0.2 deg: lower on FeSi, a superalloy, NMC and a
        simulation (0.7 % to 50 %), the same within 0.5 % on Al1050 and Cu2O, about 0.7 % higher on alumina.
        sigma_min: "auto" (default): width_floor(op), a quarter of the smaller bin width (or the narrowest
        current width, if smaller); when the operator's
        quadrature rule does not integrate kernels that narrow within its tolerance, the refiner sets a rule that does
        (set_quadrature: the operator then computes slightly differently, and with pf_mode "generated" more slowly).
        A number: that floor, with the operator's rule as it is. refine_sigma: False keeps the widths and steps the
        rotations only.
        subsets: None (default: the prediction, gradient and curvature as data-sized GPU arrays) or M: computed over
        M interleaved subsets of the fitted angles in turn, in arrays of one subset's rows (1 / M of the memory; the
        same steps up to float rounding). The default refit then cannot borrow them; give the data as
        SparseCounts (optimization.sparse_counts) for a refit that keeps only the cells with counts.
        SparseCounts data (in the Poisson loss) stay sparse on the GPU: one angle-ordered copy of the cells with
        counts (8 bytes each), shared with the refits; subsets=None then means one subset of all fitted angles.
        cells: "auto" (default): with SparseCounts data on an operator that evaluates cell lists
        (operators/cells.py: the local-basis operator), weights and gain per (eta, ring), the prediction, gradient
        and curvature exist only at the cells with counts (no data-sized array, PF products of those cells only); the
        empty cells' part of the deviance is <A^T (w/g), x> + const and of the gradient a periodic pattern.
        cell_curvature: the Gauss-Newton curvature in cell mode. "counted" (default; env DIFFRACTOM_CELL_CURVATURE):
        w / (g mu) at the cells with counts, 0 at empty cells; "observed": (w/g) b / mu^2; "fisher": w / (g mu) with an
        empty cell's mu taken as its background (one row of My x N_seg values). FeSi 2 um, local basis, 8 steps,
        held-out per point: compact rows (w / (g mu) on every cell) 4.373, counted 4.369, observed 4.588, fisher
        7.907 (the background understates mu where the model predicts intensity: steps far too short).
        cells=False: compact rows as before."""
        from ..optimization.losses import Poisson
        from ..optimization.sparse_counts import SparseCounts
        self.poisson_loss = loss if isinstance(loss, Poisson) else None   # run()'s default refit
        if isinstance(loss, Poisson):
            if any(v is not None for v in (weights, gain, background, fit_rows)):
                raise ValueError("give either a Poisson loss, or the data with weights, gain, background, fit_rows")
            b, weights, gain, background = loss.b, loss.weights, loss.gain, loss.background
            fit_rows, eps_counts = loss.rows, loss.eps_counts
        else:
            b = loss
        if isinstance(sigma_min, str) and sigma_min == "auto":
            sig_lo = min(width_floor(op), float(np.min(np.asarray(op.sigma_cpu))))   # never above a current width
            if quadrature_sigma_min(op) > sig_lo * (1 + 1e-6):
                set_quadrature(op, sig_lo)
            self.sig_lo = max(sig_lo, quadrature_sigma_min(op))
        else:
            self.sig_lo = float(check_radians(sigma_min, "sigma_min"))
        self.op = op
        self.q = op.queue
        sparse = isinstance(b, SparseCounts)
        if sparse and subsets is None:
            subsets = 1        # SparseCounts: compact rows (all fitted angles in one subset), the data stay sparse
        self._subs = None
        n_rows = None
        if subsets is not None:
            from ..evaluation import interleaved_subsets
            fit = np.ones(op.N_Omega, bool) if fit_rows is None else fit_rows
            self._subs = op.set_omega_subsets(interleaved_subsets(fit, int(subsets)))
            n_rows = max(len(v) for v in self._subs)
        self._cells = None
        if sparse:     # no dense copy of the data: the cells with counts on the GPU, by angle (SparsePoissonTerm)
            self.pt = SparsePoissonTerm(self.q, op.data_shape, b, weights, gain, background, fit_rows, eps_counts)
            from ..optimization.spdhg_sparse import _cells_ok
            if cells == "auto" and _cells_ok(op, self.pt.pw, self.pt.pg, self.pt.row):
                from ..operators.cells import cell_list
                self._cells = cell_list(b, op)
        self.memory_plan = _memory_plan(op, b, weights, gain, background, n_rows,
                                        cell_rows=None if self._cells is None else
                                        max(self._cells.n_cells(v) for v in self._subs), cells=self._cells)
        if not sparse:
            self.pt = PoissonTerm(self.q, op.data_shape, b, weights, gain, background, fit_rows, eps_counts)
        self.grad = PFGradient(op, hessian=True)
        self.max_rot = float(check_radians(max_rot, "max_rot"))
        self.max_dsigma = float(max_dsigma)
        self.sig_hi = float(check_radians(sigma_max, "sigma_max"))
        self.sigma_min = float(self.sig_lo)
        self.damping = float(damping)
        self.alphas = tuple(float(a) for a in alphas)
        self.refine_sigma = bool(refine_sigma)
        self.curv_floor = float(curv_floor_counts)
        # the prediction, df/dpred and the curvature, allocated once (data-sized, or one subset's rows: a new set
        # every step fragments the GPU memory while the sparse PF matrix grows with the widths)
        shp = tuple(op.data_shape) if self._subs is None else (n_rows * int(np.prod(op.data_shape[1:])),)
        if self._cells is not None:   # one subset's cells with counts
            shp = (max(1, max(self._cells.n_cells(v) for v in self._subs)),)
            cp = int(op.N_seg)
            pt = self.pt
            wpat = np.resize(pt.w.get(), cp) if pt.pw else np.ones(cp, np.float32)
            gpat = np.resize(pt.g.get(), cp) if pt.pg else np.ones(cp, np.float32)
            self._wg = clarray.to_device(self.q, (wpat / gpat).astype(np.float32))
            self._lin_const = pt.linear_constant(sum(len(v) for v in self._subs))
            self._pc = None
            if cell_curvature is None:
                import os
                cell_curvature = os.environ.get("DIFFRACTOM_CELL_CURVATURE", "counted")
            if cell_curvature == "fisher":
                pc = pt.periodic_curvature(self.curv_floor if hasattr(self, "curv_floor") else curv_floor_counts)
                if pc is not None:
                    self._pc = clarray.to_device(self.q, pc)
            elif cell_curvature not in ("observed", "counted"):
                raise ValueError("cell_curvature must be 'fisher', 'counted' or 'observed'")
            self._cell_curv = cell_curvature
            self._sbuf = clarray.empty(self.q, tuple(op.coeff_shape), np.float32)
        self.pred = clarray.empty(self.q, shp, np.float32)
        self._r = clarray.empty(self.q, shp, np.float32)
        self._c = clarray.empty(self.q, shp, np.float32)
        if self._subs is not None:
            self._rows_d = [clarray.to_device(self.q, np.asarray(v, np.int32)) for v in self._subs]
        self.history = []

    def _shared_loss(self):
        """The refiner's Poisson loss with the data (and data-sized gain, weights or background) replaced by the
        refiner's float32 GPU copies, so that the refit does not upload a second copy (same values: bitwise the
        same fit)."""
        from ..optimization.losses import Poisson
        L, pt = self.poisson_loss, self.pt
        if pt.storage != "float32":
            return L
        n = int(np.prod(pt.dshape))
        dev = lambda a, p, host: a if (host is not None and p == n) else host
        return Poisson(pt.b, gain=dev(pt.g, pt.pg, L.gain), weights=dev(pt.w, pt.pw, L.weights),
                       background=dev(pt.bg, pt.pbg, L.background), rows=L.rows, eps_counts=L.eps_counts)

    def _dev(self, x):
        if isinstance(x, clarray.Array):
            return x, None
        d = clarray.to_device(self.q, as_host(x, self.op.coeff_shape, "x"))
        return d, d

    def _views(self, m):
        """The compact buffers of subset m (pred, r, c), shaped op.subset_data_shape(m)."""
        n = len(self._subs[m]) * int(np.prod(self.op.data_shape[1:]))
        sh = self.op.subset_data_shape(m)
        return tuple(a[:n].reshape(sh) for a in (self.pred, self._r, self._c))

    def _use_subsets(self):
        self.op.set_omega_subsets(self._subs)     # a refit may have set its own

    def _linear(self, xd):
        """The empty cells' part of the deviance at x: <A^T (w/g) on the fitted angles, x> + const (cell mode)."""
        f = self._lin_const
        for m in range(len(self._subs)):
            self.op.adjoint_cells_cl(self._wg, self._cells, self._sbuf, subset=m, periodic=True)
            f += float(clarray.dot(self._sbuf, xd, dtype=np.float64).get())
        return f

    def loss(self, x):
        """The deviance of A x on the fitted angles (x NumPy or pyopencl)."""
        xd, _ = self._dev(x)
        if self._cells is not None:
            self._use_subsets()
            f = self._linear(xd)
            for m in range(len(self._subs)):
                self.op.direct_cells_cl(xd, self._cells, self.pred, subset=m)
                f += self.pt.deviance_cells(self.pred, self._rows_d[m])
            return f
        if self._subs is not None:
            self._use_subsets()
            f = 0.0
            for m in range(len(self._subs)):
                pv = self._views(m)[0]
                self.op.direct_cl(xd, pv, subset=m)
                f += self.pt.deviance(pv, self._rows_d[m])
            return f
        self.op.direct_cl(xd, self.pred)
        return self.pt.deviance(self.pred)

    def newton_steps(self, x):
        """(K, 4) steps (rotation increment in radians, width change in radians) at x, before limits; and f(x)."""
        xd, _ = self._dev(x)
        if self._cells is not None:
            self._use_subsets()
            f0, g = self._linear(xd), None
            for m in range(len(self._subs)):
                self.op.direct_cells_cl(xd, self._cells, self.pred, subset=m)
                f0 += self.pt.deviance_cells(self.pred, self._rows_d[m])
                if self._pc is not None:
                    self.pt.grad_curv_cells_fisher(self.pred, self._r, self._c, self.curv_floor, rows=self._rows_d[m])
                elif self._cell_curv == "counted":
                    self.pt.grad_curv_cells_counted(self.pred, self._r, self._c, self.curv_floor, rows=self._rows_d[m])
                else:
                    self.pt.grad_curv_cells(self.pred, self._r, self._c, self.curv_floor, rows=self._rows_d[m])
                gm = self.grad(xd, self._r, groups=("rot", "sigma"), curv=self._c, subset=m, cells=self._cells,
                               periodic=self._wg, periodic_curv=self._pc)
                g = gm if g is None else {k: g[k] + gm[k] for k in g}
        elif self._subs is not None:
            self._use_subsets()
            f0, g = 0.0, None
            for m in range(len(self._subs)):
                pv, rv, cv = self._views(m)
                self.op.direct_cl(xd, pv, subset=m)
                f0 += self.pt.deviance(pv, self._rows_d[m])
                self.pt.grad_curv(pv, rv, cv, self.curv_floor, rows=self._rows_d[m])
                gm = self.grad(xd, rv, groups=("rot", "sigma"), curv=cv, subset=m)
                g = gm if g is None else {k: g[k] + gm[k] for k in g}
        else:
            self.op.direct_cl(xd, self.pred)
            f0 = self.pt.deviance(self.pred)
            r, c = self._r, self._c
            self.pt.grad_curv(self.pred, r, c, self.curv_floor)
            g = self.grad(xd, r, groups=("rot", "sigma"), curv=c)
        grad = np.concatenate([g["rot"], g["sigma"][:, None]], axis=1).astype(np.float64)
        H = np.asarray(g["hess"], np.float64)
        n = 4 if self.refine_sigma else 3
        Hn, gn = H[:, :n, :n], grad[:, :n]
        tr = np.trace(Hn, axis1=1, axis2=2)
        ok = tr > 0
        st = np.zeros((len(grad), 4))
        if ok.any():
            Hd = Hn[ok] + self.damping * np.einsum("kii->ki", Hn[ok])[:, :, None] * np.eye(n)[None] \
                + 1e-12 * tr[ok, None, None] * np.eye(n)[None]
            st[ok, :n] = -np.linalg.solve(Hd, gn[ok][..., None])[..., 0]
        return st, f0

    def step(self, x):
        """One Gauss-Newton step at fixed coefficients x (NumPy or pyopencl, unchanged). Returns a dict: alpha (the
        accepted step length, 0 = rejected), f0 and f (deviance before and after), the median and maximum rotation
        (rot_median, rot_max) and the median width (sigma_median) after the step, in radians."""
        t0 = time.perf_counter()
        op = self.op
        xd, _ = self._dev(x)
        st, f0 = self.newton_steps(xd)
        sig0 = np.asarray(op.sigma_cpu, np.float64).copy()
        U0 = np.asarray(op.grid_rot_cpu, np.float64).copy()
        st[:, 3] = np.clip(st[:, 3], -self.max_dsigma * sig0, self.max_dsigma * sig0)
        rn = np.linalg.norm(st[:, :3], axis=1)
        st[:, :3] *= np.minimum(1.0, self.max_rot / np.maximum(rn, 1e-30))[:, None]
        acc, f = 0.0, f0
        for a in self.alphas:
            set_pf_parameters(op, rotations=rotate_orientations(U0, a * st[:, :3]),
                              sigma=np.clip(sig0 + a * st[:, 3], self.sig_lo, self.sig_hi))
            fa = self.loss(xd)
            if fa < f0:
                acc, f = a, fa
                break
        if acc == 0.0:
            set_pf_parameters(op, rotations=U0, sigma=sig0)
        moved = acc * np.linalg.norm(st[:, :3], axis=1)
        info = {"alpha": acc, "f0": f0, "f": f, "rot_median": float(np.median(moved)),
                "rot_max": float(moved.max()) if moved.size else 0.0,
                "sigma_median": float(np.median(op.sigma_cpu)), "time": time.perf_counter() - t0}
        return info

    def run(self, x, solve=None, n_steps=None, epochs=5, tol=5e-3, patience=2, max_steps=20, callback=None,
            verbose=False, refit_options=None, refit=None):
        """Refinement steps [Gauss-Newton step, then x = solve(x)] from the coefficients x; returns the new x.

        solve: the coefficient refit (x -> new x), a new solver every step; the built-in refits need a refiner
        built from a Poisson loss. refit_options: keyword arguments of the built-in refit's solver.
        refit=None or "osem" (default since 2026-12-11): `epochs` OSEM epochs with 2 subsets,
        ``OSEM(op, loss, subsets=2, **refit_options).run(epochs, x0=x)``, on the refiner's GPU copy of the data (OSEM allocates its own
        prediction and sensitivity arrays). Measured on five ID11 datasets (2026-12-11, same basis and steps, OSEM
        also for the fit before refinement): refined held-out deviance 17-26 % lower than with SPDHG refits; 2
        subsets as good as or better than 8.
        refit="spdhg" (the default before 2026-12-11; reproduces earlier results): `epochs` SPDHG epochs,
        ``SPDHG(op, loss, **refit_options).run(epochs, x0=x)``; it lends the refiner's prediction and gradient buffers
        (SPDHGPoisson.run's workspace), so the refinement needs about as much GPU memory as the fit itself.
        Any other: solve=, e.g. lambda x: OSEM(op, loss).run(3, x0=x).
        n_steps: the number of steps. Default (None): until the deviance on the fitted angles after the refit falls
        by less than tol (relative) in `patience` steps in a row, at most max_steps. On Al1050 (3 % basis from the
        1 deg ODF level) it stopped after 10 and 12 steps in two runs, at a held-out deviance of 72.5 and 72.4
        photons per point (71.6 after 20 steps); a basis from the 2 deg level, which has to move further, ran to
        step 17.
        callback(step, x): called after every step (e.g. to score held-out angles).
        self.history holds every step's step() dict, "f_fit" (the deviance after the refit) and "decrease" (its
        relative decrease)."""
        if refit not in (None, "spdhg", "osem"):
            raise ValueError(f"refit must be 'osem' (default) or 'spdhg', got {refit!r}")
        if solve is None and refit != "spdhg":
            if self.poisson_loss is None:
                raise ValueError("run() needs solve= when the refiner was not built from a Poisson loss")
            from ..optimization.solvers import OSEM
            from ..optimization.sparse_counts import SparseCounts
            opts = dict(refit_options or {})
            opts.setdefault("subsets", 2)
            loss = self.poisson_loss if (self._subs is not None and isinstance(self.poisson_loss.b, SparseCounts)) \
                else self._shared_loss()
            solve = lambda x: OSEM(self.op, loss, **opts).run(int(epochs), x0=x)
        elif solve is None:
            if self.poisson_loss is None:
                raise ValueError("run() needs solve= when the refiner was not built from a Poisson loss")
            from ..optimization.solvers import SPDHG
            opts = dict(refit_options or {})
            if self._subs is not None:     # compact buffers: nothing to lend; SparseCounts data -> SparseSPDHG
                from ..optimization.sparse_counts import SparseCounts
                loss = self.poisson_loss if isinstance(self.poisson_loss.b, SparseCounts) else self._shared_loss()
                solve = lambda x: SPDHG(self.op, loss, **opts).run(int(epochs), x0=x)
            else:
                loss = self._shared_loss()
                ws = (self.pred, self._r, self._c)
                solve = lambda x: SPDHG(self.op, loss, **opts).run(int(epochs), x0=x, workspace=ws)
        elif refit_options or refit is not None:
            raise ValueError("refit_options and refit apply to the built-in refit only (solve=None)")
        steps = int(max_steps) if n_steps is None else int(n_steps)
        f_prev, small = self.loss(x), 0
        for t in range(steps):
            info = self.step(x)
            x = solve(x)
            info["f_fit"] = self.loss(x)
            info["decrease"] = (f_prev - info["f_fit"]) / f_prev
            info["step"] = t + 1
            f_prev = info["f_fit"]
            self.history.append(info)
            if verbose:
                print(f"GN step {t + 1}: alpha {info['alpha']}, deviance {info['f0']:.6g} -> {info['f']:.6g} "
                      f"(refit {info['f_fit']:.6g}, {100 * info['decrease']:.2f} % lower), rotation median "
                      f"{np.degrees(info['rot_median']):.3f} deg, width median {np.degrees(info['sigma_median']):.3f} deg",
                      flush=True)
            if callback is not None:
                callback(t + 1, x)
            small = small + 1 if info["decrease"] < tol else 0
            if n_steps is None and small >= patience:
                break
        return x
