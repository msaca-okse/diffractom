"""SPDHG for the Poisson deviance with the counts stored sparsely (SparseCounts): only cells with counts hold data.

The deviance of the fitted cells splits into a linear term and a sum over the cells with counts:

    sum_i (w_i / g_i) [mu_i - b_i log mu_i] + const = <s, x> + sum_{i: b_i > 0} F_i((A x)_i) + const,
    s = A^T (w / g on the fitted rows),   F_i(u) = -(w_i / g_i) b_i log(u + r_i),   r_i = bg_i + eps g_i.

The linear term enters the primal step as a constant gradient (x <- max(0, x - T (z_bar + s + lam))), the cells
without counts never appear again; their dual value is fixed (that of the dense SPDHG at its optimum, w / g). The
dual step of F_i is the closed form of the list-mode SPDHG (listmode.py, Schramm & Holler 2022):

    v = y + S (A x + r);   y' = (v - sqrt(v^2 + 4 S c)) / 2,   c = (w / g) b.

Step sizes as SPDHGPoisson: S = gamma / (A 1_S) on the cells with counts, T = min_m p_m / (gamma A_m^T 1_counted)
over ALL counted cells of the subset (with or without counts, as the dense solver; so a coefficient seen only by
empty cells still moves to zero), gamma = sqrt(rho), rho "auto" = RHO_AUTO / mean(b)^2 (the mean over all counted
cells, zeros included, as the dense solver).

Memory on the GPU: per cell with counts its compact index, b, y and S (16 bytes); a compact data array of one subset's
rows (operator.subset_data_shape) and a per-subset change of y; the coefficient-sized x, z, T, s and the adjoint's
output (5 arrays). Weights, gain and background: scalars or arrays that repeat along the data (one angle's row or a
part of it, e.g. per (eta, ring)), as the dense solvers' broadcast forms; a full data-sized array would defeat the
purpose and is refused.

Start: x0 as given, or, without a positive coefficient, flat on the support with its prediction matching the fitted
counts (as OSEM); the dual of the cells with counts: the dense solver's first dual step from y = 0 at that x, for
every subset at once (the prox bounds it by the step size; the dual optimum -(w/g) b / mu(x) itself is unbounded where
the prediction is near 0 and made a refinement's refits diverge); z = A^T y. From x = 0 the empty cells' constant
gradient would pin x at 0 (measured, alumina at 0.5 deg x 0.25 deg). Iterates: not those of the dense SPDHG; the
same optimum.
"""
import time

import numpy as np
import pyopencl as cl
import pyopencl.array as clarray

from .launch import elementwise, reduction
from .pdhg_poisson import RHO_AUTO
from .prox import support_mask_to_gpu
from .sparse_counts import SparseCounts
from ..utils.arrays import as_host, check_device

MARGIN_GB = 1.5

KERNELS = r"""
inline float pv(__global const float *a, const ulong p, const ulong k, const float dflt){
    return p ? a[k % p] : dflt;
}

// cells t = 0 .. n-1 of the subset (compact index ci[t] in the subset's compact data array d = A_m x):
// y' = prox of F*, dy = y' - y
__kernel void sp_dual(__global float *y, __global float *dy, __global const float *S, __global const float *bv,
                      __global const int *ci, __global const float *d, __global const float *w, const ulong pw,
                      __global const float *g, const ulong pg, __global const float *bg, const ulong pbg,
                      const float eps, const ulong row, const ulong n)
{
    for (size_t t = get_global_id(0); t < n; t += get_global_size(0)) {
        const ulong k = (ulong)ci[t] % row;
        const float wi = pv(w, pw, k, 1.0f);
        const float si = S[t];
        float yn = y[t];                       // no step (weight 0 or a row the operator does not reach): unchanged
        if (wi != 0.0f && si != 0.0f) {
            const float gi = pv(g, pg, k, 1.0f);
            const double c = (double)wi / (double)gi * (double)bv[t];
            const double r = (double)pv(bg, pbg, k, 0.0f) + (double)eps * gi;
            const double v = (double)y[t] + (double)si * ((double)d[ci[t]] + r);
            yn = (float)(0.5 * (v - sqrt(v * v + 4.0 * (double)si * c)));
        }
        dy[t] = yn - y[t];
        y[t] = yn;
    }
}

// the start: y = -w / g (the dense SPDHG's y = 0 on the cells with counts, shifted by the constant w / g)
__kernel void sp_yinit(__global float *y, __global const int *ci, __global const float *w, const ulong pw,
                       __global const float *g, const ulong pg, const ulong row, const ulong n)
{
    for (size_t t = get_global_id(0); t < n; t += get_global_size(0)) {
        const ulong k = (ulong)ci[t] % row;
        y[t] = -pv(w, pw, k, 1.0f) / pv(g, pg, k, 1.0f);
    }
}

__kernel void sp_scatter(__global float *d, __global const float *v, __global const int *ci, const ulong n)
{
    for (size_t t = get_global_id(0); t < n; t += get_global_size(0)) d[ci[t]] = v[t];
}

// S = gamma / (A 1_S) at the cells with counts (0 where the row sum is 0 or the weight is 0)
__kernel void sp_steps(__global float *S, __global const float *d, __global const int *ci, __global const float *w,
                       const ulong pw, const float gamma, const ulong row, const ulong n)
{
    for (size_t t = get_global_id(0); t < n; t += get_global_size(0)) {
        const float rs = d[ci[t]];
        S[t] = (pv(w, pw, (ulong)ci[t] % row, 1.0f) != 0.0f && rs > 0.0f) ? gamma / rs : 0.0f;
    }
}

// a compact array of nrows rows: v = w / g (kind 0) or 1 where w != 0 (kind 1)
__kernel void sp_fill(__global float *d, __global const float *w, const ulong pw, __global const float *g,
                      const ulong pg, const int kind, const ulong row, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const ulong k = i % row;
        const float wi = pv(w, pw, k, 1.0f);
        d[i] = kind ? (wi != 0.0f ? 1.0f : 0.0f) : wi / pv(g, pg, k, 1.0f);
    }
}

__kernel void sp_update(__global float *x, __global float *z, __global const float *T, __global const float *s,
                        __global const float *dz, const float inv_p, const float lam, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const float zi = z[i] + dz[i];
        z[i] = zi;
        const float t = T[i];
        x[i] = t > 0.0f ? fmax(0.0f, x[i] - t * (zi + inv_p * dz[i] + s[i] + lam)) : 0.0f;
    }
}

__kernel void sp_tmin(__global float *T, __global const float *colsum, __global const uchar *supp, const ulong npix,
                      const float c, const int first, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const int inside = npix ? supp[i % npix] : 1;
        float t = first ? INFINITY : T[i];
        if (inside && colsum[i] > 0.0f) t = fmin(t, c / colsum[i]);
        T[i] = t;
    }
}

__kernel void sp_tfinal(__global float *T, __global float *x, __global const uchar *supp, const ulong npix,
                        const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        if (isinf(T[i])) T[i] = 0.0f;
        if ((npix && !supp[i % npix]) || x[i] < 0.0f) x[i] = 0.0f;
    }
}

__kernel void sp_ones(__global float *x, __global const uchar *supp, const ulong npix, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) x[i] = (npix ? supp[i % npix] : 1) ? 1.0f : 0.0f;
}

// partial sums of (w / g)(-b + b log(b / mu)) over the cells with counts (mu = max(A x, 0) + r)
__kernel void sp_dev(__global const float *bv, __global const int *ci, __global const float *d,
                     __global const float *w, const ulong pw, __global const float *g, const ulong pg,
                     __global const float *bg, const ulong pbg, const float eps, const ulong row, const ulong n,
                     __global double *part, __local double *loc)
{
    double acc = 0.0;
    for (size_t t = get_global_id(0); t < n; t += get_global_size(0)) {
        const ulong k = (ulong)ci[t] % row;
        const float wi = pv(w, pw, k, 1.0f);
        if (wi == 0.0f) continue;
        const float gi = pv(g, pg, k, 1.0f);
        const double mu = (double)fmax(d[ci[t]], 0.0f) + (double)pv(bg, pbg, k, 0.0f) + (double)eps * gi;
        const double b = bv[t];
        acc += (double)wi / gi * (-b + b * log(b / mu));
    }
    const size_t l = get_local_id(0);
    loc[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (size_t s = get_local_size(0) / 2; s > 0; s >>= 1) {
        if (l < s) loc[l] += loc[l + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0) part[get_group_id(0)] = loc[0];
}
"""


def _period(a, dshape, name):
    """The period of a weight, gain or background along the flattened data rows (0: None; 1: a scalar; else the
    size of the repeating pattern); ValueError for a full data-sized array. No device work (dry runs use it)."""
    if a is None:
        return 0
    shp = tuple(a.shape) if hasattr(a, "shape") else np.shape(a)
    size = int(np.prod(shp)) if len(shp) else 1
    if size == 1:
        return 1
    while len(shp) > 1 and shp[0] == 1:
        shp = shp[1:]
    tails = [tuple(dshape[j:]) for j in range(1, len(dshape))]
    if not (shp in tails or (len(shp) == 1 and shp[0] in [int(np.prod(t)) for t in tails])):
        raise ValueError(f"{name}: SparseSPDHG takes a scalar or an array that repeats along the data without the "
                         f"angle axis (shape one of {tails}, or flat), not shape {tuple(np.shape(a))}; a full "
                         f"data-sized array would defeat the sparse storage")
    return size


def _periodic(q, a, dshape, name):
    """None, a scalar, or an array that broadcasts along the trailing axes of the data without the angle axis
    (shape dshape[j:], j >= 1, leading 1s allowed; or flat of that size): (device array, period)."""
    if a is None:
        return clarray.zeros(q, 1, np.float32), 0
    h = np.asarray(a.get() if isinstance(a, clarray.Array) else a, np.float32)
    if h.size == 1:
        return clarray.to_device(q, h.ravel()), 1
    shp = h.shape
    while len(shp) > 1 and shp[0] == 1:
        shp = shp[1:]
    tails = [tuple(dshape[j:]) for j in range(1, len(dshape))]
    if not (shp in tails or (len(shp) == 1 and shp[0] in [int(np.prod(t)) for t in tails])):
        raise ValueError(f"{name}: SparseSPDHG takes a scalar or an array that repeats along the data without the "
                         f"angle axis (shape one of {tails}, or flat), not shape {h.shape}; a full data-sized array "
                         f"would defeat the sparse storage")
    return clarray.to_device(q, np.ascontiguousarray(h.ravel())), h.size


class SparseSPDHG:
    """SPDHG on SparseCounts (module docstring). operator: as SPDHGPoisson's (omega subsets); x on the GPU."""

    def __init__(self, operator, *, subsets=8, lam=0.0, support="fov", eps_counts=1e-3, rho="auto", seed=0,
                 cells="auto", tv=0.0):
        self.op = operator
        self.cells = cells    # "auto": cell lists where the operator has them (no data-sized array), False: compact rows
        self.tv = float(tv)   # TV weight: a TV block (optimization.tv_metric) updated at every subset step
        if self.tv < 0:
            raise ValueError("tv must be >= 0")
        self.queue = operator.queue
        self.subsets = operator.set_omega_subsets(subsets)
        self.M = len(self.subsets)
        self.lam = float(lam)
        self.eps_counts = float(eps_counts)
        self.rho = rho
        self.rng = np.random.default_rng(seed)
        self._last = None
        self.support_gpu = support_mask_to_gpu(self.queue, operator, support)
        src = KERNELS + "".join(_cell_variant(KERNELS, n, "d[ci[t]]") for n in ("sp_dual", "sp_steps", "sp_dev"))
        prg = cl.Program(operator.ctx, src).build()
        self.k = {n: cl.Kernel(prg, n) for n in ("sp_dual", "sp_yinit", "sp_scatter", "sp_steps", "sp_fill", "sp_update",
                                                  "sp_tmin", "sp_tfinal", "sp_ones", "sp_dev", "sp_dual_c", "sp_steps_c",
                                                  "sp_dev_c")}
        self.state = None
        self.resident_used = ("x", "z", "T")

    def _order(self):
        perm = self.rng.permutation(self.M)
        if self.M > 1 and int(perm[0]) == self._last:
            perm[[0, 1]] = perm[[1, 0]]
        self._last = int(perm[-1])
        return [int(m) for m in perm]

    def _plan(self, nnz_tot, nnz_max, nmax_rows, cells=False, device=None):
        """The memory plan (diffractom.memory.MemoryPlan; keys need_gb, free_gb, nnz): per counted cell its compact
        index, count, dual variable and dual step (4 x 4 bytes, one buffer each per subset), one subset's cell
        scratch, the prediction at one subset's cells and the tile ranges (cell lists) or one subset's compact rows,
        five coefficient arrays. Raises MemoryError when it does not fit."""
        from ..memory import MemoryPlan, device_for, fail, operator_bytes
        gb = 1024 ** 3
        op = self.op
        plan = MemoryPlan(type(self).__name__, device_for(self.queue, device), held=operator_bytes(op),
                          margin_gb=MARGIN_GB)
        plan.add("counted cells: index, count, dual, step (all subsets)", 16 * nnz_tot)
        plan.add("one subset's cell scratch", 4 * nnz_max)
        if cells:
            plan.add("prediction at one subset's cells", 4 * nnz_max)
            plan.add("cell tile ranges", 8 * (int(op.N_Omega) * (-(-int(op.My) // int(getattr(op, "cell_tile_lines", 8))))
                                              + 1))
        else:
            plan.add("one subset's prediction rows", 4 * nmax_rows * self.row)
        plan.add("coefficient arrays", 4 * int(np.prod(op.coeff_shape)), 5)
        need, free = plan.need, plan.available
        plan.update({"need_gb": need / gb, "free_gb": free / gb, "nnz": int(nnz_tot)})
        self.memory_plan = plan
        if not plan.fits:
            raise fail(plan, f"{type(self).__name__} needs {need / gb:.2f} GB, {free / gb:.2f} GB free after a "
                             f"{MARGIN_GB} GB margin\n{plan.table()}")
        return plan

    def _subset_nnz(self, b):
        return [int(sum(b.indptr[a + 1] - b.indptr[a] for a in s_)) for s_ in self.subsets]

    def plan_memory(self, x0=None, b=None, weights=None, gain=None, background=None, device=None):
        """The MemoryPlan of a run on the SparseCounts b, without allocating or running anything
        (diffractom.memory); device: a Device or GPU name. A plan that does not fit is returned (plan.fits False)."""
        from ..memory import dry
        if not isinstance(b, SparseCounts):
            raise ValueError("plan_memory of a sparse solver needs b as SparseCounts")
        self.row = b.row
        nnz = self._subset_nnz(b)
        dshape = tuple(self.op.data_shape)
        cells = self.cells == "auto" and _cells_ok(self.op, _period(weights, dshape, "weights") or 1,
                                                   _period(gain, dshape, "gain") or 1, b.row)
        return dry(lambda: self._plan(sum(nnz), max(1, max(nnz)), max(len(s_) for s_ in self.subsets), cells, device))

    def run(self, x0, b, n_epochs, *, weights=None, gain=None, background=None, verbose=0, callback=None):
        """x0: (K, Ny, Nx) NumPy or pyopencl; b: SparseCounts (or a dense array, converted). Returns x like x0.
        final_f: the deviance on the fitted angles (that of PoissonTerm / SPDHGPoisson, comparable)."""
        t0 = time.perf_counter()
        op, q, k = self.op, self.queue, self.k
        cshape, dshape = tuple(op.coeff_shape), tuple(op.data_shape)
        if not isinstance(b, SparseCounts):
            b = SparseCounts.from_dense(as_host(b, dshape, "b"))
        if b.shape[0] != dshape[0] or b.row != int(np.prod(dshape[1:])):
            raise ValueError(f"b has shape {b.shape}, the operator's data {dshape}")
        row = self.row = b.row
        w, pw = _periodic(q, weights, dshape, "weights")
        g, pg = _periodic(q, gain, dshape, "gain")
        bg, pbg = _periodic(q, background, dshape, "background")
        if pw == 0:
            w = clarray.to_device(q, np.ones(1, np.float32))
            pw = 1
        if pg == 0:
            g = clarray.to_device(q, np.ones(1, np.float32))
            pg = 1
        per = (w.data, np.uint64(pw), g.data, np.uint64(pg), bg.data, np.uint64(pbg))
        eps = np.float32(self.eps_counts)
        on_gpu = isinstance(x0, clarray.Array)

        # the cells with counts, subset by subset (compact indices)
        ents = [b.subset_entries(s_) for s_ in self.subsets]
        off = np.concatenate([[0], np.cumsum([len(e[0]) for e in ents])]).astype(np.int64)
        nnz_max = max(1, int(max(len(e[0]) for e in ents)))
        nmax = max(len(s_) for s_ in self.subsets)
        use_cells = self.cells == "auto" and _cells_ok(op, pw, pg, row)
        self.used_cells = use_cells
        self._plan(int(off[-1]), nnz_max, nmax, use_cells)
        # per subset: compact indices, counts, dual variable, dual steps (separate buffers: kernels take no offsets)
        ci = [clarray.to_device(q, e[0] if len(e[0]) else np.zeros(1, np.int32)) for e in ents]
        bv = [clarray.to_device(q, e[1] if len(e[1]) else np.zeros(1, np.float32)) for e in ents]
        y = [clarray.zeros(q, max(1, len(e[0])), np.float32) for e in ents]
        S = [clarray.empty(q, max(1, len(e[0])), np.float32) for e in ents]
        dy = clarray.empty(q, nnz_max, np.float32)
        if use_cells:             # the prediction at the cells with counts only (b.subset_entries' order = the cells')
            from ..operators.cells import cell_list
            cells = cell_list(b, op)
            dbuf = clarray.empty(q, nnz_max, np.float32)
            sub = lambda m: dbuf
            cp = int(op.N_seg)
            wpat, gpat = np.resize(w.get(), cp), np.resize(g.get(), cp)
            wg_d = clarray.to_device(q, (wpat / gpat).astype(np.float32))
            one_d = clarray.to_device(q, (wpat != 0).astype(np.float32))
            fwd = lambda xx, d, m: op.direct_cells_cl(xx, cells, d, subset=m)
            kc = lambda name: k[name + "_c"]
        else:
            dbuf = clarray.empty(q, nmax * row, np.float32)
            sub = lambda m: dbuf[:len(self.subsets[m]) * row].reshape(op.subset_data_shape(m))
            fwd = lambda xx, d, m: op.direct_cl(xx, d, subset=m)
            kc = lambda name: k[name]
        seg = lambda a, m: a[m]

        def back(v, nm, m, out):
            """out = A_m^T (v at the subset's cells with counts)."""
            if use_cells:
                return op.adjoint_cells_cl(v, cells, out, subset=m)
            d = sub(m)
            d.fill(0.0)
            if nm:
                g1, n1 = elementwise(nm)
                k["sp_scatter"](q, g1, None, d.data, v.data, ci[m].data, n1)
            return op.adjoint_cl(d, out, subset=m)

        n = int(np.prod(cshape))
        gx, nx = elementwise(n)
        x = check_device(x0, cshape, "x0") if on_gpu else clarray.to_device(q, as_host(x0, cshape, "x0"))
        z = clarray.zeros(q, cshape, np.float32)
        T = clarray.empty(q, cshape, np.float32)
        s = clarray.zeros(q, cshape, np.float32)
        dz = clarray.empty(q, cshape, np.float32)
        supp = self.support_gpu.data if self.support_gpu is not None else clarray.zeros(q, 1, np.uint8).data
        npx = np.uint64(op.Nx * op.Ny if self.support_gpu is not None and len(cshape) == 3 else 0)

        # rho, steps, s, T
        nfit = sum(len(s_) for s_ in self.subsets)
        wh = np.resize(w.get(), row)
        counted = nfit * int(np.count_nonzero(wh))
        bsum = float(sum(float(np.where(np.resize(wh, row)[e[0] % row] != 0, e[1], 0).sum()) for e in ents))
        mean_b = bsum / max(counted, 1)
        rho = (RHO_AUTO / mean_b ** 2 if mean_b > 0 else 1.0) if self.rho == "auto" else float(self.rho)
        self.rho_used = rho
        gamma = np.float32(np.sqrt(rho))
        p = 1.0 / self.M
        k["sp_ones"](q, gx, None, dz.data, supp, npx, nx)          # dz = 1_S
        for m in range(self.M):
            d = sub(m)
            fwd(dz, d, m)
            nm = int(off[m + 1] - off[m])
            if nm:
                g1, n1 = elementwise(nm)
                kc("sp_steps")(q, g1, None, seg(S, m).data, d.data, seg(ci, m).data, w.data, np.uint64(pw), gamma,
                               np.uint64(row), n1)
        for m in range(self.M):
            if use_cells:
                op.adjoint_cells_cl(wg_d, cells, dz, subset=m, periodic=True)                    # w / g
                s += dz
                op.adjoint_cells_cl(one_d, cells, dz, subset=m, periodic=True)                   # 1 counted
            else:
                d = sub(m)
                gd, nd = elementwise(d.size)
                k["sp_fill"](q, gd, None, d.data, *per[:4], np.int32(0), np.uint64(row), nd)       # w / g
                op.adjoint_cl(d, dz, subset=m)
                s += dz
                k["sp_fill"](q, gd, None, d.data, *per[:4], np.int32(1), np.uint64(row), nd)       # 1 counted
                op.adjoint_cl(d, dz, subset=m)
            k["sp_tmin"](q, gx, None, T.data, dz.data, supp, npx, np.float32(p / gamma), np.int32(m == 0), nx)
        k["sp_tfinal"](q, gx, None, T.data, x.data, supp, npx, nx)
        tvb = None
        if getattr(self, "tv", 0.0) > 0:
            # the TV block in every step: the data blocks keep (1 - TV_SHARE) of the step condition (S scaled), the TV
            # block TV_SHARE (its dual step s = 0.99 TV_SHARE / (4 max(T_j + T_j')), as PDHGPoisson)
            from .tv_metric import metric_tv_for, TV_SAFETY
            from .pdhg_poisson import TV_SHARE
            tvb = metric_tv_for(op, cshape, self.tv)
            for m in range(self.M):
                if int(off[m + 1] - off[m]):
                    S[m] *= np.float32(1.0 - TV_SHARE)
            from pyopencl.elementwise import ElementwiseKernel
            u_old = clarray.zeros(q, cshape, np.float32)
            s_tv = clarray.empty(q, cshape, np.float32)
            tv_shift = ElementwiseKernel(q.context, "float *o, const float *s, const float *u, float *uo",
                                         "o[i] = s[i] + 2.0f * u[i] - uo[i]; uo[i] = u[i]", "sp_tv_shift")
        # the start. x0 without a positive coefficient: x flat on the support, its prediction matching the fitted
        # counts, sum (w/g)(A x) = sum (w/g)(b - bg) (as OSEM's flat start; from x = 0 the empty cells' constant
        # gradient would pin x at 0 while the dual of the cells with counts builds up). The dual of the cells with
        # counts: one dual step from the dense solver's y = 0 at x (shifted: -w/g), every subset at once; z = A^T y0.
        self.flat_start = None
        if not float(clarray.max(x).get()) > 0.0:
            gh_ = np.resize(g.get().astype(np.float64), row)
            wg_ = np.resize(w.get().astype(np.float64), row) / gh_
            bg_ = np.resize(bg.get().astype(np.float64), row) if pbg else np.zeros(row)
            num = sum(float((wg_[e[0] % row] * e[1]).sum()) for e in ents) - nfit * float((wg_ * bg_).sum())
            k["sp_ones"](q, gx, None, dz.data, supp, npx, nx)
            den = float(clarray.dot(s, dz, dtype=np.float64).get())
            if num > 0 and den > 0:
                self.flat_start = num / den
                x.set((dz.get() * np.float32(self.flat_start)).reshape(cshape))
        warm = bool(float(clarray.max(x).get()) > 0.0)
        self.warm_start = warm
        for m in range(self.M):
            nm = int(off[m + 1] - off[m])
            if not nm:
                continue
            g1, n1 = elementwise(nm)
            d = sub(m)
            k["sp_yinit"](q, g1, None, y[m].data, ci[m].data, *per[:4], np.uint64(row), n1)
            if warm:     # the dense solver's first dual step from y = 0, for every subset at once (bounded by S)
                fwd(x, d, m)
                kc("sp_dual")(q, g1, None, y[m].data, dy.data, S[m].data, bv[m].data, ci[m].data, d.data, *per, eps,
                              np.uint64(row), n1)
            back(y[m], nm, m, dz)
            z += dz
        t_setup = time.perf_counter() - t0

        self.iter_stats = []
        inv_p = np.float32(self.M)
        lam = np.float32(self.lam)
        for e in range(int(n_epochs)):
            for m in self._order():
                d = sub(m)
                fwd(x, d, m)
                nm = int(off[m + 1] - off[m])
                if nm:
                    g1, n1 = elementwise(nm)
                    kc("sp_dual")(q, g1, None, seg(y, m).data, dy.data, seg(S, m).data, seg(bv, m).data,
                                  seg(ci, m).data, d.data, *per, eps, np.uint64(row), n1)
                back(dy, nm, m, dz)
                if tvb is None:
                    k["sp_update"](q, gx, None, x.data, z.data, T.data, s.data, dz.data, inv_p, lam, nx)
                    continue
                # TV: q <- proj(q + s D x), u = D^T q; the primal step adds u + (u - u_old) (extrapolated, p = 1)
                tvb.dual_step(x, T, TV_SAFETY * TV_SHARE)
                tv_shift(s_tv, s, tvb.adjoint(), u_old)          # u_old: D^T q of the previous step (kept)
                k["sp_update"](q, gx, None, x.data, z.data, T.data, s_tv.data, dz.data, inv_p, lam, nx)
            q.finish()
            st = {"epoch": e + 1, "time": time.perf_counter() - t0}
            self.iter_stats.append(st)
            if verbose:
                print(f"[sparse spdhg epoch {e + 1}] {st['time']:.1f} s", flush=True)
            if callback is not None and callback(e + 1, x, st):
                break
        self._s, self._ents = s, (ci, bv, off, per, eps, sub, seg, fwd, kc)
        gh, bgh = np.resize(g.get().astype(np.float64), row), (np.resize(bg.get().astype(np.float64), row) if pbg
                                                                else np.zeros(row))
        self._const = nfit * float((wh.astype(np.float64) / gh * (bgh + self.eps_counts * gh)).sum())
        self.final_f = self._deviance(x)
        self.timing = {"setup_s": t_setup, "total_s": time.perf_counter() - t0}
        self._s = self._ents = None        # free the device buffers (the solver object may live on)
        self.state = None
        return x if on_gpu else x.get()

    def _deviance(self, x):
        """sum over the fitted cells of (w/g)(mu - b + b log(b / mu)) (PoissonTerm.deviance): <s, x> + the constant
        sum of (w/g)(bg + eps g) + the cells with counts."""
        return float(clarray.dot(self._s, x, dtype=np.float64).get()) + self._const + self._nz_part(x)

    def _nz_part(self, x):
        q, op, k = self.queue, self.op, self.k
        ci, bv, off, per, eps, sub, seg, fwd, kc = self._ents
        tot = 0.0
        for m in range(self.M):
            nm = int(off[m + 1] - off[m])
            if not nm:
                continue
            d = sub(m)
            fwd(x, d, m)
            rg, rl, rn, ng = reduction(nm)
            part = clarray.empty(q, ng, np.float64)
            kc("sp_dev")(q, rg, rl, seg(bv, m).data, seg(ci, m).data, d.data, *per, eps, np.uint64(self.row), rn,
                        part.data, cl.LocalMemory(8 * rl[0]))
            tot += float(part.get().sum())
        return tot


EM_KERNELS = r"""
inline float pv(__global const float *a, const ulong p, const ulong k, const float dflt){
    return p ? a[k % p] : dflt;
}
// the EM ratio at the cells with counts: r = (w/g) b / mu, mu = max(A x, 0) + bg + eps g
__kernel void em_ratio_nz(__global float *r, __global const float *bv, __global const int *ci, __global const float *d,
                          __global const float *w, const ulong pw, __global const float *g, const ulong pg,
                          __global const float *bg, const ulong pbg, const float eps, const ulong row, const ulong n)
{
    for (size_t t = get_global_id(0); t < n; t += get_global_size(0)) {
        const ulong k = (ulong)ci[t] % row;
        const float gi = pv(g, pg, k, 1.0f);
        const float mu = fmax(d[ci[t]], 0.0f) + pv(bg, pbg, k, 0.0f) + eps * gi;
        r[t] = pv(w, pw, k, 1.0f) / gi * bv[t] / mu;
    }
}
// the same on the angle-ordered device copy of the cells with counts (sparse_counts.device_copy), shared by every
// subset split: entry t of subset m (angles rows[0..nr-1], running counts off) -> its b and compact index
inline long sh_ent(__global const long *off, const long nr, __global const int *rows, __global const long *indptr,
                   __global const int *idx, const long t, const ulong row, long *e_out, ulong *k_out)
{
    long lo = 0, hi = nr;
    while (hi - lo > 1) { const long mid = (lo + hi) >> 1; if (off[mid] <= t) lo = mid; else hi = mid; }
    const long e = indptr[rows[lo]] + (t - off[lo]);
    *e_out = e; *k_out = (ulong)idx[e];
    return lo * (long)row + (long)idx[e];
}
__kernel void em_ratio_sh(__global float *r, __global const long *off, const long nr, __global const int *rows,
                          __global const long *indptr, __global const int *idx, __global const float *val,
                          __global const float *d, __global const float *w, const ulong pw, __global const float *g,
                          const ulong pg, __global const float *bg, const ulong pbg, const float eps, const ulong row,
                          const ulong n)
{
    for (size_t t = get_global_id(0); t < n; t += get_global_size(0)) {
        long e; ulong k;
        const long ct = sh_ent(off, nr, rows, indptr, idx, (long)t, row, &e, &k);
        const float gi = pv(g, pg, k, 1.0f);
        const float mu = fmax(d[ct], 0.0f) + pv(bg, pbg, k, 0.0f) + eps * gi;
        r[t] = pv(w, pw, k, 1.0f) / gi * val[e] / mu;
    }
}
__kernel void em_scatter_sh(__global float *d, __global const float *r, __global const long *off, const long nr,
                            __global const int *rows, __global const long *indptr, __global const int *idx,
                            const ulong row, const ulong n)
{
    for (size_t t = get_global_id(0); t < n; t += get_global_size(0)) {
        long e; ulong k;
        d[sh_ent(off, nr, rows, indptr, idx, (long)t, row, &e, &k)] = r[t];
    }
}
__kernel void em_dev_sh(__global const long *off, const long nr, __global const int *rows,
                        __global const long *indptr, __global const int *idx, __global const float *val,
                        __global const float *d, __global const float *w, const ulong pw, __global const float *g,
                        const ulong pg, __global const float *bg, const ulong pbg, const float eps, const ulong row,
                        const ulong n, __global double *part, __local double *loc)
{
    double acc = 0.0;
    for (size_t t = get_global_id(0); t < n; t += get_global_size(0)) {
        long e; ulong k;
        const long ct = sh_ent(off, nr, rows, indptr, idx, (long)t, row, &e, &k);
        const float wi = pv(w, pw, k, 1.0f);
        if (wi == 0.0f) continue;
        const float gi = pv(g, pg, k, 1.0f);
        const double mu = (double)fmax(d[ct], 0.0f) + (double)pv(bg, pbg, k, 0.0f) + (double)eps * gi;
        const double b = val[e];
        acc += (double)wi / gi * (-b + b * log(b / mu));
    }
    const size_t l = get_local_id(0);
    loc[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (size_t s = get_local_size(0) / 2; s > 0; s >>= 1) {
        if (l < s) loc[l] += loc[l + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0) part[get_group_id(0)] = loc[0];
}
// x = x back / (sens + lam) where sens > 0, x unchanged where sens = 0 (as OSEM), 0 outside the support
__kernel void em_update(__global float *x, __global const float *back, __global const float *sens,
                        __global const uchar *supp, const ulong npix, const float lam, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const int inside = npix ? supp[i % npix] : 1;
        const float s = sens[i] + lam;
        x[i] = !inside ? 0.0f : (sens[i] > 0.0f ? x[i] * back[i] / s : x[i]);
    }
}
"""


def _cell_variant(src, name, pattern="d[ct]"):
    """The kernel `name` of src with the prediction read at the entry t (a cell vector: operator.direct_cells_cl) instead
    of at the compact data index; named name + "_c"."""
    i = src.index("__kernel void " + name + "(")
    j = src.index("\n}\n", i) + 3
    return src[i:j].replace(name + "(", name + "_c(", 1).replace(pattern, "d[t]")


EM_KERNELS_CELLS = EM_KERNELS + _cell_variant(EM_KERNELS, "em_ratio_sh") + _cell_variant(EM_KERNELS, "em_dev_sh")


def _cells_ok(op, pw, pg, row):
    """Whether op evaluates cell lists (direct_cells_cl) for weights and gain that repeat along every detector line
    (period dividing N_seg: one pattern per (eta, ring), as the cell adjoint's periodic form needs)."""
    if not hasattr(op, "direct_cells_cl"):
        return False
    if getattr(op, "pf_mode", None) not in ("sparse", "generated", "spots"):
        return False
    if getattr(op, "pf_mode", None) == "spots" and not (hasattr(op, "_spots_cells") or hasattr(op, "_spots_cells_global")):
        return False
    if getattr(op, "projector", "native") not in ("native", "fft") or getattr(op, "multi_phase", False):
        return False
    cp = int(getattr(op, "N_seg", 0))
    return cp > 0 and row % cp == 0 and all(p in (0, 1) or cp % p == 0 for p in (pw, pg))


class SparseOSEM(SparseSPDHG):
    """Ordered-subsets EM (Poisson; MLEM with one subset) on SparseCounts: x <- x A_m^T(r) / (A_m^T(w/g) + lam / M),
    r = (w/g) b / mu on the cells with counts of subset m (zero elsewhere: EM needs nothing from the empty cells but
    the sensitivity A_m^T(w/g), which does not depend on the data). The same iterates as OSEM(op, Poisson(b)) up to
    float rounding and the subset order. No step size: at fine binning (alumina, 0.5 deg x 0.25 deg) 20 epochs of EM beat 20 of SPDHG with
    its automatic rho (held-out 5.79 vs 6.69 per point).

    Memory: per cell with counts its index and b (8 bytes, the angle-ordered copy shared with the refiner and every
    subset split) and one subset's ratio (4 bytes); one subset's compact
    data array; x, the back projection and the M subset sensitivities (stored when they fit, else recomputed)."""

    def __init__(self, operator, *, subsets=8, lam=0.0, support="fov", eps_counts=1e-3, seed=0, cells="auto",
                 tv=0.0, tv_niter=20):
        super().__init__(operator, subsets=subsets, lam=lam, support=support, eps_counts=eps_counts, seed=seed,
                         cells=cells)
        # TV (EM-TV as OSEMPoisson): after the EM step, the proximal step of tv / M TV in the EM metric
        self.tv, self.tv_niter = float(tv), int(tv_niter)
        if self.tv < 0:
            raise ValueError("tv must be >= 0")
        self.compact, self.data_storage = True, "float32"          # for OSEM.resolved
        prg = cl.Program(operator.ctx, EM_KERNELS_CELLS).build()
        self.k.update({n: cl.Kernel(prg, n) for n in ("em_ratio_nz", "em_update", "em_ratio_sh", "em_scatter_sh",
                                                         "em_dev_sh", "em_ratio_sh_c", "em_dev_sh_c")})
        self.cells = cells    # "auto": cell lists where the operator has them (no data-sized array), False: compact rows

    def _tv_setup(self, cshape):
        """The TV step of EM-TV (as OSEMPoisson): MetricTV of weight tv / M, buffers x_EM and the metric E, and the
        kernel that writes both from the EM step."""
        from pyopencl.elementwise import ElementwiseKernel
        from .tv_metric import MetricTV
        q = self.queue
        if len(cshape) != 3:
            from .tv_metric import local_metric_tv
            tvm = local_metric_tv(self.op, self.tv / self.M, self.tv_niter)
        else:
            tvm = MetricTV(q, cshape, self.tv / self.M, self.tv_niter)
        em_metric = ElementwiseKernel(
            q.context, "float *xem, float *E, const float *x, const float *num, const float *den, "
                       "const unsigned char *mask, unsigned long pm, float lam, float xmin",
            "const int ok = pm ? mask[i % pm] : 1; const float d = den[i] + lam; const float xi = x[i]; "
            "xem[i] = !ok ? 0.0f : (d > 0.0f ? fmax(0.0f, xi * num[i] / d) : xi); "
            "E[i] = (ok && d > 0.0f) ? fmax(xi, xmin) / d : 0.0f", "sparse_osem_em_metric")
        return tvm, clarray.empty(q, cshape, np.float32), clarray.empty(q, cshape, np.float32), em_metric

    def _osem_plan(self, b, nnz, nmax, n, have_copy, cells, device=None):
        """The memory plan of an EM run (MemoryPlan; keys need_gb, free_gb, nnz, sensitivities_stored): the
        angle-ordered device copy of the counted cells (unless already on b), one subset's EM ratio, the prediction at
        one subset's cells and the tile ranges (cell lists) or one subset's compact rows, x, the back-projection and a
        spare, with TV its six arrays, and as many subset sensitivities as fit. Raises MemoryError when the rest does
        not fit or a buffer exceeds the device's largest."""
        from ..memory import MemoryPlan, device_for, fail, operator_bytes
        gb = 1024 ** 3
        op = self.op
        plan = MemoryPlan("SparseOSEM", device_for(self.queue, device), held=operator_bytes(op), margin_gb=MARGIN_GB)
        if not have_copy:
            plan.add("counted cells by angle (indptr, cells)", 16 * (b.shape[0] + 1) + 8 * b.nnz)
        plan.add("one subset's EM ratio", 4 * max(nnz + [1]))
        if cells:
            plan.add("prediction at one subset's cells", 4 * max(nnz + [1]))
            plan.add("cell tile ranges", 8 * (b.shape[0] * (-(-int(op.My) // int(getattr(op, "cell_tile_lines", 8)))) + 1))
        else:
            plan.add("one subset's prediction rows", 4 * nmax * self.row)
        plan.add("coefficient arrays (x, back-projection, spare)", 4 * n, 3)
        if self.tv > 0:
            plan.add("TV arrays (x_EM, metric, dual)", 4 * n, 6)
        base, free = plan.need, plan.available
        n_keep = int(max(0, min(self.M, (free - base) // (4 * n))))
        plan.add("stored subset sensitivities", 4 * n, n_keep)
        plan.update({"need_gb": plan.need / gb, "free_gb": free / gb, "nnz": int(sum(nnz)), "sensitivities_stored": n_keep})
        self.memory_plan = plan
        big = [x for x in plan.problems() if "largest buffer" in x]
        if base > free or big:
            raise fail(plan, f"SparseOSEM needs {base / gb:.2f} GB, {free / gb:.2f} GB free after a {MARGIN_GB} GB "
                             f"margin{'; ' + '; '.join(big) if big else ''}\n{plan.table()}")
        return plan

    def plan_memory(self, x0=None, b=None, weights=None, gain=None, background=None, device=None):
        """The MemoryPlan of an EM run on the SparseCounts b, without allocating or running anything
        (diffractom.memory); device: a Device or GPU name. A plan that does not fit is returned (plan.fits False)."""
        from ..memory import dry
        if not isinstance(b, SparseCounts):
            raise ValueError("plan_memory of a sparse solver needs b as SparseCounts")
        self.row = b.row
        dshape = tuple(self.op.data_shape)
        have_copy = int(self.op.ctx.int_ptr) in b.__dict__.get("_device_by_angle", {})
        cells = self.cells == "auto" and _cells_ok(self.op, _period(weights, dshape, "weights") or 1,
                                                   _period(gain, dshape, "gain") or 1, b.row)
        return dry(lambda: self._osem_plan(b, self._subset_nnz(b), max(len(s_) for s_ in self.subsets),
                                           int(np.prod(self.op.coeff_shape)), have_copy, cells, device))

    def run(self, x0, b, n_epochs, *, weights=None, gain=None, background=None, start_floor=0.01, verbose=0,
            callback=None):
        """x0 (K, Ny, Nx) NumPy or pyopencl; without a positive coefficient: flat, its prediction matching the fitted
        counts; else every allowed coefficient at least start_floor x the median of the positive ones (EM cannot move
        a zero). b: SparseCounts (or dense, converted). Returns x like x0; final_f: the deviance on the fitted
        angles."""
        t0 = time.perf_counter()
        op, q, k = self.op, self.queue, self.k
        cshape, dshape = tuple(op.coeff_shape), tuple(op.data_shape)
        if not isinstance(b, SparseCounts):
            b = SparseCounts.from_dense(as_host(b, dshape, "b"))
        if b.shape[0] != dshape[0] or b.row != int(np.prod(dshape[1:])):
            raise ValueError(f"b has shape {b.shape}, the operator's data {dshape}")
        row = self.row = b.row
        w, pw = _periodic(q, weights, dshape, "weights")
        g, pg = _periodic(q, gain, dshape, "gain")
        bg, pbg = _periodic(q, background, dshape, "background")
        if pw == 0:
            w, pw = clarray.to_device(q, np.ones(1, np.float32)), 1
        if pg == 0:
            g, pg = clarray.to_device(q, np.ones(1, np.float32)), 1
        per = (w.data, np.uint64(pw), g.data, np.uint64(pg), bg.data, np.uint64(pbg))
        eps = np.float32(self.eps_counts)
        on_gpu = isinstance(x0, clarray.Array)
        from .sparse_counts import device_copy, subset_offsets
        have_copy = int(q.context.int_ptr) in b.__dict__.get("_device_by_angle", {})
        nnz = [int(sum(b.indptr[a + 1] - b.indptr[a] for a in s_)) for s_ in self.subsets]
        nmax = max(len(s_) for s_ in self.subsets)
        n = int(np.prod(cshape))
        use_cells = self.cells == "auto" and _cells_ok(op, pw, pg, row)
        self.used_cells = use_cells
        cp = int(getattr(op, "N_seg", row))
        n_keep = self._osem_plan(b, nnz, nmax, n, have_copy, use_cells)["sensitivities_stored"]
        # the cells with counts on the device: ONE angle-ordered copy kept on b (sparse_counts.device_copy), shared
        # with the refiner and every subset split (the refits of a refinement reuse it: no upload per run); per
        # subset only its angles and the running counts of their cells
        indptr_d, idx_d, val_d = device_copy(b, q)
        ents = [(clarray.to_device(q, subset_offsets(b, s_)), np.int64(len(s_)),
                 clarray.to_device(q, np.asarray(s_, np.int32))) for s_ in self.subsets]
        ent = lambda m: (ents[m][0].data, ents[m][1], ents[m][2].data, indptr_d.data, idx_d.data)
        rr = clarray.empty(q, max(nnz + [1]), np.float32)
        if use_cells:             # the prediction at the cells with counts only: no data-sized array
            from ..operators.cells import cell_list
            cells = cell_list(b, op)
            dbuf = clarray.empty(q, max(nnz + [1]), np.float32)
            sub = lambda m: dbuf
            wg_pat = (np.resize(w.get(), cp) / np.resize(g.get(), cp)).astype(np.float32)
            wg_d = clarray.to_device(q, wg_pat)
        else:
            dbuf = clarray.empty(q, nmax * row, np.float32)
            sub = lambda m: dbuf[:len(self.subsets[m]) * row].reshape(op.subset_data_shape(m))
        gx, nx = elementwise(n)
        x = check_device(x0, cshape, "x0") if on_gpu else clarray.to_device(q, as_host(x0, cshape, "x0"))
        back = clarray.empty(q, cshape, np.float32)
        spare = clarray.empty(q, cshape, np.float32)
        supp = self.support_gpu.data if self.support_gpu is not None else clarray.zeros(q, 1, np.uint8).data
        npx = np.uint64(op.Nx * op.Ny if self.support_gpu is not None and len(cshape) == 3 else 0)

        def sensitivity(m, out):
            if use_cells:
                return op.adjoint_cells_cl(wg_d, cells, out, subset=m, periodic=True)
            d = sub(m)
            gd, nd = elementwise(d.size)
            k["sp_fill"](q, gd, None, d.data, *per[:4], np.int32(0), np.uint64(row), nd)
            op.adjoint_cl(d, out, subset=m)
            return out
        sens = [sensitivity(m, clarray.empty(q, cshape, np.float32)) for m in range(n_keep)]
        sens_m = lambda m: sens[m] if m < n_keep else sensitivity(m, spare)

        # start
        nfit = sum(len(s_) for s_ in self.subsets)
        gh = np.resize(g.get().astype(np.float64), row)
        wg = np.resize(w.get().astype(np.float64), row) / gh
        bgh = np.resize(bg.get().astype(np.float64), row) if pbg else np.zeros(row)
        k["sp_ones"](q, gx, None, back.data, supp, npx, nx)              # 1_S
        xh = x.get().ravel()
        inside = back.get().ravel() > 0
        xh = np.where(inside, np.maximum(xh, 0), 0).astype(np.float32)
        self.flat_start = None
        if not (xh > 0).any():
            num = sum(float((wg[b.indices[b.indptr[a]:b.indptr[a + 1]]] * b.values[b.indptr[a]:b.indptr[a + 1]]).sum())
                      for s_ in self.subsets for a in s_) - nfit * float((wg * bgh).sum())   # angle by angle (no 2^31 limit)
            den = sum(float(clarray.dot(sens_m(m), back, dtype=np.float64).get()) for m in range(self.M))
            if num > 0 and den > 0:
                self.flat_start = num / den
                xh = np.where(inside, np.float32(self.flat_start), 0).astype(np.float32)
        elif start_floor:
            fl = float(start_floor) * float(np.median(xh[xh > 0]))
            xh = np.where(inside, np.maximum(xh, fl), 0).astype(np.float32)
        x.set(xh.reshape(cshape))
        lam = np.float32(self.lam / self.M)
        tvm = None
        if self.tv > 0:
            tvm, xem, E, em_metric = self._tv_setup(cshape)
            xmin = np.float32(1e-3 * float(xh[inside].mean()) if inside.any() else 0.0)
            supp_a = self.support_gpu if self.support_gpu is not None else clarray.zeros(q, 1, np.uint8)

        def update(m):
            if tvm is None:
                k["em_update"](q, gx, None, x.data, back.data, sens_m(m).data, supp, npx, lam, nx)
                return
            em_metric(xem, E, x, back, sens_m(m), supp_a, npx, lam, xmin)
            tvm.prox(x, xem, None, E, keep=True)
        self.iter_stats = []
        for ep in range(int(n_epochs)):
            for m in (self.rng.permutation(self.M) if self.M > 1 else [0]):
                m = int(m)
                d = sub(m)
                if use_cells:
                    op.direct_cells_cl(x, cells, d, subset=m)
                    if nnz[m]:
                        g1, n1 = elementwise(nnz[m])
                        k["em_ratio_sh_c"](q, g1, None, rr.data, *ent(m), val_d.data, d.data, *per, eps,
                                           np.uint64(row), n1)
                    op.adjoint_cells_cl(rr, cells, back, subset=m)
                    update(m)
                    continue
                op.direct_cl(x, d, subset=m)
                if nnz[m]:
                    g1, n1 = elementwise(nnz[m])
                    k["em_ratio_sh"](q, g1, None, rr.data, *ent(m), val_d.data, d.data, *per, eps,
                                     np.uint64(row), n1)
                d.fill(0.0)
                if nnz[m]:
                    k["em_scatter_sh"](q, g1, None, d.data, rr.data, *ent(m), np.uint64(row), n1)
                op.adjoint_cl(d, back, subset=m)
                update(m)
            q.finish()
            st = {"epoch": ep + 1, "time": time.perf_counter() - t0}
            self.iter_stats.append(st)
            if verbose:
                print(f"[sparse osem epoch {ep + 1}] {st['time']:.1f} s", flush=True)
            if callback is not None and callback(ep + 1, x, st):
                break
        # final deviance: <s, x> + const + the cells with counts (as SparseSPDHG)
        s = clarray.zeros(q, cshape, np.float32)
        for m in range(self.M):
            s += sens_m(m)
        self._s, self._ents = s, (ent, val_d, None, per, eps, sub, cells if use_cells else None)
        self._off = np.concatenate([[0], np.cumsum(nnz)])
        self._const = nfit * float((wg * (bgh + self.eps_counts * gh)).sum())
        self.final_f = float(clarray.dot(s, x, dtype=np.float64).get()) + self._const + self._nz_part_em(x)
        self.timing = {"total_s": time.perf_counter() - t0}
        self._s = self._ents = None
        return x if on_gpu else x.get()

    def _nz_part_em(self, x):
        q, op, k = self.queue, self.op, self.k
        ent, val_d, _, per, eps, sub, cells = self._ents
        tot = 0.0
        for m in range(self.M):
            nm = int(self._off[m + 1] - self._off[m])
            if not nm:
                continue
            d = sub(m)
            if cells is not None:
                op.direct_cells_cl(x, cells, d, subset=m)
            else:
                op.direct_cl(x, d, subset=m)
            rg, rl, rn, ng = reduction(nm)
            part = clarray.empty(q, ng, np.float64)
            k["em_dev_sh_c" if cells is not None else "em_dev_sh"](q, rg, rl, *ent(m), val_d.data, d.data, *per, eps, np.uint64(self.row), rn,
                           part.data, cl.LocalMemory(8 * rl[0]))
            tot += float(part.get().sum())
        return tot
