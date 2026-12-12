"""The Poisson likelihood problem of FISTAPoisson solved with the primal-dual hybrid gradient method of Chambolle &
Pock (2011) with the diagonal preconditioning of Pock & Chambolle (2011) (PDHGPoisson).

    min_x  sum_i s_i [mu_i' - b_i log mu_i'] + lam sum(x),  x >= 0 (in the support),   mu' = A x + bg + eps_counts g,
    s = w / g

Iteration (theta = 1):
    y     <- prox_{Sigma F*}(y + Sigma A x_bar)                  (closed form, one quadratic root per data point)
    x_new <- max(0, x - T (A^T y + lam))
    x_bar <- 2 x_new - x

with T_j = tau0 / (A^T 1)_j (column sums) and Sigma_i = sigma0 / (A 1_S)_i (row sums), tau0 sigma0 = 1 (rho = sigma0 /
tau0 balances the primal and dual steps). The dual step handles the likelihood's barrier at mu = 0 exactly, so there
is no line search and no Lipschitz constant; a positive multiple of the transpose as the adjoint cancels in T A^T.

loss="least_squares": F_i(z) = w_i / 2 (z + bg_i - b_i)^2 instead (gain and eps_counts unused), dual step
    y <- (v - Sigma (b - bg)) / (1 + Sigma / w),  v = y + Sigma A x_bar.

loss="huber": F_i(z) = w_i h_delta(z + bg_i - b_i) (quadratic up to |r| = delta, linear beyond): the least-squares
    dual step, then y clipped to [-w delta, w delta] (the domain of the conjugate).

tv > 0: + tv sum_k TV(x_k) (the isotropic total variation of every orientation's image, as in SPDHGPoisson:
    differences between free coefficients, T > 0 at both ends) as a second dual block q = (qx, qy), |q| <= tv:
    q <- proj(q + s D x_bar) with s = 0.99 TV_SHARE / (4 max(T_j + T_j')), the data block's Sigma times
    (1 - TV_SHARE), so that the two blocks together keep ||Sigma^1/2 K T^1/2||^2 < 1; the primal step adds D^T q.
    Not streamed (two more coefficient-sized arrays).

rho "auto" is then RHO_LS_AUTO (mean over the counted points of w (A 1_S))^2, independent of the data scale.
RHO_LS_AUTO = 1e-4 is calibrated on two problems (al_example/tests2 bulk ODF at 4 deg, K 11935, 50 iterations:
best near 1e-3, 1e-4 within 0.2 % of the objective; tests/test_solver_api's problem, 1500 iterations: best 3e-5 to
1e-4); a factor 100 larger was 2-4 % worse, and 1e-4 beat FISTA at the same number of iterations on both.
One forward (A x_bar) and one adjoint (A^T y) per iteration; A x of the iterate, for the objective, follows from
A x_k = (A x_bar_k + A x_(k-1)) / 2. Memory: on the GPU (pyopencl x0) four coefficient-sized arrays (x, x_bar, T,
A^T y) and five data-sized ones (data, dual, Sigma, A x_bar, A x). Streamed (NumPy x0): x and T in host memory, one
pass over the orientation batches per iteration (x and T up, x down; A^T y, the update and the forward of the new
x_bar on the GPU, so x_bar is never stored), the data-sized arrays on the GPU.
"""
import warnings
import time

import numpy as np
import pyopencl as cl
import pyopencl.array as clarray

from .fista_poisson import KERNELS as POISSON_KERNELS, _periodic
from .launch import elementwise, reduction
from .prox import support_mask_to_gpu
from .streaming import batch_pass, host_map, streamer_for
from ..utils.arrays import as_host, check_device, supports_streaming
from ..utils.transfer import set_device, to_device as to_dev, to_host

RHO_AUTO = 3e4
RHO_LS_AUTO = 1e-4
TV_SHARE = 0.5      # the TV block's share of the step condition (tv > 0)

KERNELS = r"""
inline float pv(__global const float *a, const ulong p, const ulong i, const float dflt){
    return p ? a[i % p] : dflt;
}

// y <- prox_{sig F*}(y + sig Axb): for F_i(z) = s (z + r - b log(z + r)), s = w / g, r = bg + eps g:
// y = (v + sig r + s - sqrt((v + sig r - s)^2 + 4 sig s b)) / 2 with v = y + sig Axb; 0 where s = 0
__kernel void dual_update(__global float *y, __global const float *Axb, __global const float *sig,
                          __global const float *b, __global const float *w, const ulong pw, __global const float *g,
                          const ulong pg, __global const float *bg, const ulong pbg, const float eps, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const float wi = pv(w, pw, i, 1.0f);
        const float si = sig[i];
        if (wi == 0.0f || si == 0.0f) { y[i] = 0.0f; continue; }
        const float gi = pv(g, pg, i, 1.0f);
        const double s = (double)wi / (double)gi;
        const double r = (double)pv(bg, pbg, i, 0.0f) + (double)eps * gi;
        const double v = (double)y[i] + (double)si * Axb[i] + (double)si * r;
        const double d = v - s;
        y[i] = (float)(0.5 * (v + s - sqrt(d * d + 4.0 * (double)si * s * (double)b[i])));
    }
}

// least squares F_i(z) = w/2 (z + bg - b)^2: y = prox_{sig F*}(v) = (v - sig (b - bg)) / (1 + sig / w),
// v = y + sig Axb; 0 where w = 0 (same arguments as dual_update; g and eps unused)
__kernel void dual_update_ls(__global float *y, __global const float *Axb, __global const float *sig,
                             __global const float *b, __global const float *w, const ulong pw, __global const float *g,
                             const ulong pg, __global const float *bg, const ulong pbg, const float eps, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const float wi = pv(w, pw, i, 1.0f);
        const float si = sig[i];
        if (wi == 0.0f || si == 0.0f) { y[i] = 0.0f; continue; }
        const double v = (double)y[i] + (double)si * Axb[i];
        const double c = (double)b[i] - (double)pv(bg, pbg, i, 0.0f);
        y[i] = (float)((v - (double)si * c) / (1.0 + (double)si / (double)wi));
    }
}

// Huber F_i(z) = w h_delta(z + bg - b): the least-squares dual step, clipped to [-w delta, w delta] (delta in the
// argument eps of the other dual kernels)
__kernel void dual_update_huber(__global float *y, __global const float *Axb, __global const float *sig,
                                __global const float *b, __global const float *w, const ulong pw,
                                __global const float *g, const ulong pg, __global const float *bg, const ulong pbg,
                                const float delta, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const float wi = pv(w, pw, i, 1.0f);
        const float si = sig[i];
        if (wi == 0.0f || si == 0.0f) { y[i] = 0.0f; continue; }
        const double v = (double)y[i] + (double)si * Axb[i];
        const double c = (double)b[i] - (double)pv(bg, pbg, i, 0.0f);
        const double lim = (double)wi * (double)delta;
        y[i] = (float)fmin(lim, fmax(-lim, (v - (double)si * c) / (1.0 + (double)si / (double)wi)));
    }
}

// partial sums of w h_delta(mu + bg - b) (the Huber objective)
__kernel void huber_value(__global const float *mu, __global const float *b, __global const float *w, const ulong pw,
                          __global const float *bg, const ulong pbg, const float delta, const ulong n,
                          __global double *partial, __local double *scratch)
{
    double s = 0.0;
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const double r = fabs((double)mu[i] + (double)pv(bg, pbg, i, 0.0f) - (double)b[i]);
        const double d = (double)delta;
        s += (double)pv(w, pw, i, 1.0f) * (r <= d ? 0.5 * r * r : d * (r - 0.5 * d));
    }
    const int lid = get_local_id(0), ls = get_local_size(0);
    scratch[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int h = ls / 2; h > 0; h >>= 1) {
        if (lid < h) scratch[lid] += scratch[lid + h];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) partial[get_group_id(0)] = scratch[0];
}

// partial sums of w/2 (mu + bg - b)^2 (the least-squares objective)
__kernel void ls_value(__global const float *mu, __global const float *b, __global const float *w, const ulong pw,
                       __global const float *bg, const ulong pbg, const ulong n, __global double *partial,
                       __local double *scratch)
{
    double s = 0.0;
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const double r = (double)mu[i] + (double)pv(bg, pbg, i, 0.0f) - (double)b[i];
        s += 0.5 * (double)pv(w, pw, i, 1.0f) * r * r;
    }
    const int lid = get_local_id(0), ls = get_local_size(0);
    scratch[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int h = ls / 2; h > 0; h >>= 1) {
        if (lid < h) scratch[lid] += scratch[lid + h];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) partial[get_group_id(0)] = scratch[0];
}

// x_new = max(0, x - T (grad + lam)) (0 where T = 0, outside the support); xb = 2 x_new - x; x = x_new
__kernel void primal_update(__global float *x, __global float *xb, __global const float *grad,
                            __global const float *T, const float lam, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const float t = T[i];
        const float xo = x[i];
        const float xn = t > 0.0f ? fmax(0.0f, xo - t * (grad[i] + lam)) : 0.0f;
        xb[i] = 2.0f * xn - xo;
        x[i] = xn;
    }
}

// Ax <- (Axb + Ax) / 2   (A x_k from A x_bar_k = 2 A x_k - A x_(k-1))
__kernel void average(__global float *Ax, __global const float *Axb, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) Ax[i] = 0.5f * (Axb[i] + Ax[i]);
}

// sig = sigma0 / rowsum where rowsum > 0 and the point counts (w != 0), else 0
__kernel void dual_steps(__global float *sig, __global const float *rowsum, __global const float *w, const ulong pw,
                         const float sigma0, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0))
        sig[i] = (pv(w, pw, i, 1.0f) != 0.0f && rowsum[i] > 0.0f) ? sigma0 / rowsum[i] : 0.0f;
}

// T = tau0 / colsum on the support where colsum > 0
__kernel void primal_steps(__global float *T, __global const float *colsum, __global const uchar *supp,
                           const ulong npix, const float tau0, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const int inside = npix ? supp[i % npix] : 1;
        T[i] = (inside && colsum[i] > 0.0f) ? tau0 / colsum[i] : 0.0f;
    }
}

// partial sums of b and of the count of points with w != 0 (the mean of the counted data)
__kernel void mean_counted(__global const float *b, __global const float *w, const ulong pw, const ulong n,
                           __global double *partial, __local double *scratch)
{
    double s = 0.0, c = 0.0;
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0))
        if (pv(w, pw, i, 1.0f) != 0.0f) { s += (double)b[i]; c += 1.0; }
    const int lid = get_local_id(0), ls = get_local_size(0);
    scratch[lid] = s; scratch[ls + lid] = c;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int h = ls / 2; h > 0; h >>= 1) {
        if (lid < h) { scratch[lid] += scratch[lid + h]; scratch[ls + lid] += scratch[ls + lid + h]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) { partial[get_group_id(0)] = scratch[0]; partial[get_num_groups(0) + get_group_id(0)] = scratch[ls]; }
}

__kernel void set_mask_ones(__global float *u, __global const float *w, const ulong pw, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) u[i] = pv(w, pw, i, 1.0f) != 0.0f ? 1.0f : 0.0f;
}
"""


def rho_least_squares(op, support_gpu, w_dev, pw, dshape, cshape):
    """The "auto" rho of the least-squares and Huber losses: RHO_LS_AUTO (mean over the counted points of
    w (A 1_S))^2, from one forward of the support's ones (dense layout) or of all ones (local layout)."""
    ones = np.ones(cshape, np.float32)
    if support_gpu is not None and len(cshape) == 3:
        ones *= support_gpu.get().astype(np.float32).reshape(cshape[-2:])
    rows = np.asarray(op.direct(ones), np.float64).reshape(dshape)
    # the weights are periodic over the flat data (w[i % pw]), as the kernels read them
    w = np.resize(w_dev.get(), rows.size).reshape(dshape) if pw else np.ones(dshape, np.float32)
    counted = (w != 0) & (rows > 0)
    s = float(np.mean(w[counted] * rows[counted])) if counted.any() else 1.0
    return RHO_LS_AUTO * s * s


class PDHGPoisson:
    """Chambolle-Pock for the Poisson deviance (module docstring): an alternative to FISTAPoisson with the same model
    and arguments (run(x0, b, niter, weights, gain, background, ...)); coefficients on the GPU."""

    def __init__(self, operator, *, prox_kind="nonneg", lam=0.0, support="fov", eps_counts=1e-3, rho="auto",
                 loss="poisson", huber_delta=np.inf, tv=0.0):
        """rho = sigma0 / tau0 (tau0 sigma0 = 1): larger rho, larger dual steps and smaller primal steps. "auto"
        (default): rho = RHO_AUTO / mean(b)^2, the mean over the counted data points (the primal variable scales with
        the data, the dual one does not). RHO_AUTO = 3e4 is calibrated for SinglePhaseForwardOperator (normalized=True)
        on two datasets (10 deg simulation, data mean 0.19, best rho ~1e6 at two noise levels whose gains differ
        400-fold; Al1050, data mean 1376, best rho ~1e-2): a factor 100 from there was slower (larger rho) or unstable
        at low counts (smaller). It depends on the operator's scale as well (not only the data's), so other operators
        need their own value. A number sets it. loss: "poisson", "least_squares" or "huber" (with huber_delta, in
        data units; module docstring; the "auto" rho of the last two follows the operator's row sums and the weights
        instead). tv: the weight of the total variation (module docstring; 0: none)."""
        if loss not in ("poisson", "least_squares", "huber"):
            raise ValueError("loss must be 'poisson', 'least_squares' or 'huber'")
        if loss == "huber" and not np.isfinite(huber_delta):
            loss = "least_squares"                 # the same problem: the least-squares kernels
        self.loss_kind = loss
        self.huber_delta = float(huber_delta)
        self.tv = float(tv)
        if self.tv < 0:
            raise ValueError("tv must be >= 0")
        if prox_kind not in ("nonneg", "nonneg_l1"):
            raise ValueError("PDHGPoisson supports prox_kind 'nonneg' and 'nonneg_l1'")
        self.op = operator
        self.ctx, self.queue = operator.ctx, operator.queue
        if lam and prox_kind != "nonneg_l1":
            warnings.warn(f"lam={lam} is ignored with prox_kind={prox_kind!r}; use prox_kind='nonneg_l1'",
                          stacklevel=2)
        self.lam = float(lam) if prox_kind == "nonneg_l1" else 0.0
        self.eps_counts = float(eps_counts)
        self.rho = rho if rho == "auto" else float(rho)
        self.support_gpu = support_mask_to_gpu(self.queue, operator, support)
        class _K:  # kernels retrieved once (each attribute access of a Program builds a new kernel object)
            def __init__(self, prg, names):
                for nm in names:
                    setattr(self, nm, cl.Kernel(prg, nm))
        self.prg = _K(cl.Program(self.ctx, KERNELS).build(),
                      ("dual_update", "primal_update", "average", "dual_steps", "primal_steps", "set_mask_ones",
                       "mean_counted", "dual_update_ls", "ls_value", "dual_update_huber", "huber_value"))
        if loss == "least_squares":
            self.prg.dual_update = self.prg.dual_update_ls
        elif loss == "huber":
            self.prg.dual_update = self.prg.dual_update_huber
        # the scalar argument of the dual kernels: eps_counts (Poisson) or delta (Huber; unused by least squares)
        self._dual_scalar = np.float32(self.huber_delta if loss == "huber" else self.eps_counts)
        self.pk = _K(cl.Program(self.ctx, POISSON_KERNELS).build(),
                     ("poisson_value_grad", "support_ones", "project_support", "copy_buf"))
        self.state = None

    def _deviance(self, mu):
        """The objective of the data term at the prediction mu (Poisson deviance, or the least-squares value)."""
        g, l, n, ng = reduction(mu.size)
        if self.loss_kind == "huber":
            self.prg.huber_value(self.queue, g, l, mu.data, self.b.data, self.w.data, np.uint64(self.pw), self.bg.data,
                                 np.uint64(self.pbg), np.float32(self.huber_delta), n, self._part.data,
                                 cl.LocalMemory(8 * l[0]))
            return float(self._part[:ng].get().sum())
        if self.loss_kind == "least_squares":
            self.prg.ls_value(self.queue, g, l, mu.data, self.b.data, self.w.data, np.uint64(self.pw), self.bg.data,
                              np.uint64(self.pbg), n, self._part.data, cl.LocalMemory(8 * l[0]))
            return float(self._part[:ng].get().sum())
        self.pk.poisson_value_grad(self.queue, g, l, mu.data, self.b.data, self.w.data, np.uint64(self.pw),
                                   self.g.data, np.uint64(self.pg), self.bg.data, np.uint64(self.pbg),
                                   np.float32(self.eps_counts), np.int32(0), np.int32(0), np.float32(1.0), n,
                                   self._part.data, cl.LocalMemory(8 * l[0]))
        return float(self._part[:ng].get().sum())

    def run(self, x0, b, niter, *, weights=None, gain=None, background=None, verbose=0, diagnostics_interval=10,
            callback=None, state=None):
        """As FISTAPoisson.run. A NumPy x0 is streamed (operators with orientation batches; x and the steps T in host
        memory, x updated in place and returned), a pyopencl x0 stays on the GPU. state: the solver.state of an
        earlier run of the same kind (streamed or not) to continue it (the dual variable and A x_bar, A x, or x_bar)."""
        t_start = time.perf_counter()
        q, op = self.queue, self.op
        cshape, dshape = tuple(op.coeff_shape), tuple(op.data_shape)
        uploaded, host_x0 = [], None
        streamed = not isinstance(x0, clarray.Array) and supports_streaming(op)
        if isinstance(x0, clarray.Array):
            x = check_device(x0, cshape, "x0")
        elif streamed:
            x = as_host(x0, cshape, "x0")
        else:
            host_x0 = as_host(x0, cshape, "x0")
            x = to_dev(q, host_x0)
        self.b = check_device(b, dshape, "b") if isinstance(b, clarray.Array) else \
            to_dev(q, as_host(b, dshape, "b"))
        dummy = clarray.zeros(q, (1,), np.float32)
        dummy_u8 = clarray.zeros(q, (1,), np.uint8)
        self.w, self.pw = _periodic(q, weights, dshape, "weights", uploaded)
        self.g, self.pg = _periodic(q, gain, dshape, "gain", uploaded)
        self.bg, self.pbg = _periodic(q, background, dshape, "background", uploaded)
        self.w = self.w if self.w is not None else dummy
        self.g = self.g if self.g is not None else dummy
        self.bg = self.bg if self.bg is not None else dummy
        _, _, _, ng = reduction(max(int(np.prod(dshape)), int(np.prod(cshape))))
        self._part = clarray.empty(q, (ng,), np.float64)
        self._part2 = clarray.empty(q, (2 * ng,), np.float64)
        npix = np.uint64(self.support_gpu.size) if self.support_gpu is not None else np.uint64(0)
        supp = self.support_gpu.data if self.support_gpu is not None else dummy_u8.data
        gx, nx = elementwise(x.size)
        gd, nd = elementwise(int(np.prod(dshape)))

        rho = self.rho
        if rho == "auto" and self.loss_kind in ("least_squares", "huber"):
            rho = self._rho_ls(supp, npix, dshape, cshape)
        elif rho == "auto":
            rg, rl, rn, rng_ = reduction(int(np.prod(dshape)))
            self.prg.mean_counted(q, rg, rl, self.b.data, self.w.data, np.uint64(self.pw), rn, self._part2.data,
                                  cl.LocalMemory(2 * 8 * rl[0]))
            sb, sn = self._part2[:2 * rng_].get().reshape(2, rng_).sum(axis=1)
            mean_b = sb / max(sn, 1.0)
            rho = RHO_AUTO / mean_b ** 2 if mean_b > 0 else 1.0
        self.rho_used = float(rho)
        tau0, sigma0 = 1.0 / np.sqrt(rho), np.sqrt(rho)
        if streamed:
            if self.tv > 0:
                raise ValueError("PDHGPoisson with tv > 0 needs the coefficients on the GPU (a pyopencl x0)")
            return self._run_streamed(x, niter, verbose, diagnostics_interval, callback, state, t_start, tau0, sigma0,
                                      npix, supp, uploaded)
        xb = clarray.empty(q, cshape, np.float32)
        T = clarray.empty(q, cshape, np.float32)
        grad = clarray.empty(q, cshape, np.float32)
        ydual = clarray.zeros(q, dshape, np.float32)
        sig = clarray.empty(q, dshape, np.float32)
        Axb = clarray.empty(q, dshape, np.float32)
        Ax = clarray.empty(q, dshape, np.float32)
        # row sums A 1_S (Sigma) and column sums A^T 1 over the counted data points (T)
        self.pk.support_ones(q, gx, None, xb.data, supp, npix, nx)
        op.direct_cl(xb, Axb)
        share = TV_SHARE if self.tv > 0 else 0.0       # the data block keeps 1 - share of the step condition
        self.prg.dual_steps(q, gd, None, sig.data, Axb.data, self.w.data, np.uint64(self.pw),
                            np.float32(sigma0 * (1.0 - share)), nd)
        self.prg.set_mask_ones(q, gd, None, Axb.data, self.w.data, np.uint64(self.pw), nd)
        op.adjoint_cl(Axb, grad)
        self.prg.primal_steps(q, gx, None, T.data, grad.data, supp, npix, np.float32(tau0), nx)
        tvb = None
        if self.tv > 0:
            from .tv_metric import metric_tv_for, TV_SAFETY
            tvb = metric_tv_for(op, cshape, self.tv)
            if state is not None and "qx" in state:
                set_device(tvb.qx, as_host(state["qx"], cshape, "state['qx']"))
                set_device(tvb.qy, as_host(state["qy"], cshape, "state['qy']"))
        self.pk.project_support(q, gx, None, x.data, supp, npix, nx)
        if state is not None:
            set_device(xb, as_host(state["x_bar"], cshape, "state['x_bar']"))
            set_device(ydual, as_host(state["y"], dshape, "state['y']"))
        else:
            self.pk.copy_buf(q, gx, None, x.data, xb.data, nx)
        op.direct_cl(x, Ax)
        op.direct_cl(xb, Axb)
        t_setup = time.perf_counter() - t_start
        it0 = int(state["it"]) if state is not None else 0
        self.iter_stats = []
        f = self._deviance(Ax)
        for k in range(niter):
            it = it0 + k + 1
            self.prg.dual_update(q, gd, None, ydual.data, Axb.data, sig.data, self.b.data, self.w.data,
                                 np.uint64(self.pw), self.g.data, np.uint64(self.pg), self.bg.data, np.uint64(self.pbg),
                                 self._dual_scalar, nd)
            op.adjoint_cl(ydual, grad)
            if tvb is not None:  # the TV block: q from x_bar, then D^T q into the primal step
                tvb.dual_step(xb, T, TV_SAFETY * TV_SHARE)
                grad += tvb.adjoint()
            self.prg.primal_update(q, gx, None, x.data, xb.data, grad.data, T.data, np.float32(self.lam), nx)
            op.direct_cl(xb, Axb)  # A x_bar of the next iteration
            self.prg.average(q, gd, None, Ax.data, Axb.data, nd)  # A x_(k+1) = (A x_bar_(k+1) + A x_k) / 2
            if it % 50 == 0:  # float32 drift of the recursion
                op.direct_cl(x, Ax)
            f = self._deviance(Ax)
            stats = {"iter": it, "f": f, "rho": self.rho_used, "time": time.perf_counter() - t_start}
            if tvb is not None or self.lam:
                diag = k == 0 or (k + 1) % diagnostics_interval == 0 or k + 1 == niter
                stats["obj"] = (f + self.lam * float(clarray.sum(x, dtype=np.float64).get())
                                + (self.tv * tvb.value(x, T) if tvb is not None else 0.0)) if diag else None
            self.iter_stats.append(stats)
            stop = bool(callback(it, x, stats)) if callback is not None else False
            if verbose and (k == 0 or (k + 1) % diagnostics_interval == 0 or k + 1 == niter or stop):
                print(f"[pdhg {it:5d}] f={f:.8e} {time.perf_counter() - t_start:.1f} s", flush=True)
            if stop:
                break
        q.finish()
        self.state = {"it": it0 + len(self.iter_stats), "x_bar": to_host(xb), "y": to_host(ydual)}
        if tvb is not None:
            self.state.update(qx=to_host(tvb.qx), qy=to_host(tvb.qy))
            tvb.free()
        self.final_stats = {"niter": len(self.iter_stats), "final_f": f, "setup_s": t_setup, "rho": self.rho_used,
                            "time": time.perf_counter() - t_start}
        for a in (xb, T, grad, ydual, sig, Axb, Ax):
            a.base_data.release()
        self.b = self.w = self.g = self.bg = self._part = self._part2 = None
        if host_x0 is not None:
            to_host(x, out=host_x0)
            return host_x0
        return x

    def _rho_ls(self, supp, npix, dshape, cshape):
        """Least squares: RHO_LS_AUTO (mean over the counted points of w (A 1_S))^2 (one forward of the support's
        ones)."""
        return rho_least_squares(self.op, self.support_gpu, self.w, self.pw, dshape, cshape)

    def _run_streamed(self, x, niter, verbose, diagnostics_interval, callback, state, t_start, tau0, sigma0, npix,
                      supp, uploaded):
        """run() with x and the primal steps T in host memory. A pass over the orientation batches per iteration:
        x and T up; A^T y, the primal update and the forward of the batch's new x_bar on the GPU; x down. x_bar is
        never stored: the next iteration needs only A x_bar, accumulated in the same pass."""
        q, op = self.queue, self.op
        st = streamer_for(op)
        kmax, npx = op.K_batch_max, st.npix
        dshape = tuple(op.data_shape)
        xf = x.reshape(-1)
        n = xf.size
        Tf = np.empty(n, np.float32)
        nslot = npx * kmax
        gs = [clarray.empty(q, (nslot,), np.float32) for _ in range(2)]
        ns = [clarray.empty(q, (nslot,), np.float32) for _ in range(2)]
        ydual = clarray.zeros(q, dshape, np.float32)
        sig = clarray.empty(q, dshape, np.float32)
        Axb = clarray.empty(q, dshape, np.float32)
        Ax = clarray.empty(q, dshape, np.float32)
        gd, nd = elementwise(int(np.prod(dshape)))
        mask_host = None if self.support_gpu is None else self.support_gpu.get().astype(bool)

        def proj(a, b_):
            seg = xf[a:b_]
            np.maximum(seg, 0, out=seg)
        host_map(st, proj, n)
        if mask_host is not None and not mask_host.all():
            x.reshape(op.K, npx)[:, ~mask_host.ravel()] = 0.0
        # Sigma from the row sums A 1_S (the batch of ones made on the GPU), T from the column sums A^T 1_counted
        Axb.fill(0.0)
        for ib in range(len(op.batches)):
            g1, n1 = elementwise(npx * op.batches[ib]["K_batch"])
            self.pk.support_ones(q, g1, None, ns[0].data, supp, npix, n1)
            op._direct_batch(ns[0], 0, kmax, ib, Axb)
        self.prg.dual_steps(q, gd, None, sig.data, Axb.data, self.w.data, np.uint64(self.pw), np.float32(sigma0), nd)
        self.prg.set_mask_ones(q, gd, None, Axb.data, self.w.data, np.uint64(self.pw), nd)

        def steps(ib, s, nb_):
            op._adjoint_batch(Axb, ib, gs[s], 0, kmax)
            g1, n1 = elementwise(nb_)
            self.prg.primal_steps(q, g1, None, ns[s].data, gs[s].data, supp, npix, np.float32(tau0), n1)
        batch_pass(st, [], [(Tf, st.pin_dn["x"], ns)], steps)
        if state is not None:
            set_device(ydual, np.ascontiguousarray(state["y"], np.float32).reshape(dshape))
            set_device(Axb, np.ascontiguousarray(state["Ax_bar"], np.float32).reshape(dshape))
            set_device(Ax, np.ascontiguousarray(state["Ax"], np.float32).reshape(dshape))
        else:
            st.forward(xf, Ax)
            cl.enqueue_copy(q, Axb.data, Ax.data)  # x_bar_0 = x_0
        t_setup = time.perf_counter() - t_start
        it0 = int(state["it"]) if state is not None else 0
        lam = np.float32(self.lam)

        def primal(ib, s, nb_):  # x, T in the slots st.xs[s], st.ys[s]
            op._adjoint_batch(ydual, ib, gs[s], 0, kmax)
            g1, n1 = elementwise(nb_)
            self.prg.primal_update(q, g1, None, st.xs[s].data, ns[s].data, gs[s].data, st.ys[s].data, lam, n1)
            op._direct_batch(ns[s], 0, kmax, ib, Axb)  # A x_bar of the next iteration
        self.iter_stats = []
        f = self._deviance(Ax)
        for k in range(niter):
            it = it0 + k + 1
            self.prg.dual_update(q, gd, None, ydual.data, Axb.data, sig.data, self.b.data, self.w.data,
                                 np.uint64(self.pw), self.g.data, np.uint64(self.pg), self.bg.data, np.uint64(self.pbg),
                                 self._dual_scalar, nd)
            Axb.fill(0.0)
            batch_pass(st, [(xf, st.pin_up["x"], st.xs), (Tf, st.pin_up["y"], st.ys)],
                       [(xf, st.pin_dn["x"], st.xs)], primal)
            self.prg.average(q, gd, None, Ax.data, Axb.data, nd)  # A x of the new iterate
            if it % 50 == 0:  # float32 drift of the recursion
                st.forward(xf, Ax)
            f = self._deviance(Ax)
            stats = {"iter": it, "f": f, "rho": self.rho_used, "time": time.perf_counter() - t_start}
            self.iter_stats.append(stats)
            stop = bool(callback(it, x, stats)) if callback is not None else False
            if verbose and (k == 0 or (k + 1) % diagnostics_interval == 0 or k + 1 == niter or stop):
                print(f"[pdhg {it:5d}] f={f:.8e} {time.perf_counter() - t_start:.1f} s (streamed)", flush=True)
            if stop:
                break
        q.finish()
        self.state = {"it": it0 + len(self.iter_stats), "y": to_host(ydual), "Ax_bar": to_host(Axb), "Ax": to_host(Ax),
                      "streamed": True}
        self.final_stats = {"niter": len(self.iter_stats), "final_f": f, "setup_s": t_setup, "rho": self.rho_used,
                            "streamed": True, "time": time.perf_counter() - t_start}
        for a in gs + ns + [ydual, sig, Axb, Ax]:
            a.base_data.release()
        del uploaded
        self.b = self.w = self.g = self.bg = self._part = self._part2 = None
        return x
