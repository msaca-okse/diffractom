"""The proximal step of the total variation in a diagonal metric, for solvers whose step is a separable quadratic
(FISTA with the Poisson loss: the SQS metric; OSEM: the EM surrogate).

    x = argmin_x  1/2 sum_j (x_j - z_j)^2 / (th E_j) + tv TV(x),   x >= 0, x_j = 0 where E_j = 0,
    z = y - th E (g + lam)                                             (lam: an L1 weight, a shift of z)

TV(x) = sum_k sum_pixels |grad x_k| is the isotropic total variation of every orientation's image, with forward
differences between free coefficients (E > 0 at both ends; Neumann at the image edges): the definition of
SPDHGPoisson and PDHGPoisson (there T > 0 marks the free coefficients). It is solved on the dual (the projected
gradient of Chambolle 2004, preconditioned): with q = (qx, qy) per pixel, |q| <= tv,

    x(q) = max(0, y - th E (g + lam + D^T q)),     q <- proj_{|q| <= tv}(q + s D x(q)),

s = 0.99 / (4 th max over the pixel's differences of (E_j + E_j')), so that ||s^1/2 D (th E)^1/2||^2 < 1 (the TV
block's step rule of SPDHGPoisson). q is kept between calls (a warm start), so a few inner iterations per outer step
suffice once the outer iteration settles.
"""
import numpy as np
import pyopencl as cl
import pyopencl.array as clarray

from .launch import elementwise

KERNELS = r"""
inline int tvm_free(const float e) { return e > 0.0f; }

// x = max(0, y - th E (g + lam + u)) where E > 0, else 0 (keep = 1: max(0, y)) (use_g = 0: no g)
__kernel void tvm_primal(__global float *x, __global const float *y, __global const float *g, const int use_g,
                         __global const float *E, __global const float *u, const float th, const float lam,
                         const int keep, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const float e = E[i];
        const float gi = use_g ? g[i] : 0.0f;
        x[i] = e > 0.0f ? fmax(0.0f, y[i] - th * e * (gi + lam + u[i])) : (keep ? fmax(0.0f, y[i]) : 0.0f);
    }
}

// q <- proj_{|q| <= tv}(q + s D x), s = ps / (4 th max(E_j + E_j')); differences between free coefficients only
__kernel void tvm_dual(__global const float *x, __global const float *E, __global float *qx, __global float *qy,
                       const ulong Nx, const ulong Ny, const float tv, const float ps, const float th, const ulong n)
{
    const ulong npix = Nx * Ny;
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const ulong pp = i % npix, ix = pp % Nx, iy = pp / Nx;
        const float ej = E[i];
        const int vr = ix + 1 < Nx && tvm_free(ej) && tvm_free(E[i + 1]);
        const int vd = iy + 1 < Ny && tvm_free(ej) && tvm_free(E[i + Nx]);
        float m = 0.0f;
        if (vr) m = fmax(m, ej + E[i + 1]);
        if (vd) m = fmax(m, ej + E[i + Nx]);
        float ax = 0.0f, ay = 0.0f;
        if (m > 0.0f) {
            const float s = ps / (4.0f * th * m);
            if (vr) ax = qx[i] + s * (x[i + 1] - x[i]);
            if (vd) ay = qy[i] + s * (x[i + Nx] - x[i]);
            const float nrm = sqrt(ax * ax + ay * ay);
            if (nrm > tv) { const float c = tv / nrm; ax *= c; ay *= c; }
        }
        qx[i] = ax;
        qy[i] = ay;
    }
}

// u = D^T q (q is 0 on differences that do not exist)
__kernel void tvm_adjoint(__global const float *qx, __global const float *qy, __global float *u, const ulong Nx,
                          const ulong Ny, const ulong n)
{
    const ulong npix = Nx * Ny;
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const ulong pp = i % npix, ix = pp % Nx, iy = pp / Nx;
        float v = -qx[i] - qy[i];
        if (ix > 0) v += qx[i - 1];
        if (iy > 0) v += qy[i - Nx];
        u[i] = v;
    }
}

// out = |D x| per pixel (free coefficients only)
__kernel void tvm_norm(__global const float *x, __global const float *E, __global float *out, const ulong Nx,
                       const ulong Ny, const ulong n)
{
    const ulong npix = Nx * Ny;
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const ulong pp = i % npix, ix = pp % Nx, iy = pp / Nx;
        const float ej = E[i];
        const float gx = (ix + 1 < Nx && tvm_free(ej) && tvm_free(E[i + 1])) ? x[i + 1] - x[i] : 0.0f;
        const float gy = (iy + 1 < Ny && tvm_free(ej) && tvm_free(E[i + Nx])) ? x[i + Nx] - x[i] : 0.0f;
        out[i] = sqrt(gx * gx + gy * gy);
    }
}
"""

TV_SAFETY = 0.99


class MetricTV:
    """The TV prox of the module docstring for (K, Ny, Nx) coefficients on the GPU; holds the dual q (warm start)
    and one scratch array (three coefficient-sized arrays)."""

    def __init__(self, queue, cshape, tv, n_inner=20):
        if len(cshape) != 3:
            raise ValueError("TV needs (K, Ny, Nx) coefficient images (the dense layout)")
        self.queue = queue
        self.cshape = tuple(int(c) for c in cshape)
        self.tv = float(tv)
        self.n_inner = int(n_inner)
        self.prg = cl.Program(queue.context, KERNELS).build()
        self.k = {n: cl.Kernel(self.prg, n) for n in ("tvm_primal", "tvm_dual", "tvm_adjoint", "tvm_norm")}
        self.qx = clarray.zeros(queue, self.cshape, np.float32)
        self.qy = clarray.zeros(queue, self.cshape, np.float32)
        self.u = clarray.zeros(queue, self.cshape, np.float32)
        self.gx, self.nx = elementwise(int(np.prod(self.cshape)))
        self.Nx, self.Ny = np.uint64(self.cshape[2]), np.uint64(self.cshape[1])

    def prox(self, x, y, g, E, th=1.0, lam=0.0, n_inner=None, keep=False):
        """x <- the prox of the module docstring (x: output; y, E: coefficient arrays; g: a coefficient array or
        None; th, lam: scalars). keep: coefficients with E = 0 keep max(0, y) instead of 0 (they are not free: no
        TV difference, no step)."""
        q, k = self.queue, self.k
        use_g = np.int32(g is not None)
        kp = np.int32(bool(keep))
        gd = g.data if g is not None else y.data
        th, lam = np.float32(th), np.float32(lam)
        for _ in range(self.n_inner if n_inner is None else int(n_inner)):
            k["tvm_adjoint"](q, self.gx, None, self.qx.data, self.qy.data, self.u.data, self.Nx, self.Ny, self.nx)
            k["tvm_primal"](q, self.gx, None, x.data, y.data, gd, use_g, E.data, self.u.data, th, lam, kp, self.nx)
            k["tvm_dual"](q, self.gx, None, x.data, E.data, self.qx.data, self.qy.data, self.Nx, self.Ny,
                          np.float32(self.tv), np.float32(TV_SAFETY), th, self.nx)
        k["tvm_adjoint"](q, self.gx, None, self.qx.data, self.qy.data, self.u.data, self.Nx, self.Ny, self.nx)
        k["tvm_primal"](q, self.gx, None, x.data, y.data, gd, use_g, E.data, self.u.data, th, lam, kp, self.nx)
        return x

    def dual_step(self, x, E, ps, th=1.0):
        """One dual step q <- proj(q + s D x) with s = ps / (4 th max(E_j + E_j')) (a TV block of a primal-dual
        method: E = its primal steps T, ps = the block's share of the step condition)."""
        self.k["tvm_dual"](self.queue, self.gx, None, x.data, E.data, self.qx.data, self.qy.data, self.Nx, self.Ny,
                           np.float32(self.tv), np.float32(ps), np.float32(th), self.nx)

    def adjoint(self):
        """u = D^T q (returned: the scratch array, valid until the next call)."""
        self.k["tvm_adjoint"](self.queue, self.gx, None, self.qx.data, self.qy.data, self.u.data, self.Nx, self.Ny,
                              self.nx)
        return self.u

    def value(self, x, E):
        """TV(x) (without the weight), on the free coefficients (E > 0)."""
        self.k["tvm_norm"](self.queue, self.gx, None, x.data, E.data, self.u.data, self.Nx, self.Ny, self.nx)
        return float(clarray.sum(self.u, dtype=np.float64).get())

    def reset(self):
        self.qx.fill(0.0)
        self.qy.fill(0.0)

    def free(self):
        for a in (self.qx, self.qy, self.u):
            a.base_data.release()
