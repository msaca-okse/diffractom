"""Gradients of the Poisson deviance of raw detector counts with respect to the parameters of the raw-detector model.

    D = sum_cells (mu - n + n log(n / mu)),   mu = W M + kappa W' M1 + background,   M = A(x; theta)

(sum over all cells of the frames used; zero-count cells enter through the all-cell sum of mu). Two kinds of
parameters:

* upstream of the operator's data M (orientations and widths of the basis, Bragg angles, eta offset, rotation-axis
  tilt: PFGradient; centre of rotation and per-angle detector shifts: ProjGradient). They see the data-space residual
      G = dD/dM = E (tot - W^T (n / mu))          (E: the frame's exposure, tot: the all-cell sum of W)
  and the diagonal Gauss-Newton curvature  C = E^2 (W^2)^T (n / mu^2). RawGradients.evaluate computes D, G and C in
  one pass; .pf() and .projection() hand them on (the parallax term's dependence on these parameters is included in
  the gradient, not in the curvature).
* in the detector layer: radial profiles (pseudo-Voigt U V W X Y, per-ring shifts), Bragg angles of the profiles,
  lattice parameters, detector geometry (distance, beam centre, tilts, distortion), ring scales, a Debye-Waller B,
  the parallax scale, smooth per-angle intensity scales. Their derivatives are derivatives of the cell weights
  (DetectorCells.profile_derivative / geometry_derivative / entry_derivative) or a per-frame factor of the texture
  part, so  dmu = E dW M  per cell. RawGradients.detector(derivs) returns the gradient and the Gauss-Newton matrix
  sum (n / mu^2) dmu_k dmu_l, with optional Gaussian restraints (as DIALS's unit-cell restraints).

Helpers (ideas from DIALS refinement): GaussianSmoother (scan-varying parameters as values at a few checkpoints
along the rotation, Gaussian-interpolated per angle), lm_step (Levenberg-Marquardt on the scaled normal matrix),
correlations (parameter correlations and the condition number: which parameters the data cannot tell apart),
auto_fix (parameters with too little curvature are kept fixed), and ring_scales_debye_waller.
"""
import numpy as np
import pyopencl as cl
import pyopencl.array as clarray
from pyopencl.elementwise import ElementwiseKernel
from pyopencl.reduction import ReductionKernel

_KER = r"""
// out[i] (+)= expo[frame[e]] * sum_t w[t] M[frame[e] * nseg + seg[t]],  e = e0 + i  (out chunk-local)
__kernel void gath_local(__global const float *M, __global const int *frame, __global const int *cell,
                         __global const int *ptr, __global const int *seg, __global const float *w,
                         __global const float *expo, __global float *out, const ulong e0, const ulong n,
                         const ulong nseg, const int acc)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const size_t e = e0 + i;
        const int f = frame[e], c = cell[e];
        const __global float *row = M + (size_t)f * nseg;
        float a = 0.0f;
        for (int t = ptr[c]; t < ptr[c + 1]; ++t) a += w[t] * row[seg[t]];
        out[i] = acc ? out[i] + expo[f] * a : expo[f] * a;
    }
}

inline void atomic_add_f(volatile __global float *p, const float v) {
    union { unsigned int u; float f; } old, nw;
    do { old.f = *p; nw.f = old.f + v; } while (atomic_cmpxchg((volatile __global unsigned int *)p, old.u, nw.u) != old.u);
}

// G[frame * nseg + seg[t]] += sgn * expo^p * w[t]^p * v[i],  e = e0 + i  (v chunk-local; p = 1 or 2)
__kernel void scat_local(__global float *G, __global const int *frame, __global const int *cell,
                         __global const int *ptr, __global const int *seg, __global const float *w,
                         __global const float *expo, __global const float *v, const ulong e0, const ulong n,
                         const ulong nseg, const int square, const float sgn)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const float vi = v[i];
        if (vi == 0.0f) continue;
        const size_t e = e0 + i;
        const int f = frame[e], c = cell[e];
        __global float *row = G + (size_t)f * nseg;
        const float ef = square ? expo[f] * expo[f] : expo[f];
        for (int t = ptr[c]; t < ptr[c + 1]; ++t) {
            const float wt = square ? w[t] * w[t] : w[t];
            atomic_add_f(row + seg[t], sgn * ef * wt * vi);
        }
    }
}

// rows of a data-shaped array times a per-angle factor: out[i] = a[i] * f[i / row]
__kernel void row_scale(__global float *out, __global const float *a, __global const float *f, const ulong row,
                        const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) out[i] = a[i] * f[i / row];
}
"""


class GaussianSmoother:
    """A scan-varying parameter (DIALS): values p_j at n checkpoints spread evenly over [lo, hi] of the rotation;
    at angle omega  p(omega) = sum_j h_j(omega) p_j  with Gaussian weights (width = the checkpoint spacing) of the
    three nearest checkpoints, normalised. weights(omega) -> (len(omega), n); n = 1 is a constant."""

    def __init__(self, lo, hi, n):
        self.n = max(int(n), 1)
        self.nodes = np.linspace(lo, hi, self.n) if self.n > 1 else np.array([0.5 * (lo + hi)])
        self.width = (hi - lo) / max(self.n - 1, 1)

    def weights(self, omega):
        om = np.atleast_1d(np.asarray(omega, np.float64))
        if self.n == 1:
            return np.ones((len(om), 1))
        d = (om[:, None] - self.nodes[None, :]) / self.width
        w = np.exp(-0.5 * d * d)
        if self.n > 3:
            far = np.argsort(np.abs(d), axis=1)[:, 3:]
            np.put_along_axis(w, far, 0.0, axis=1)
        return w / w.sum(axis=1, keepdims=True)


def ring_scales_debye_waller(two_theta, wavelength, B, s0):
    """s_r = s0_r exp(-2 B (sin theta_r / lambda)^2) and ds_r / dB (B in A^2, lambda in A, two_theta in rad)."""
    sl = np.sin(0.5 * np.asarray(two_theta, np.float64)) / float(wavelength)
    s = np.asarray(s0, np.float64) * np.exp(-2.0 * B * sl * sl)
    return s, -2.0 * sl * sl * s


def ring_two_theta(hkl, lattice, wavelength):
    """Bragg angles 2theta_r (rad) of representative reflections hkl (R, 3) for the lattice (a, b, c in A, alpha,
    beta, gamma in degrees; any crystal system) and d 2theta_r / d lattice (R, 6). With the profiles' centres and
    the operator's two_theta at these angles, the lattice gradient is
        sum_r (d2theta_r / dlattice) (g_profile_shift_r + g_operator_two_theta_r)."""
    from ..differentiable.windows import q_and_derivative
    q, dq = q_and_derivative(hkl, lattice)
    s = float(wavelength) * q / (4 * np.pi)
    tt = 2 * np.arcsin(s)
    return tt, (2 * float(wavelength) / (4 * np.pi) / np.sqrt(1 - s * s))[:, None] * dq


def lm_step(grad, H, lam=1e-3):
    """Levenberg-Marquardt step on the scaled normal matrix (D = sqrt(diag H)): -D^-1 (D^-1 H D^-1 + lam I)^-1 D^-1 g."""
    D = np.sqrt(np.maximum(np.diag(H), 1e-300))
    Hn = H / D[:, None] / D[None, :]
    return -np.linalg.solve(Hn + lam * np.eye(len(grad)), grad / D) / D


def correlations(H):
    """(correlation matrix from the inverse Gauss-Newton matrix, condition number of the scaled matrix). Large
    correlations or a large condition number mark parameter combinations the data cannot separate."""
    D = np.sqrt(np.maximum(np.diag(H), 1e-300))
    Hn = H / D[:, None] / D[None, :]
    C = np.linalg.pinv(Hn)
    d = np.sqrt(np.maximum(np.diag(C), 1e-300))
    return C / d[:, None] / d[None, :], float(np.linalg.cond(Hn))


def auto_fix(H, scales, min_info=1.0):
    """Indices of parameters to keep fixed (DIALS auto_reduction, by information instead of reflection counts): the
    standard error 1 / sqrt(H_ii) larger than min_info x the parameter's scale (e.g. its trust radius)."""
    se = 1.0 / np.sqrt(np.maximum(np.diag(H), 1e-300))
    return np.flatnonzero(se > min_info * np.asarray(scales, np.float64))


class Derivative:
    """dmu of one parameter: kind "W" (cell weights dW aligned with cells.w, on the texture part M; with depth slabs
    a list with one array per slab, aligned with model.slabs["cells"][j].w), "W1" (dW on the parallax part M1: e.g.
    model.parallax["w1_base"] for the parallax scale) or "frame" (a per-frame factor h (n_frames,) of the texture
    and parallax parts: dmu = h (W M + W' M1), e.g. GaussianSmoother weights of a scan-varying intensity scale; the
    background is not included)."""

    def __init__(self, kind, values):
        if kind not in ("W", "W1", "frame"):
            raise ValueError("kind: 'W', 'W1' or 'frame'")
        self.kind = kind
        self.values = [np.asarray(v, np.float64) for v in values] if isinstance(values, (list, tuple)) else \
            np.asarray(values, np.float64)


class RawGradients:
    """Gradients of the deviance of a RawDetectorModel (storage gpu or host) or a DenseRawDetectorModel (see the
    module docstring). evaluate(x, beta) first; then pf(), projection(), detector(derivatives) at the same point.
    chunk: events per kernel launch for the chunk-local buffers."""

    def __init__(self, model, chunk=1 << 22):
        self.m = model
        self.q = model.queue
        self.chunk = int(chunk)
        ctx = model.ctx
        prg = cl.Program(ctx, _KER).build()
        self.k = {n: cl.Kernel(prg, n) for n in ("gath_local", "scat_local", "row_scale")}
        self.G = self.C = None                  # allocated by the first evaluate(data_space=True)
        self.T = clarray.zeros(self.q, model.op.data_shape, np.float32)
        self.G1 = None
        self._resid = ElementwiseKernel(ctx, "float *nm, float *c, const float *mu, const float *cnt, const ulong e0",
                                        "const float m = fmax(mu[e0 + i], 1e-12f), k = cnt[e0 + i];"
                                        "nm[i] = k / m; c[i] = k / (m * m);", "raw_resid")
        self._nlog = ReductionKernel(ctx, np.float64, neutral="0", reduce_expr="a+b",
                                     map_expr="(cnt[e0 + i] > 0.0f) ? (double)cnt[e0 + i] * log((double)cnt[e0 + i]"
                                              " / fmax((double)mu[e0 + i], 1e-12)) : 0.0",
                                     arguments="const float *cnt, const float *mu, const ulong e0")
        self._dot = ReductionKernel(ctx, np.float64, neutral="0", reduce_expr="a+b",
                                    map_expr="(double)a[i] * (double)b[i]", arguments="const float *a, const float *b")
        self._dot3 = ReductionKernel(ctx, np.float64, neutral="0", reduce_expr="a+b",
                                     map_expr="(double)a[i] * (double)b[i] * (double)c[i]",
                                     arguments="const float *a, const float *b, const float *c")
        self._nbuf = 0
        self.x = self.beta = None

    # ------------------------------------------------------------------ helpers
    def _launch(self, name, n, *args):
        if n == 0:
            return
        ls = 256
        k = self.k[name]
        k.set_args(*args)
        cl.enqueue_nd_range_kernel(self.q, k, (min(int(n) + (-int(n)) % ls, ls * 4096),), (ls,))

    def _bufs(self, n, P=0):
        if self._nbuf < n or len(getattr(self, "_D", ())) < P:
            self._nm = clarray.empty(self.q, n, np.float32)
            self._cv = clarray.empty(self.q, n, np.float32)
            self._D = [clarray.empty(self.q, n, np.float32) for _ in range(max(P, 1))]
            self._nbuf = n
        return self._nm, self._cv, self._D

    def _subsets(self):
        m = self.m
        return [None] if m.n_subsets == 1 else list(range(m.n_subsets))

    def _sub_rows(self, s):
        m = self.m
        if s is None or not m._op_subsets:
            return m._all_omegas, int(m.op.N_Omega)
        return m._sub_omegas[s], len(m.subsets[s])

    def _fill(self, target, expo, tot, s):
        """target = expo[frame] tot[seg] on the subset's rows, zero elsewhere."""
        m = self.m
        om, n_om = self._sub_rows(s)
        target.fill(0.0)
        m._launch("fill_sensitivity", n_om * m.op.My * m.n_seg, target.data, om.data, expo.data, tot.data,
                  np.uint64(m.op.My), np.uint64(m.n_seg), np.uint64(n_om * m.op.My * m.n_seg))

    def _model_pass(self, s):
        """M (M1, or the slabs' M_j) for the subset; yields (arr, e0, n) per sub-chunk with mu = the full model."""
        m = self.m
        m._tex_forward(self.x, s)
        for a, b in m.chunks(s):
            arr, off, n = m._bind(a, b, ())
            m._tex_gather(arr, off, n)
            if self.beta is not None:
                m._bg_gather(self.beta, arr, off, n)
            for i0 in range(0, n, self.chunk):
                yield arr, off + i0, min(self.chunk, n - i0)

    def _as_dev(self, a):
        if a is None or isinstance(a, clarray.Array):
            return a
        return clarray.to_device(self.q, np.ascontiguousarray(a, np.float32))

    # ------------------------------------------------------------------ deviance and data-space residual
    def evaluate(self, x, beta=None, data_space=True):
        """D at (x, beta); with data_space also G = dD/dM and C (and G1 = dD/dM1 with parallax). Returns D."""
        m, q = self.m, self.q
        self.x, self.beta = self._as_dev(x), self._as_dev(beta)
        S = m.slabs
        if data_space and self.G is None:
            self.G = clarray.zeros(q, m.op.data_shape, np.float32)
            self.C = clarray.zeros(q, m.op.data_shape, np.float32)
        if data_space and S is not None and getattr(self, "Gs", None) is None:
            self.Gs = [self.G] + [clarray.zeros(q, m.op.data_shape, np.float32) for _ in range(S["J"] - 1)]
        if data_space:
            for g in (self.Gs if S is not None else [self.G]):
                g.fill(0.0)
            self.C.fill(0.0)
            if m.parallax is not None:
                if self.G1 is None:
                    self.G1 = clarray.zeros(q, m.op.data_shape, np.float32)
                self.G1.fill(0.0)
        lin, nlog = 0.0, 0.0
        for s in self._subsets():
            first = True
            for arr, e0, n in self._model_pass(s):
                if first:                        # all-cell sums: <E tot, M> (+ <E tot1, M1>) on the subset's rows
                    self._all_cell_terms(s, data_space)
                    lin += self._lin_s
                    first = False
                nlog += float(self._nlog(arr["count"], arr["mu"], np.uint64(e0), range=slice(0, n)).get())
                if not data_space:
                    continue
                nm, cv, _ = self._bufs(n)
                self._resid(nm, cv, arr["mu"], arr["count"], np.uint64(e0), range=slice(0, n))
                args = (arr["frame"].data, arr["cell"].data, m.ptr_gpu.data, m.seg_gpu.data)
                if S is None:
                    self._launch("scat_local", n, self.G.data, *args, m.w_gpu.data, m.expo_gpu.data, nm.data,
                                 np.uint64(e0), np.uint64(n), np.uint64(m.n_seg), np.int32(0), np.float32(-1.0))
                else:
                    for j, (ptr, seg, w, _) in enumerate(S["gpu"]):
                        self._launch("scat_local", n, self.Gs[j].data, arr["frame"].data, arr["cell"].data, ptr.data,
                                     seg.data, w.data, m.expo_gpu.data, nm.data, np.uint64(e0), np.uint64(n),
                                     np.uint64(m.n_seg), np.int32(0), np.float32(-1.0))
                # the curvature with the model's (unshifted) cells: the plain model's Gauss-Newton blocks for slabs
                self._launch("scat_local", n, self.C.data, *args, m.w_gpu.data, m.expo_gpu.data, cv.data,
                             np.uint64(e0), np.uint64(n), np.uint64(m.n_seg), np.int32(1), np.float32(1.0))
                if m.parallax is not None:
                    self._launch("scat_local", n, self.G1.data, *args, m.parallax["w1"].data, m.expo_gpu.data,
                                 nm.data, np.uint64(e0), np.uint64(n), np.uint64(m.n_seg), np.int32(0),
                                 np.float32(-1.0))
            if first:                            # a subset without events still has its all-cell sum
                m._tex_forward(self.x, s)
                self._all_cell_terms(s, data_space)
                lin += self._lin_s
        if self.beta is not None:
            lin += float((np.asarray(m.bg_sens, np.float64) * self.beta.get()).sum())
        n_tot = float(m.n_total) if hasattr(m, "n_total") else float(np.asarray(m.events.count, np.float64).sum())
        self.f = lin + float(m.background_total or 0.0) - n_tot + nlog
        return self.f

    def _all_cell_terms(self, s, data_space):
        m = self.m
        if m.slabs is not None:
            self._lin_s = 0.0
            for j, (_, _, _, tot) in enumerate(m.slabs["gpu"]):
                self._fill(self.T, m.expo_gpu, tot, s)
                self._lin_s += float(self._dot(self.T, m.slabs["M"][j]).get())
                if data_space:
                    self.Gs[j] += self.T
            return
        self._fill(self.T, m.expo_gpu, m.tot_gpu, s)
        self._lin_s = float(self._dot(self.T, m.M).get())
        if data_space:
            self.G += self.T
        if m.parallax is not None:
            self._fill(self.T, m.expo_gpu, m.parallax["tot1"], s)
            self._lin_s += float(self._dot(self.T, m.parallax["M1"]).get())
            if data_space:
                self.G1 += self.T

    # ------------------------------------------------------------------ parameters upstream of M
    def _parallax_parts(self):
        """[(coefficients X c, data residual cos(a) G1), (Y c, sin(a) G1)]: the parallax term's share."""
        m = self.m
        P = m.parallax
        row = m.op.My * m.n_seg
        out = []
        for img, f in ((P["X"], P["cos"]), (P["Y"], P["sin"])):
            c = clarray.empty(self.q, m.op.coeff_shape, np.float32)
            m._launch("coef_mul", c.size, c.data, self.x.data, img.data, np.uint64(m.op.Nx * m.op.Ny), np.uint64(c.size))
            g = clarray.empty(self.q, m.op.data_shape, np.float32)
            self._launch("row_scale", g.size, g.data, self.G1.data, f.data, np.uint64(row), np.uint64(g.size))
            out.append((c, g))
        return out

    def _slab_pf(self, groups, hessian):
        """PF gradients with depth slabs: sum over slabs of PFGradient with the slab's weighted projection; the
        Gauss-Newton blocks from the plain projection and the curvature C (cross-slab terms of the blocks left out)."""
        from ..differentiable import PFGradient
        m, op = self.m, self.m.op
        S = m.slabs
        if getattr(self, "_pg0", None) is None:
            self._pg0 = PFGradient(op, hessian=False)
        pg = self._pg0
        plain = pg._project
        out = None
        try:
            for j in range(S["J"]):
                def proj(c, ib, j=j):
                    b = op.batches[ib]
                    op.radon.gather(c, op._img_k, b["k_start"], b["K_batch"], op.K_batch_max)
                    S["ao"]._radon_fwd(op._img_k, op.coeffs_sino_C, j, op.K_batch_max)
                    return op.coeffs_sino_C
                pg._project = proj
                g = pg(self.x, self.Gs[j], groups=groups)
                out = g if out is None else {k: out[k] + g[k] for k in groups}
        finally:
            pg._project = plain
        if hessian:
            if getattr(self, "_pgh", None) is None:
                self._pgh = PFGradient(op, hessian=True)
            self.T.fill(0.0)
            out["hess"] = self._pgh(self.x, self.T, groups=groups, curv=self.C)["hess"]
        return out

    def pf(self, groups=("rot", "sigma"), hessian=True):
        """PFGradient on G (and the parallax part, or summed over depth slabs); dict as PFGradient ("hess" from C,
        texture part only)."""
        from ..differentiable import PFGradient
        if self.m.slabs is not None:
            return self._slab_pf(groups, hessian)
        if getattr(self, "_pg", None) is None or self._pg.hessian != bool(hessian):
            self._pg = PFGradient(self.m.op, hessian=hessian)
        out = self._pg(self.x, self.G, groups=groups, curv=self.C if hessian else None)
        if self.m.parallax is not None:
            for c, g in self._parallax_parts():
                extra = self._pg(c, g, groups=groups, curv=self.C if hessian else None)
                for key in groups:
                    out[key] = out[key] + extra[key]
        return out

    def projection(self):
        """ProjGradient (per-angle detector shifts, centre of rotation) on G (and the parallax part)."""
        from ..differentiable import ProjGradient
        if self.m.slabs is not None:
            raise NotImplementedError("projection gradients with depth slabs")
        if getattr(self, "_pj", None) is None:
            self._pj = ProjGradient(self.m.op)
        out = self._pj(self.x, self.G)
        if self.m.parallax is not None:
            for c, g in self._parallax_parts():
                extra = self._pj(c, g)
                out = {key: out[key] + extra[key] for key in out}
        return out

    # ------------------------------------------------------------------ detector-layer parameters
    def _channels(self, d, expo):
        """[(M array, ptr, seg, dW device, exposure device, all-cell sums device)] whose gathers sum to dmu of d."""
        m, q = self.m, self.q
        S = m.slabs
        up = lambda a: clarray.to_device(q, np.asarray(a, np.float32))
        if d.kind == "frame":
            eh = up(expo * d.values)
            if S is not None:
                return [(S["M"][j], ptr, seg, w, eh, tot) for j, (ptr, seg, w, tot) in enumerate(S["gpu"])]
            ch = [(m.M, m.ptr_gpu, m.seg_gpu, m.w_gpu, eh, m.tot_gpu)]
            if m.parallax is not None:
                ch.append((m.parallax["M1"], m.ptr_gpu, m.seg_gpu, m.parallax["w1"], eh, m.parallax["tot1"]))
            return ch
        if d.kind == "W1":
            if m.parallax is None:
                raise ValueError("a W1 derivative needs the parallax term")
            return [(m.parallax["M1"], m.ptr_gpu, m.seg_gpu, up(d.values), m.expo_gpu,
                     up(np.bincount(m.cells.seg, weights=d.values, minlength=m.n_seg)))]
        if S is not None:
            if not isinstance(d.values, list) or len(d.values) != S["J"]:
                raise ValueError("with depth slabs a 'W' derivative is a list with one array per slab")
            return [(S["M"][j], ptr, seg, up(v), m.expo_gpu,
                     up(np.bincount(S["cells"][j].seg, weights=v, minlength=m.n_seg)))
                    for j, ((ptr, seg, w, tot), v) in enumerate(zip(S["gpu"], d.values))]
        return [(m.M, m.ptr_gpu, m.seg_gpu, up(d.values), m.expo_gpu,
                 up(np.bincount(m.cells.seg, weights=d.values, minlength=m.n_seg)))]

    def detector(self, derivs, priors=None):
        """(gradient (P,), Gauss-Newton matrix (P, P)) for the Derivative list derivs at the point of the last
        evaluate. priors: [(index, value - target, sigma)] Gaussian restraints, added to both."""
        m = self.m
        P = len(derivs)
        grad, H = np.zeros(P), np.zeros((P, P))
        expo = m.expo_gpu.get().astype(np.float64)
        chans = [self._channels(d, expo) for d in derivs]
        for s in self._subsets():
            first = True
            for arr, e0, n in self._model_pass(s):
                if first:                        # all-cell sums of dmu
                    for k, ch in enumerate(chans):
                        for M, ptr, seg, dw, ex, tot in ch:
                            self._fill(self.T, ex, tot, s)
                            grad[k] += float(self._dot(self.T, M).get())
                    first = False
                nm, cv, D = self._bufs(n, P)
                self._resid(nm, cv, arr["mu"], arr["count"], np.uint64(e0), range=slice(0, n))
                for k, ch in enumerate(chans):
                    for i, (M, ptr, seg, dw, ex, tot) in enumerate(ch):
                        self._launch("gath_local", n, M.data, arr["frame"].data, arr["cell"].data, ptr.data,
                                     seg.data, dw.data, ex.data, D[k].data, np.uint64(e0), np.uint64(n),
                                     np.uint64(m.n_seg), np.int32(i > 0))
                for k in range(P):
                    grad[k] -= float(self._dot(D[k][:n], nm[:n]).get())
                    for l in range(k + 1):
                        H[k, l] += float(self._dot3(D[k][:n], D[l][:n], cv[:n]).get())
        H = H + np.tril(H, -1).T
        for i, off, sig in (priors or ()):
            grad[i] += off / sig ** 2
            H[i, i] += 1.0 / sig ** 2
        return grad, H
