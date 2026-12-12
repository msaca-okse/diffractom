"""The Poisson likelihood problem of FISTAPoisson / PDHGPoisson solved with stochastic primal-dual hybrid gradient
(SPDHG; Chambolle, Ehrhardt, Richtarik & Schoenlieb 2018) over subsets of the rotation angles, with the diagonal
preconditioning of Ehrhardt et al. (2019, PET) (SPDHGPoisson).

The data are split into M subsets of angles (operator.set_omega_subsets); F = sum_m F_m. Iteration (theta = 1), for
the next subset m (a random permutation every epoch, p_m = 1 / M):

    y_m'  <- prox_{S F_m*}(y_m + S A_m x)                        (rows of subset m, closed form)
    dz    <- A_m^T (y_m' - y_m);  y_m <- y_m';  z <- z + dz;  z_bar = z + dz / p_m
    x     <- max(0, x - T (z_bar + lam))                         (support)

with S_i = gamma / (A 1)_i and T_j = min_m p_m / (gamma (A_m^T 1_counted)_j), gamma = sqrt(rho). z = A^T y is kept up to
date, so an iteration costs one subset adjoint and one subset forward: an epoch (M iterations) costs about one
iteration of PDHGPoisson, and visits every data point once. rho as in PDHGPoisson ("auto": 3e4 / mean(b)^2).

One pass over the orientation batches per iteration: the adjoint of subset m, the updates of z and x, and the forward
of the next subset of the new x, batch by batch (z_bar and A_m^T dy are never stored). Two consecutive subsets
differ (an epoch does not start with the subset that ended the previous one), so the prediction of the next subset
and the dual change of the current one share one data-sized array.

Memory. GPU: four data-sized arrays (data, dual variable, S, prediction / dual change; a background of the data
shape is a fifth) and those of the coefficient arrays x, z, T that are resident there; the others stay in host
memory and are streamed through the GPU in every pass (x and z up and down, T up). resident="auto" keeps as many on
the GPU as fit, x first. The objective of the full data needs a full forward, in a pass of its own (about 15 % of
an epoch): it is computed at the end and every diagnostics_interval epochs (default None: every epoch when verbose,
otherwise only at the end; the iterates do not depend on it).

Local basis (LocalSinglePhaseForwardOperator, flat coefficients): all coefficient arrays are on the GPU (they are
small), and an iteration is the subset adjoint, the update of the whole vector, and the next subset's forward (two
calls of the operator instead of one fused pass; the same work).

Total variation (tv > 0): F + tv sum_k TV(x_k) + G, TV the isotropic total variation of every orientation's image
(forward differences between free coefficients, i.e. those with T > 0 at both ends; Neumann at the image edges; on
the local basis between neighbouring allowed voxels of a patch). It is one more block of the serial sampling
(Ehrhardt et al. 2019): chosen with probability p_tv (tv_prob, default 1 / (M + 1)), the data subsets with
(1 - p_tv) / M each; its dual q = (qx, qy) per pixel is projected onto |q| <= tv, with the dual step
s_j = 0.99 p_tv / (4 max over the pixel's differences of (T_j + T_j')), which keeps ||S^1/2 D T^1/2||^2 <= p_tv
(each block's step condition, given T). An epoch is the permutation of the M subsets with
round(M p_tv / (1 - p_tv)) TV iterations (at least one) at random places; a TV iteration costs a pass over the
coefficient arrays only (no projection). qx and qy are two more coefficient-sized arrays (resident or streamed as x,
z, T). The objective f then includes tv x TV.

Warm starts: state (solver.state of an earlier run) holds the dual variable y and z = A^T y and continues the run (a
state without "z": z = A^T y recomputed). After the operator has changed (e.g. differentiable.set_pf_parameters),
start a new run from the current x without a state (y = 0): in the sandstone refinement the old dual variable made
the next run diverge (the spots had moved under it), a fresh one gave a steady descent. A dual start consistent
with x (y = F'(Ax)) diverged as well: where photons fall on a near-zero prediction it is huge.
"""
import warnings
import time

import numpy as np
import pyopencl as cl
import pyopencl.array as clarray

from .fista_poisson import KERNELS as POISSON_KERNELS, _periodic
from .launch import elementwise, reduction
from .pdhg_poisson import KERNELS as PDHG_KERNELS, RHO_AUTO, rho_least_squares
from .prox import support_mask_to_gpu
from .streaming import _Pinned, batch_pass, host_map, streamer_for
from ..utils.arrays import as_host, check_device, supports_streaming
from ..utils.transfer import set_device, to_device as to_dev, to_host

KERNELS = r"""
inline float pv2(__global const float *a, const ulong p, const ulong i, const float dflt){
    return p ? a[i % p] : dflt;
}

// on the rows of subset omegas: d holds A x there on entry and the dual change y' - y on exit;
// y' = prox_{S F*}(y + S Ax), y = y'   (as dual_update of PDHGPoisson)
__kernel void dual_update_sub(__global float *y, __global float *d, __global const float *sig,
                              __global const float *b, __global const float *w, const ulong pw,
                              __global const float *g, const ulong pg, __global const float *bg, const ulong pbg,
                              const float eps, __global const int *omegas, const ulong row, const ulong n)
{
    for (size_t t = get_global_id(0); t < n; t += get_global_size(0)) {
        const size_t s = t / row;
        const size_t i = (size_t)omegas[s] * row + (t - s * row);
        const float wi = pv2(w, pw, i, 1.0f);
        const float si = sig[i];
        float yn = 0.0f;
        if (wi != 0.0f && si != 0.0f) {
            const float gi = pv2(g, pg, i, 1.0f);
            const double sc = (double)wi / (double)gi;
            const double r = (double)pv2(bg, pbg, i, 0.0f) + (double)eps * gi;
            const double v = (double)y[i] + (double)si * d[i] + (double)si * r;
            const double dd = v - sc;
            yn = (float)(0.5 * (v + sc - sqrt(dd * dd + 4.0 * (double)si * sc * (double)b[i])));
        }
        d[i] = yn - y[i];
        y[i] = yn;
    }
}

// least squares (huber = 0) and Huber (huber = 1, delta in the argument eps): as dual_update_ls / dual_update_huber
// of PDHGPoisson, on the rows of subset omegas (d: A x in, the dual change out)
__kernel void dual_update_sub_ls(__global float *y, __global float *d, __global const float *sig,
                                 __global const float *b, __global const float *w, const ulong pw,
                                 __global const float *g, const ulong pg, __global const float *bg, const ulong pbg,
                                 const float eps, __global const int *omegas, const ulong row, const ulong n)
{
    for (size_t t = get_global_id(0); t < n; t += get_global_size(0)) {
        const size_t s = t / row;
        const size_t i = (size_t)omegas[s] * row + (t - s * row);
        const float wi = pv2(w, pw, i, 1.0f);
        const float si = sig[i];
        float yn = 0.0f;
        if (wi != 0.0f && si != 0.0f) {
            const double v = (double)y[i] + (double)si * d[i];
            const double c = (double)b[i] - (double)pv2(bg, pbg, i, 0.0f);
            yn = (float)((v - (double)si * c) / (1.0 + (double)si / (double)wi));
        }
        d[i] = yn - y[i];
        y[i] = yn;
    }
}

__kernel void dual_update_sub_huber(__global float *y, __global float *d, __global const float *sig,
                                    __global const float *b, __global const float *w, const ulong pw,
                                    __global const float *g, const ulong pg, __global const float *bg, const ulong pbg,
                                    const float delta, __global const int *omegas, const ulong row, const ulong n)
{
    for (size_t t = get_global_id(0); t < n; t += get_global_size(0)) {
        const size_t s = t / row;
        const size_t i = (size_t)omegas[s] * row + (t - s * row);
        const float wi = pv2(w, pw, i, 1.0f);
        const float si = sig[i];
        float yn = 0.0f;
        if (wi != 0.0f && si != 0.0f) {
            const double v = (double)y[i] + (double)si * d[i];
            const double c = (double)b[i] - (double)pv2(bg, pbg, i, 0.0f);
            const double lim = (double)wi * (double)delta;
            yn = (float)fmin(lim, fmax(-lim, (v - (double)si * c) / (1.0 + (double)si / (double)wi)));
        }
        d[i] = yn - y[i];
        y[i] = yn;
    }
}

// one batch (n elements from offsets xo, zo, to): z += dz; z_bar = z + dz / p; x = max(0, x - T (z_bar + lam))
// (0 where T = 0)
__kernel void spdhg_update(__global float *x, const ulong xo, __global float *z, const ulong zo,
                           __global const float *T, const ulong to, __global const float *dz, const float inv_p,
                           const float lam, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const float zi = z[zo + i] + dz[i];
        z[zo + i] = zi;
        const float zb = zi + inv_p * dz[i];
        const float t = T[to + i];
        x[xo + i] = t > 0.0f ? fmax(0.0f, x[xo + i] - t * (zb + lam)) : 0.0f;
    }
}

// ---- total variation block (module docstring). One pixel: the new dual (nx, ny) from the old (ox, oy), x and T at
// the pixel (j), its right (r) and lower (d) neighbours; vr0 / vd0: the neighbour exists.
inline void tv_dual_core(const float tj, const float tr, const float td, const int vr0, const int vd0,
                         const float xj, const float xr, const float xd, const float ox, const float oy,
                         const float lam, const float ps, float *nx, float *ny)
{
    const int vr = vr0 && tj > 0.0f && tr > 0.0f;
    const int vd = vd0 && tj > 0.0f && td > 0.0f;
    float m = 0.0f;
    if (vr) m = fmax(m, tj + tr);
    if (vd) m = fmax(m, tj + td);
    float ax = 0.0f, ay = 0.0f;
    if (m > 0.0f) {
        const float s = ps / (4.0f * m);
        if (vr) ax = ox + s * (xr - xj);
        if (vd) ay = oy + s * (xd - xj);
        const float nrm = sqrt(ax * ax + ay * ay);
        if (nrm > lam) { const float c = lam / nrm; ax *= c; ay *= c; }
    }
    *nx = ax;
    *ny = ay;
}

inline float tv_norm_core(const float tj, const float tr, const float td, const int vr0, const int vd0,
                          const float xj, const float xr, const float xd)
{
    const float gx = (vr0 && tj > 0.0f && tr > 0.0f) ? xr - xj : 0.0f;
    const float gy = (vd0 && tj > 0.0f && td > 0.0f) ? xd - xj : 0.0f;
    return sqrt(gx * gx + gy * gy);
}

// dense images (a batch of whole images: n elements from the offsets; dq, dz batch-sized from 0):
// q <- proj(q + s D x), dq = q' - q
__kernel void tv_dual_dense(__global const float *x, const ulong xo, __global const float *T, const ulong to,
                            __global float *qx, const ulong qxo, __global float *qy, const ulong qyo,
                            __global float *dqx, __global float *dqy, const ulong Nx, const ulong Ny,
                            const float lam, const float ps, const ulong n)
{
    const ulong npix = Nx * Ny;
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const ulong pp = i % npix, ix = pp % Nx, iy = pp / Nx;
        const int vr0 = ix + 1 < Nx, vd0 = iy + 1 < Ny;
        const float tr = vr0 ? T[to + i + 1] : 0.0f, td = vd0 ? T[to + i + Nx] : 0.0f;
        const float xr = vr0 ? x[xo + i + 1] : 0.0f, xd = vd0 ? x[xo + i + Nx] : 0.0f;
        const float ox = qx[qxo + i], oy = qy[qyo + i];
        float nx, ny;
        tv_dual_core(T[to + i], tr, td, vr0, vd0, x[xo + i], xr, xd, ox, oy, lam, ps, &nx, &ny);
        qx[qxo + i] = nx;
        qy[qyo + i] = ny;
        dqx[i] = nx - ox;
        dqy[i] = ny - oy;
    }
}

// dz = D^T dq (dq is 0 on differences that do not exist)
__kernel void tv_adjoint_dense(__global const float *dqx, __global const float *dqy, __global float *dz,
                               const ulong Nx, const ulong Ny, const ulong n)
{
    const ulong npix = Nx * Ny;
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const ulong pp = i % npix, ix = pp % Nx, iy = pp / Nx;
        float v = -dqx[i] - dqy[i];
        if (ix > 0) v += dqx[i - 1];
        if (iy > 0) v += dqy[i - Nx];
        dz[i] = v;
    }
}

__kernel void tv_value_dense(__global const float *x, const ulong xo, __global const float *T, const ulong to,
                             __global float *out, const ulong Nx, const ulong Ny, const ulong n)
{
    const ulong npix = Nx * Ny;
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const ulong pp = i % npix, ix = pp % Nx, iy = pp / Nx;
        const int vr0 = ix + 1 < Nx, vd0 = iy + 1 < Ny;
        const float tr = vr0 ? T[to + i + 1] : 0.0f, td = vd0 ? T[to + i + Nx] : 0.0f;
        const float xr = vr0 ? x[xo + i + 1] : 0.0f, xd = vd0 ? x[xo + i + Nx] : 0.0f;
        out[i] = tv_norm_core(T[to + i], tr, td, vr0, vd0, x[xo + i], xr, xd);
    }
}

// local basis: neighbour index arrays (right, down, left, up; -1: none), whole vectors
__kernel void tv_dual_local(__global const float *x, __global const float *T, __global float *qx, __global float *qy,
                            __global float *dqx, __global float *dqy, __global const int *right,
                            __global const int *down, const float lam, const float ps, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const int r = right[i], d = down[i];
        const int vr0 = r >= 0, vd0 = d >= 0;
        const float tr = vr0 ? T[r] : 0.0f, td = vd0 ? T[d] : 0.0f;
        const float xr = vr0 ? x[r] : 0.0f, xd = vd0 ? x[d] : 0.0f;
        const float ox = qx[i], oy = qy[i];
        float nx, ny;
        tv_dual_core(T[i], tr, td, vr0, vd0, x[i], xr, xd, ox, oy, lam, ps, &nx, &ny);
        qx[i] = nx;
        qy[i] = ny;
        dqx[i] = nx - ox;
        dqy[i] = ny - oy;
    }
}

__kernel void tv_adjoint_local(__global const float *dqx, __global const float *dqy, __global float *dz,
                               __global const int *left, __global const int *up, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        float v = -dqx[i] - dqy[i];
        const int l = left[i], u = up[i];
        if (l >= 0) v += dqx[l];
        if (u >= 0) v += dqy[u];
        dz[i] = v;
    }
}

__kernel void tv_value_local(__global const float *x, __global const float *T, __global float *out,
                             __global const int *right, __global const int *down, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const int r = right[i], d = down[i];
        const int vr0 = r >= 0, vd0 = d >= 0;
        out[i] = tv_norm_core(T[i], vr0 ? T[r] : 0.0f, vd0 ? T[d] : 0.0f, vr0, vd0, x[i], vr0 ? x[r] : 0.0f,
                              vd0 ? x[d] : 0.0f);
    }
}

// hierarchical total variation: sums over the orientations of a tree node per pixel (CSR ptr / idx into the flat
// coefficients) and the transposed scatter (map: the node-pixel of a flat coefficient, -1: none)
__kernel void tree_sums(__global const float *x, __global const int *ptr, __global const int *idx, __global float *s,
                        const ulong n)
{
    for (size_t j = get_global_id(0); j < n; j += get_global_size(0)) {
        float a = 0.0f;
        for (int p = ptr[j]; p < ptr[j + 1]; p++) a += x[idx[p]];
        s[j] = a;
    }
}

__kernel void tree_scatter(__global const float *w, __global const int *map, __global float *dz, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const int m = map[i];
        if (m >= 0) dz[i] += w[m];
    }
}

__kernel void tinit(__global float *T, const ulong to, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) T[to + i] = INFINITY;
}

// T = min(T, c / colsum) on the support where colsum > 0 (c = p_m / gamma; a batch from offset to, a whole number
// of images)
__kernel void tmin(__global float *T, const ulong to, __global const float *colsum, __global const uchar *supp,
                   const ulong npix, const float c, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const int inside = npix ? supp[i % npix] : 1;
        if (inside && colsum[i] > 0.0f) T[to + i] = fmin(T[to + i], c / colsum[i]);
    }
}

// T = 0 where it is still +inf (no counted data point sees the coefficient, or outside the support)
__kernel void tfinal(__global float *T, const ulong to, const ulong n)
{
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) if (isinf(T[to + i])) T[to + i] = 0.0f;
}
"""

NAMES = ("x", "z", "T")   # the coefficient-sized arrays, in the order resident="auto" keeps them on the GPU
TV_NAMES = ("qx", "qy")   # and the TV dual (tv > 0), after them
TV_SAFETY = 0.99          # the TV dual step: this fraction of its bound
MARGIN_GB = 1.5           # resident="auto": device memory left free



def _work_arrays(q, dshape, workspace):
    """The dual variable y (zeroed) and the step-size arrays sig, D: new, or the three arrays of `workspace`."""
    if workspace is None:
        return clarray.zeros(q, dshape, np.float32), clarray.empty(q, dshape, np.float32), \
            clarray.empty(q, dshape, np.float32)
    if len(workspace) != 3:
        raise ValueError("workspace must hold three data-shaped float32 arrays")
    out = []
    for a in workspace:
        if not isinstance(a, clarray.Array) or a.dtype != np.float32 or not a.flags.c_contiguous or \
                a.size != int(np.prod(dshape)):
            raise ValueError(f"workspace arrays must be C-contiguous float32 pyopencl arrays of {int(np.prod(dshape))} "
                             f"elements (the data shape {dshape})")
        out.append(a.reshape(dshape))
    out[0].fill(0.0)
    return tuple(out)

class _K:
    def __init__(self, prg, names):
        for nm in names:
            setattr(self, nm, cl.Kernel(prg, nm))


class _Coeff:
    """A coefficient-sized array: on the GPU (dev) or in host memory (flat host array, with staging buffers)."""

    def __init__(self, dev=None, host=None, pin_up=None, pin_dn=None, slots=None):
        self.dev, self.host, self.pin_up, self.pin_dn, self.slots = dev, host, pin_up, pin_dn, slots

    def buf(self, s, off):
        """(buffer, element offset) of the current batch: slot s, or offset off in the resident array."""
        return (self.dev.data, off) if self.dev is not None else (self.slots[s].data, 0)


def _objective_every(diagnostics_interval, verbose):
    """Epochs between evaluations of the full objective (a forward pass of its own): diagnostics_interval, or (None)
    every epoch when verbose and otherwise none before the end (0)."""
    if diagnostics_interval is None:
        return 1 if verbose else 0
    return max(1, int(diagnostics_interval))


class SPDHGPoisson:
    """SPDHG over omega subsets for the Poisson deviance (module docstring)."""

    def __init__(self, operator, *, subsets=8, prox_kind="nonneg", lam=0.0, support="fov", eps_counts=1e-3, rho="auto",
                 seed=0, resident="auto", tv=0.0, tv_prob=None, tv_tree=None, loss="poisson", huber_delta=np.inf):
        """subsets: the number of interleaved angle subsets, or a list of angle-index arrays (both passed to
        operator.set_omega_subsets, which needs the native or FFT projector and a sparse PF mode; also the
        local-basis operator). Angles in no subset are not fitted (e.g. held out for validation). seed: the order of
        the subsets within each epoch. rho: as PDHGPoisson's ("auto" = 3e4 / mean(b)^2). Measured (held-out
        deviance after 100 epochs, M 4-16): sandstone quartz rings (DanMAX 2026, local basis, gain ~20 data units
        per photon, ~3 photons per data point) best at 0.01-0.1 x auto, 0.15 % better than auto; the noise-free
        example data best at 1-100 x auto, ~3 % better than auto. M 4, 8, 16 within 0.02 %.

        resident: which of the coefficient arrays x, z (= A^T y), T (the primal steps) and, with tv, qx, qy stay on
        the GPU when x0 is a NumPy array: "auto" (as many as fit in the free device memory, in this order), "all",
        "none" (all streamed from host memory), or a list of names. With a pyopencl x0 all are on the GPU.

        tv: weight of the total variation of every orientation's image (module docstring), in the units of the
        data term (photons, i.e. data / gain) per coefficient unit; 0: none. A scale: tv = c D(x0) / TV(x0) at an
        unregularised fit x0 (D the deviance as in final_f). README example (tailored grid, 543 orientations, held-out
        angles): c 0.01-0.03 removed most of the speckle (nearly empty voxels inside grains 107 -> 11-36 after 100
        epochs) and lowered the held-out deviance by 0.8 %; c 0.1 and more smoothed too much. Sandstone (DanMAX 2026,
        porous, local basis, 12 refinement steps): no gain (held-out deviance +0.04 / +0.4 / +3.4 % at c 0.001 / 0.01
        / 0.1; it fills low-density voxels the data prefer empty). Hence tv = 0 by default. tv_prob: the probability
        of the TV block (default 1 / (M + 1); 0.5 gave the same results there at more TV iterations). tv_tree: an
        OrientationTree (optimization/orientation_tree.py): the hierarchical total variation over its nested orientation
        cells instead of one image per orientation (local coefficient layout only); tv is then per radian.

        loss: "poisson" (default), "least_squares" (w / 2 (A x + bg - b)^2) or "huber" (w h_delta(A x + bg - b),
        huber_delta in data units): the dual step of PDHGPoisson's loss of the same name on the subset's rows; the
        "auto" rho of the last two is PDHGPoisson's for least squares (the weights and the operator's row sums), and
        lam, tv are then in the units of that loss."""
        if loss not in ("poisson", "least_squares", "huber"):
            raise ValueError("loss must be 'poisson', 'least_squares' or 'huber'")
        if loss == "huber" and not np.isfinite(huber_delta):
            loss = "least_squares"
        self.loss_kind = loss
        self.huber_delta = float(huber_delta)
        if prox_kind not in ("nonneg", "nonneg_l1"):
            raise ValueError("SPDHGPoisson supports prox_kind 'nonneg' and 'nonneg_l1'")
        if not (resident in ("auto", "all", "none") or set(resident) <= set(NAMES + TV_NAMES)):
            raise ValueError(f"resident must be 'auto', 'all', 'none' or a list of names from {NAMES + TV_NAMES}")
        self.op = operator
        self.ctx, self.queue = operator.ctx, operator.queue
        self.subsets = operator.set_omega_subsets(subsets)
        self.M = len(self.subsets)
        if lam and prox_kind != "nonneg_l1":
            warnings.warn(f"lam={lam} is ignored with prox_kind={prox_kind!r}; use prox_kind='nonneg_l1'",
                          stacklevel=2)
        self.lam = float(lam) if prox_kind == "nonneg_l1" else 0.0
        self.eps_counts = float(eps_counts)
        self.rho = rho if rho == "auto" else float(rho)
        self.rng = np.random.default_rng(seed)
        self.resident = resident
        self.tv = float(tv)
        if self.tv < 0:
            raise ValueError("tv must be >= 0")
        self.tv_tree = tv_tree                    # optimization.orientation_tree.OrientationTree: hierarchical TV (local basis)
        if tv_tree is not None and self.tv <= 0:
            raise ValueError("tv_tree needs tv > 0")
        self.tv_prob = (1.0 / (self.M + 1) if tv_prob is None else float(tv_prob)) if self.tv > 0 else 0.0
        if self.tv > 0 and not 0 < self.tv_prob < 1:
            raise ValueError("tv_prob must be in (0, 1)")
        self._n_tv = max(1, int(round(self.M * self.tv_prob / (1 - self.tv_prob)))) if self.tv > 0 else 0
        self._names = NAMES + (TV_NAMES if self.tv > 0 else ())
        # step probabilities: data subsets (1 - p_tv) / M each (exactly 1 / M without TV), the TV block p_tv
        self._p_data = (1.0 - self.tv_prob) / self.M
        self._inv_p_data = float(self.M) if self.tv == 0 else 1.0 / self._p_data
        self._last = None   # the last subset of the previous epoch
        self.support_gpu = support_mask_to_gpu(self.queue, operator, support)
        self._prg = cl.Program(self.ctx, KERNELS).build()
        self.k = _K(self._prg,
                    ("dual_update_sub", "spdhg_update", "tinit", "tmin", "tfinal", "tv_dual_dense",
                     "tv_adjoint_dense", "tv_value_dense", "tv_dual_local", "tv_adjoint_local", "tv_value_local", "tree_sums", "tree_scatter"))
        self.pk = _K(cl.Program(self.ctx, POISSON_KERNELS).build(),
                     ("poisson_value_grad", "support_ones", "project_support"))
        self.dk = _K(cl.Program(self.ctx, PDHG_KERNELS).build(), ("dual_steps", "set_mask_ones", "mean_counted",
                                                                  "ls_value", "huber_value"))
        if loss != "poisson":
            self.k.dual_update_sub = cl.Kernel(self._prg, f"dual_update_sub_{'ls' if loss == 'least_squares' else 'huber'}")
        self._dual_scalar = np.float32(self.huber_delta if loss == "huber" else eps_counts)
        self.state = None

    # ---------------------------------------------------------------- helpers
    def _epoch_order(self):
        """The subsets of the next epoch: a random permutation that does not start with the last subset of the
        previous epoch (so that two consecutive subsets differ)."""
        perm = self.rng.permutation(self.M)
        if self.M > 1 and int(perm[0]) == self._last:
            perm[[0, 1]] = perm[[1, 0]]
        self._last = int(perm[-1])
        return [int(m) for m in perm]

    def _epoch_sequence(self):
        """The blocks of the next epoch: the subsets (_epoch_order) and, with tv, the TV block (-1) inserted
        _n_tv times at random places (without tv the random numbers drawn are those of _epoch_order alone)."""
        order = self._epoch_order()
        if self.tv <= 0:
            return order
        n = len(order) + self._n_tv
        tv_at = set(int(i) for i in self.rng.choice(n, self._n_tv, replace=False))
        it = iter(order)
        return [-1 if i in tv_at else next(it) for i in range(n)]

    def _deviance(self, mu):
        g, l, n, ng = reduction(mu.size)
        if self.loss_kind == "least_squares":
            self.dk.ls_value(self.queue, g, l, mu.data, self.b.data, self.w.data, np.uint64(self.pw), self.bg.data,
                             np.uint64(self.pbg), n, self._part.data, cl.LocalMemory(8 * l[0]))
            return float(self._part[:ng].get().sum())
        if self.loss_kind == "huber":
            self.dk.huber_value(self.queue, g, l, mu.data, self.b.data, self.w.data, np.uint64(self.pw), self.bg.data,
                                np.uint64(self.pbg), np.float32(self.huber_delta), n, self._part.data,
                                cl.LocalMemory(8 * l[0]))
            return float(self._part[:ng].get().sum())
        self.pk.poisson_value_grad(self.queue, g, l, mu.data, self.b.data, self.w.data, np.uint64(self.pw),
                                   self.g.data, np.uint64(self.pg), self.bg.data, np.uint64(self.pbg),
                                   np.float32(self.eps_counts), np.int32(0), np.int32(0), np.float32(1.0), n,
                                   self._part.data, cl.LocalMemory(8 * l[0]))
        return float(self._part[:ng].get().sum())

    def _mean_counted(self, a):
        """Mean of a data-shaped GPU array over the counted points (weight != 0)."""
        rg, rl, rn, rng_ = reduction(int(a.size))
        self.dk.mean_counted(self.queue, rg, rl, a.data, self.w.data, np.uint64(self.pw), rn, self._part.data,
                             cl.LocalMemory(2 * 8 * rl[0]))
        sa, sn = self._part[:2 * rng_].get().reshape(2, rng_).sum(axis=1)
        return float(sa / max(sn, 1.0))

    def _gain_mean(self):
        return 1.0 if self.pg == 0 else float(clarray.sum(self.g).get()) / int(self.g.size)

    def _dual(self, m):
        """Dual update on the rows of subset m (A_m x in D there; afterwards the dual change)."""
        row = int(np.prod(self.op.data_shape[1:]))
        n_sub = len(self.subsets[m]) * row
        self.k.dual_update_sub(self.queue, (min(n_sub, 1 << 24),), None, self.y.data, self.D.data, self.sig.data,
                               self.b.data, self.w.data, np.uint64(self.pw), self.g.data, np.uint64(self.pg),
                               self.bg.data, np.uint64(self.pbg), self._dual_scalar,
                               self.op._sub_omegas[m].data, np.uint64(row), np.uint64(n_sub))

    def _data_plan(self, dshape, b, weights, gain, background, workspace, coef_arrays, device=None):
        """The GPU memory of a run's data-sized arrays, checked before anything is allocated (self.memory_plan: a
        diffractom.memory.MemoryPlan, {"data_gb", "coefficient_gb", "free_gb"} with the buffers). Data-sized: b
        (unless given on the GPU), the weights, gain and background given as host arrays, and the dual variable and
        the two step-size arrays (unless a workspace is lent). coef_arrays: the number of coefficient values that
        must be on the GPU in any case. Raises MemoryError when they do not fit in the free memory (NVML, else the
        device size minus the operator's buffers) after MARGIN_GB, instead of failing in a kernel launch later.
        device: a diffractom.memory.Device (or GPU name) to plan for instead of the queue's device."""
        from ..memory import MemoryPlan, device_for, fail, operator_bytes
        gb = 1024 ** 3
        n = int(np.prod(dshape))
        dv = device_for(self.queue, device)
        plan = MemoryPlan("SPDHG", dv, held=operator_bytes(self.op), margin_gb=MARGIN_GB)
        if not isinstance(b, clarray.Array):
            plan.add("data b", 4 * n)
        for nm, a in (("weights", weights), ("gain", gain), ("background", background)):
            if a is not None and not isinstance(a, clarray.Array):
                plan.add(nm, 4 * int(np.size(a)))
        if workspace is None:
            plan.add("dual variable, two step-size arrays", 4 * n, 3)
        need = plan.need
        coef = 4 * int(coef_arrays)
        plan.add("coefficient values always on the GPU", coef)
        free = plan.available
        plan.update({"data_gb": need / gb, "coefficient_gb": coef / gb, "free_gb": free / gb})
        self.memory_plan = plan
        if 4 * n > dv.max_alloc:
            raise fail(plan, f"SPDHG: a data array ({4 * n / gb:.2f} GB) is larger than the device's largest buffer "
                             f"({dv.max_alloc / gb:.2f} GB); bin the data (fewer angles, eta bins or "
                             f"translations)\n{plan.table()}")
        if need + coef > free:
            raise fail(plan, f"SPDHG: the data-sized arrays need {need / gb:.2f} GB (+ {coef / gb:.2f} GB of "
                             f"coefficient arrays), {free / gb:.2f} GB free after a {MARGIN_GB} GB margin; give b "
                             f"on the GPU, lend a workspace (OrientationRefiner does), or bin the data"
                             f"\n{plan.table()}")
        return plan

    def plan_memory(self, x0=None, b=None, weights=None, gain=None, background=None, workspace=None, device=None):
        """The MemoryPlan of a run with these inputs, without allocating or running anything (diffractom.memory):
        the data-sized arrays as run checks them, then which coefficient arrays (x, z, T) resident="auto" would keep
        on the GPU, estimated from the memory left after the data (run decides with the free memory it then sees)
        and the staging buffers of the streamed ones. b None: a host array of the data shape. device: a
        diffractom.memory.Device or a GPU name (KNOWN_GPUS). A plan that does not fit is returned (plan.fits False)."""
        from ..memory import dry
        op = self.op
        cshape, dshape = tuple(op.coeff_shape), tuple(op.data_shape)
        if b is None:
            b = np.broadcast_to(np.float32(0), dshape)
        x_on_gpu = isinstance(x0, clarray.Array)
        nc = int(np.prod(cshape))
        if getattr(op, "coefficient_layout", "dense") == "local":
            return dry(lambda: self._data_plan(dshape, b, weights, gain, background, workspace, 4 * nc, device))
        npix, kmax = op.Nx * op.Ny, op.K_batch_max
        plan = dry(lambda: self._data_plan(dshape, b, weights, gain, background, workspace,
                                           npix * kmax + (nc if x_on_gpu else 0), device))
        if not plan.fits:
            return plan
        self._choose_resident(x_on_gpu, cshape, plan)
        return plan

    def _choose_resident(self, x_on_gpu, cshape, plan=None):
        """Which coefficient arrays stay on the GPU (resident="auto": as many of x, z, T, in that order, as fit), and
        their buffers recorded in the plan. The memory left is the plan's: the free memory before the run minus the
        data-sized arrays and the staging of the streamed ones; not the driver's free memory after the data buffers
        were created (OpenCL commits a buffer at its first use, so that figure still counted them as free and the
        run could fail in a kernel launch: MA-4752 full resolution, 2026-12-12)."""
        plan = self.memory_plan if plan is None else plan
        names, nbytes = self._names, 4 * int(np.prod(cshape))
        npix, kmax = self.op.Nx * self.op.Ny, self.op.K_batch_max
        staging = (16 + (14 if self.tv > 0 else 0)) * 4 * npix * kmax
        if x_on_gpu or not supports_streaming(self.op) or self.resident == "all":
            res = list(names)
        elif self.resident == "none":
            res = []
        elif self.resident != "auto":
            res = [m for m in names if m in set(self.resident)]
        elif nbytes > plan.device.max_alloc:            # larger than the device's largest buffer: stream all
            res = []
        else:
            left = plan.available - plan.need - staging
            res = list(names[:min(max(0, int(left // nbytes)), len(names))])
        plan["resident"] = tuple(res)
        plan.add("resident coefficient arrays (" + ", ".join(res) + ")" if res else "resident coefficient arrays",
                 nbytes, len(res) - (1 if x_on_gpu and "x" in res else 0))
        if len(res) < len(names):
            plan.add("streamer staging (+ T, TV slots)", staging)
        return set(res)

    def _pass(self, adj, fwd, tv=False):
        """One pass over the orientation batches. adj (a subset whose dual change is in D, or None): its adjoint,
        z += it, x updated; tv: the TV block's dual update, z += D^T dq, x updated (instead of adj); fwd (a subset,
        "full" or None): the forward of the (new) x added to D."""
        op, q, A = self.op, self.queue, self.arrays
        npix, kmax = op.Nx * op.Ny, op.K_batch_max
        inv_p, lam = np.float32(self._inv_p_data), np.float32(self.lam)
        sub = None if fwd == "full" else fwd
        x, z, T = A["x"], A["z"], A["T"]
        upd = adj is not None or tv
        ups, dns = [], []
        if x.dev is None:
            ups.append((x.host, x.pin_up, x.slots))
            if upd:
                dns.append((x.host, x.pin_dn, x.slots))
        if upd:
            if z.dev is None:
                ups.append((z.host, z.pin_up, z.slots))
                dns.append((z.host, z.pin_dn, z.slots))
            if T.dev is None:
                ups.append((T.host, T.pin_up, T.slots))
        if tv:
            for nm in TV_NAMES:
                c = A[nm]
                if c.dev is None:
                    ups.append((c.host, c.pin_up, c.slots))
                    dns.append((c.host, c.pin_dn, c.slots))

        def compute(ib, s, n):
            k0 = op.batches[ib]["k_start"]
            off = k0 * npix
            if upd:
                (xb, xo), (zb, zo), (tb, to) = x.buf(s, off), z.buf(s, off), T.buf(s, off)
                g1, n1 = elementwise(n)
                if adj is not None:
                    op._adjoint_batch(self.D, ib, self.dz, 0, kmax, subset=adj)
                    ip = inv_p
                else:
                    (qxb, qxo), (qyb, qyo) = A["qx"].buf(s, off), A["qy"].buf(s, off)
                    self.k.tv_dual_dense(q, g1, None, xb, np.uint64(xo), tb, np.uint64(to), qxb, np.uint64(qxo), qyb,
                                         np.uint64(qyo), self.dqx.data, self.dqy.data, np.uint64(op.Nx),
                                         np.uint64(op.Ny), np.float32(self.tv), np.float32(TV_SAFETY * self.tv_prob),
                                         n1)
                    self.k.tv_adjoint_dense(q, g1, None, self.dqx.data, self.dqy.data, self.dz.data, np.uint64(op.Nx),
                                            np.uint64(op.Ny), n1)
                    ip = np.float32(1.0 / self.tv_prob)
                self.k.spdhg_update(q, g1, None, xb, np.uint64(xo), zb, np.uint64(zo), tb, np.uint64(to),
                                    self.dz.data, ip, lam, n1)
            if fwd is not None:
                if x.dev is not None:
                    op._direct_batch(x.dev, k0, op.K, ib, self.D, sub)
                else:
                    op._direct_batch(x.slots[s], 0, kmax, ib, self.D, sub)

        self._run_pass(ups, dns, compute)

    def _tv_value(self):
        """sum_k TV(x_k) (dense layout; a pass over the batches)."""
        op, q, A = self.op, self.queue, self.arrays
        npix = op.Nx * op.Ny
        x, T = A["x"], A["T"]
        ups = [(c.host, c.pin_up, c.slots) for c in (x, T) if c.dev is None]
        parts = []

        def compute(ib, s, n):
            off = op.batches[ib]["k_start"] * npix
            (xb, xo), (tb, to) = x.buf(s, off), T.buf(s, off)
            g1, n1 = elementwise(n)
            self.k.tv_value_dense(q, g1, None, xb, np.uint64(xo), tb, np.uint64(to), self.dz.data, np.uint64(op.Nx),
                                  np.uint64(op.Ny), n1)
            parts.append(clarray.sum(self.dz[:n], dtype=np.float64))
        self._run_pass(ups, [], compute)
        return float(sum(float(v.get()) for v in parts))

    def _run_pass(self, ups, dns, compute):
        op = self.op
        if ups or dns:
            batch_pass(self.st, ups, dns, compute)
        else:
            for ib, b in enumerate(op.batches):
                compute(ib, ib % 2, op.Nx * op.Ny * b["K_batch"])

    # ---------------------------------------------------------------- run
    def run(self, x0, b, n_epochs, *, weights=None, gain=None, background=None, verbose=0, diagnostics_interval=None,
            callback=None, state=None, workspace=None):
        """As PDHGPoisson.run, in epochs (n_epochs passes over all subsets). x0: a pyopencl array (all coefficient
        arrays on the GPU; returned, updated) or a NumPy array (updated in place if it is C-contiguous float32,
        else converted; the coefficient arrays not resident on the GPU, see `resident`, are streamed from host
        memory). callback(epoch, x, stats) after every epoch (a true return value stops the run; x is a host array
        for a NumPy x0). state: solver.state of an earlier run (z = A^T y and the dual variable y), to continue it
        from the x it returned (without "z": z recomputed as A^T y). After the operator has changed (e.g.
        differentiable.set_pf_parameters), start without a state (y = 0) from the current x: continuing the old dual
        variable diverged in tests (sandstone refinement), restarting it did not. diagnostics_interval: the objective
        (a full forward pass) every that many epochs and at the end; None (default): every epoch when verbose,
        otherwise only at the end (stats["f"] is None in the epochs without it). workspace: three data-shaped
        C-contiguous float32 pyopencl arrays (a tuple) that the run uses for its dual variable and step sizes instead
        of allocating its own (their contents are overwritten; they are not released): an OrientationRefiner lends
        its prediction and gradient buffers to the refit this way, so a refinement needs no more GPU memory than
        the fit itself."""
        if getattr(self.op, "coefficient_layout", "dense") == "local":
            return self._run_local(x0, b, n_epochs, weights, gain, background, verbose, diagnostics_interval,
                                   callback, state, workspace)
        if self.tv_tree is not None:
            raise NotImplementedError("tv_tree needs an operator with the local coefficient layout")
        if self.tv > 0 and state is not None and state.get("z") is None:
            raise ValueError("continuing a TV run needs the state's z")
        t_start = time.perf_counter()
        q, op = self.queue, self.op
        cshape, dshape = tuple(op.coeff_shape), tuple(op.data_shape)
        npix, kmax = op.Nx * op.Ny, op.K_batch_max
        x_on_gpu = isinstance(x0, clarray.Array)
        # at least the batch work array dz, and x if it is given on the GPU (the others may be streamed)
        self._data_plan(dshape, b, weights, gain, background, workspace,
                        npix * kmax + (int(np.prod(cshape)) if x_on_gpu else 0))
        uploaded = []
        host_x = None if x_on_gpu else as_host(x0, cshape, "x0")
        x_dev = check_device(x0, cshape, "x0") if x_on_gpu else None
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
        _, _, _, ng = reduction(int(np.prod(dshape)))
        self._part = clarray.empty(q, (2 * ng,), np.float64)
        npx = np.uint64(self.support_gpu.size) if self.support_gpu is not None else np.uint64(0)
        supp = self.support_gpu.data if self.support_gpu is not None else dummy_u8.data
        gd, nd = elementwise(int(np.prod(dshape)))
        self.y, self.sig, self.D = _work_arrays(q, dshape, workspace)
        self.dz = clarray.empty(q, (npix * kmax,), np.float32)

        rho = self.rho
        if rho == "auto" and self.loss_kind != "poisson":
            rho = rho_least_squares(op, self.support_gpu, self.w, self.pw, dshape, cshape)
        elif rho == "auto":
            rg, rl, rn, rng_ = reduction(int(np.prod(dshape)))
            self.dk.mean_counted(q, rg, rl, self.b.data, self.w.data, np.uint64(self.pw), rn, self._part.data,
                                 cl.LocalMemory(2 * 8 * rl[0]))
            sb, sn = self._part[:2 * rng_].get().reshape(2, rng_).sum(axis=1)
            mean_b = sb / max(sn, 1.0)
            rho = RHO_AUTO / mean_b ** 2 if mean_b > 0 else 1.0
        self.rho_used = float(rho)
        gamma = np.sqrt(rho)
        p = self._p_data

        # the coefficient arrays: on the GPU or in host memory
        res = self._choose_resident(x_on_gpu, cshape)
        self.memory_plan.check(hint="the streamed coefficient arrays need the staging buffers counted above: build the "
                                    "operator with a smaller max_gb (smaller orientation batches, less staging), or "
                                    "bin the data")
        self.resident_used = tuple(n for n in self._names if n in res)
        self.st = streamer_for(op) if len(res) < len(self._names) else None
        extra = []   # T's staging buffers
        A = {}
        if "x" in res:
            if x_dev is None:
                x_dev = to_dev(q, host_x)
            A["x"] = _Coeff(dev=x_dev)
        else:
            A["x"] = _Coeff(host=host_x.reshape(-1), pin_up=self.st.pin_up["x"], pin_dn=self.st.pin_dn["x"],
                            slots=self.st.xs)
        z_given = state is not None and state.get("z") is not None
        if "z" in res:
            zd = clarray.zeros(q, cshape, np.float32)
            if z_given:
                set_device(zd, as_host(state["z"], cshape, "state['z']"))
            A["z"] = _Coeff(dev=zd)
        else:
            zh = np.zeros(int(np.prod(cshape)), np.float32) if not z_given else \
                np.array(as_host(state["z"], cshape, "state['z']").reshape(-1))
            A["z"] = _Coeff(host=zh, pin_up=self.st.pin_up["y"], pin_dn=self.st.pin_dn["y"], slots=self.st.ys)
        if "T" in res:
            A["T"] = _Coeff(dev=clarray.empty(q, cshape, np.float32))
        else:
            tp = [_Pinned(self.ctx, q, npix * kmax) for _ in range(2)]
            ts = [clarray.empty(q, (npix * kmax,), np.float32) for _ in range(2)]
            extra = tp + ts
            A["T"] = _Coeff(host=np.empty(int(np.prod(cshape)), np.float32), pin_up=tp, pin_dn=self.st.pin_dn["y"],
                            slots=ts)
        if self.tv > 0:
            for nm in TV_NAMES:
                given = state is not None and state.get(nm) is not None
                if nm in res:
                    qd = clarray.zeros(q, cshape, np.float32)
                    if given:
                        set_device(qd, as_host(state[nm], cshape, f"state['{nm}']"))
                    A[nm] = _Coeff(dev=qd)
                else:
                    pu = [_Pinned(self.ctx, q, npix * kmax) for _ in range(2)]
                    pd = [_Pinned(self.ctx, q, npix * kmax) for _ in range(2)]
                    sl = [clarray.empty(q, (npix * kmax,), np.float32) for _ in range(2)]
                    extra += pu + pd + sl
                    qh = np.zeros(int(np.prod(cshape)), np.float32) if not given else \
                        np.array(as_host(state[nm], cshape, f"state['{nm}']").reshape(-1))
                    A[nm] = _Coeff(host=qh, pin_up=pu, pin_dn=pd, slots=sl)
            self.dqx = clarray.empty(q, (npix * kmax,), np.float32)
            self.dqy = clarray.empty(q, (npix * kmax,), np.float32)
        self.arrays = A

        # S from the row sums A 1_S (batches of ones made on the GPU)
        self.D.fill(0.0)
        for ib, bt in enumerate(op.batches):
            g1, n1 = elementwise(npix * bt["K_batch"])
            self.pk.support_ones(q, g1, None, self.dz.data, supp, npx, n1)
            op._direct_batch(self.dz, 0, kmax, ib, self.D)
        self.scales = {"row_sum_mean": self._mean_counted(self.D), "b_mean": self._mean_counted(self.b),
                       "gain_mean": self._gain_mean()}
        self.dk.dual_steps(q, gd, None, self.sig.data, self.D.data, self.w.data, np.uint64(self.pw),
                           np.float32(gamma), nd)
        # T from the subsets' column sums over the counted points
        self.dk.set_mask_ones(q, gd, None, self.D.data, self.w.data, np.uint64(self.pw), nd)
        Tc = A["T"]

        def steps(ib, s, n):
            tb, to = Tc.buf(s, op.batches[ib]["k_start"] * npix)
            g1, n1 = elementwise(n)
            self.k.tinit(q, g1, None, tb, np.uint64(to), n1)
            for m in range(self.M):
                op._adjoint_batch(self.D, ib, self.dz, 0, kmax, subset=m)
                self.k.tmin(q, g1, None, tb, np.uint64(to), self.dz.data, supp, npx, np.float32(p / gamma), n1)
            self.k.tfinal(q, g1, None, tb, np.uint64(to), n1)
        self._run_pass([], [] if Tc.dev is not None else [(Tc.host, Tc.pin_dn, Tc.slots)], steps)
        # x on the support, >= 0
        if A["x"].dev is not None:
            gx, nx = elementwise(A["x"].dev.size)
            self.pk.project_support(q, gx, None, A["x"].dev.data, supp, npx, nx)
        else:
            xf = A["x"].host
            host_map(self.st, lambda a, b_: np.maximum(xf[a:b_], 0, out=xf[a:b_]), xf.size)
            if self.support_gpu is not None:
                inside = self.support_gpu.get().astype(bool).ravel()
                if not inside.all():
                    xf.reshape(op.K, npix)[:, ~inside] = 0.0
        if state is not None:
            set_device(self.y, as_host(state["y"], dshape, "state['y']"))
        if state is not None and not z_given:
            if A["z"].dev is not None:               # z = A^T y of this operator
                op.adjoint_cl(self.y, A["z"].dev)
            else:
                A["z"].host[:] = np.asarray(op.adjoint(to_host(self.y)), np.float32).reshape(-1)
        t_setup = time.perf_counter() - t_start

        ep0 = int(state["epoch"]) if state is not None else 0
        self.iter_stats = []
        f = float("nan")
        every_f = _objective_every(diagnostics_interval, verbose)
        seq = self._epoch_sequence()
        if seq[0] >= 0:
            op.zero_subset_rows(self.D, seq[0])
            self._pass(None, seq[0])
        for e in range(n_epochs):
            ep = ep0 + e + 1
            last = e + 1 == n_epochs
            want_f = last or (every_f > 0 and (e + 1) % every_f == 0)
            nseq = None
            for j, blk in enumerate(seq):
                end_of_epoch = j + 1 == len(seq)
                if not end_of_epoch:
                    nb = seq[j + 1]
                elif not last:
                    nseq = self._epoch_sequence()
                    nb = nseq[0]
                else:
                    nb = None
                adj = blk if blk >= 0 else None          # a data subset, or the TV block (-1)
                m_next = nb if nb is not None and nb >= 0 else None
                if adj is not None:
                    self._dual(adj)
                if (end_of_epoch and want_f) or nb is None or (m_next is not None and m_next == adj):
                    self._pass(adj, None, tv=adj is None)   # adjoint or TV dual, updates
                    if (end_of_epoch and want_f) or m_next is not None:
                        self.D.fill(0.0)
                        self._pass(None, "full")     # A x on every row (the next subset's among them)
                        if end_of_epoch and want_f:
                            f = self._deviance(self.D)
                            if self.tv > 0:
                                f += self.tv * self._tv_value()
                else:
                    if m_next is not None:
                        op.zero_subset_rows(self.D, m_next)
                    self._pass(adj, m_next, tv=adj is None)   # updates, forward of the next subset
            if nseq is not None:
                seq = nseq
            q.finish()
            stats = {"epoch": ep, "f": f if want_f else None, "rho": self.rho_used,
                     "time": time.perf_counter() - t_start}
            self.iter_stats.append(stats)
            stop = False
            if callback is not None:
                if x_on_gpu or A["x"].dev is None:
                    xc = x_dev if x_on_gpu else host_x
                else:   # x resident for a NumPy x0: a host copy for the callback
                    to_host(A["x"].dev, out=host_x)
                    xc = host_x
                stop = bool(callback(ep, xc, stats))
            if verbose and want_f:
                print(f"[spdhg epoch {ep:4d}] f={f:.8e} {time.perf_counter() - t_start:.1f} s", flush=True)
            if stop:
                break
        q.finish()
        z = A["z"]
        self.state = {"epoch": ep0 + len(self.iter_stats),
                      "z": to_host(z.dev) if z.dev is not None else z.host.reshape(cshape), "y": to_host(self.y)}
        if self.tv > 0:
            for nm in TV_NAMES:
                c = A[nm]
                self.state[nm] = to_host(c.dev) if c.dev is not None else c.host.reshape(cshape)
        self.final_stats = {"epochs": len(self.iter_stats), "final_f": f, "setup_s": t_setup, "rho": self.rho_used,
                            "subsets": self.M, "resident": self.resident_used, "time": time.perf_counter() - t_start,
                            "tv": self.tv, "tv_prob": self.tv_prob, **self.scales}
        if A["x"].dev is not None and not x_on_gpu:
            to_host(A["x"].dev, out=host_x)
            A["x"].dev.base_data.release()
        for c in [A["z"], A["T"]] + [A[nm] for nm in TV_NAMES if nm in A]:
            if c.dev is not None:
                c.dev.base_data.release()
        if self.tv > 0:
            self.dqx.base_data.release()
            self.dqy.base_data.release()
            self.dqx = self.dqy = None
        for a in extra:
            if isinstance(a, _Pinned):
                a.release()
            else:
                a.base_data.release()
        for a in ((self.dz,) if workspace is not None else (self.y, self.sig, self.D, self.dz)):
            a.base_data.release()
        del uploaded
        self.b = self.w = self.g = self.bg = self._part = self.y = self.sig = self.D = self.dz = None
        self.arrays = self.st = None
        return x_dev if x_on_gpu else host_x

    # ---------------------------------------------------------------- local basis
    def _run_local(self, x0, b, n_epochs, weights, gain, background, verbose, diagnostics_interval, callback, state,
                   workspace=None):
        """run() for an operator with flat coefficients (coefficient_layout "local"): every array on the GPU."""
        t_start = time.perf_counter()
        q, op = self.queue, self.op
        cshape, dshape = tuple(op.coeff_shape), tuple(op.data_shape)
        nc = int(np.prod(cshape))
        self._data_plan(dshape, b, weights, gain, background, workspace, 4 * nc)   # x, z, T, dz on the GPU
        uploaded = []
        x_on_gpu = isinstance(x0, clarray.Array)
        host_x = None if x_on_gpu else as_host(x0, cshape, "x0")
        x = check_device(x0, cshape, "x0") if x_on_gpu else to_dev(q, host_x)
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
        _, _, _, ng = reduction(int(np.prod(dshape)))
        self._part = clarray.empty(q, (2 * ng,), np.float64)
        gd, nd = elementwise(int(np.prod(dshape)))
        gc, ncc = elementwise(nc)
        self.y, self.sig, self.D = _work_arrays(q, dshape, workspace)
        z = clarray.zeros(q, cshape, np.float32)
        T = clarray.empty(q, cshape, np.float32)
        dz = clarray.empty(q, cshape, np.float32)

        rho = self.rho
        if rho == "auto" and self.loss_kind != "poisson":
            rho = rho_least_squares(op, self.support_gpu, self.w, self.pw, dshape, cshape)
        elif rho == "auto":
            rg, rl, rn, rng_ = reduction(int(np.prod(dshape)))
            self.dk.mean_counted(q, rg, rl, self.b.data, self.w.data, np.uint64(self.pw), rn, self._part.data,
                                 cl.LocalMemory(2 * 8 * rl[0]))
            sb, sn = self._part[:2 * rng_].get().reshape(2, rng_).sum(axis=1)
            mean_b = sb / max(sn, 1.0)
            rho = RHO_AUTO / mean_b ** 2 if mean_b > 0 else 1.0
        self.rho_used = float(rho)
        gamma = np.sqrt(rho)
        p = self._p_data
        self.resident_used = self._names

        # S from the row sums A 1 (1 on the allowed coefficients), T from the subsets' column sums over the counted
        # points
        ones = clarray.to_device(q, np.ascontiguousarray(op.coefficient_mask(), np.float32))
        op.direct_cl(ones, self.D)
        ones.base_data.release()
        self.scales = {"row_sum_mean": self._mean_counted(self.D), "b_mean": self._mean_counted(self.b),
                       "gain_mean": self._gain_mean()}
        self.dk.dual_steps(q, gd, None, self.sig.data, self.D.data, self.w.data, np.uint64(self.pw),
                           np.float32(gamma), nd)
        self.dk.set_mask_ones(q, gd, None, self.D.data, self.w.data, np.uint64(self.pw), nd)
        self.k.tinit(q, gc, None, T.data, np.uint64(0), ncc)
        for m in range(self.M):
            op.adjoint_cl(self.D, dz, subset=m)
            self.k.tmin(q, gc, None, T.data, np.uint64(0), dz.data, dummy_u8.data, np.uint64(0),
                        np.float32(p / gamma), ncc)
        self.k.tfinal(q, gc, None, T.data, np.uint64(0), ncc)
        self.pk.project_support(q, gc, None, x.data, dummy_u8.data, np.uint64(0), ncc)
        if self.tv > 0:
            qx, qy = clarray.zeros(q, cshape, np.float32), clarray.zeros(q, cshape, np.float32)
            dqx, dqy = clarray.empty(q, cshape, np.float32), clarray.empty(q, cshape, np.float32)
            nbr = [clarray.to_device(q, a) for a in patch_neighbours(op)]   # right, down, left, up
            levels = _tree_levels(q, op, self.tv_tree, T, elementwise) if self.tv_tree is not None else []
            leaf_edge = float(self.tv_tree.leaf_edge) if self.tv_tree is not None else 1.0
            ps_lev = np.float32(TV_SAFETY * self.tv_prob / (1 + len(levels)))   # the step shared among the levels
            tv_args = (np.float32(self.tv * leaf_edge), ps_lev)
            if levels:
                nmax = max(lev["n"] for lev in levels)
                scr = {name: clarray.empty(q, (nmax,), np.float32) for name in ("s", "w", "dqx", "dqy")}
        if state is not None:
            if self.tv > 0 and state.get("z") is None:
                raise ValueError("continuing a TV run needs the state's z")
            set_device(self.y, as_host(state["y"], dshape, "state['y']"))
            if state.get("z") is not None:
                set_device(z, as_host(state["z"], cshape, "state['z']"))
            else:                                # z = A^T y of this operator
                op.adjoint_cl(self.y, z)
            if self.tv > 0:
                for a, nm in ((qx, "qx"), (qy, "qy")):
                    if state.get(nm) is not None:
                        set_device(a, as_host(state[nm], cshape, f"state['{nm}']"))
                for lev, (qa, qb) in zip(levels, state.get("tree_q", [])):
                    lev["qx"].set(qa)
                    lev["qy"].set(qb)
        t_setup = time.perf_counter() - t_start

        def tv_value():
            self.k.tv_value_local(q, gc, None, x.data, T.data, dz.data, nbr[0].data, nbr[1].data, ncc)
            v = float(clarray.sum(dz, dtype=np.float64).get()) * leaf_edge
            for lev in levels:
                self.k.tree_sums(q, lev["g"], None, x.data, lev["ptr"].data, lev["idx"].data, scr["s"].data, lev["nn"])
                self.k.tv_value_local(q, lev["g"], None, scr["s"].data, lev["A"].data, scr["w"].data, lev["right"].data,
                                      lev["down"].data, lev["nn"])
                v += float(clarray.sum(scr["w"][:lev["n"]], dtype=np.float64).get()) * lev["edge"]
            return v

        def tree_step():
            """Adds the levels' D^T dq to dz (after the leaf level has written it)."""
            for lev in levels:
                self.k.tree_sums(q, lev["g"], None, x.data, lev["ptr"].data, lev["idx"].data, scr["s"].data, lev["nn"])
                self.k.tv_dual_local(q, lev["g"], None, scr["s"].data, lev["A"].data, lev["qx"].data, lev["qy"].data,
                                     scr["dqx"].data, scr["dqy"].data, lev["right"].data, lev["down"].data,
                                     np.float32(self.tv * lev["edge"]), ps_lev, lev["nn"])
                self.k.tv_adjoint_local(q, lev["g"], None, scr["dqx"].data, scr["dqy"].data, scr["w"].data, lev["left"].data,
                                        lev["up"].data, lev["nn"])
                self.k.tree_scatter(q, gc, None, scr["w"].data, lev["map"].data, dz.data, ncc)

        inv_p, lam = np.float32(self._inv_p_data), np.float32(self.lam)
        ep0 = int(state["epoch"]) if state is not None else 0
        self.iter_stats = []
        f = float("nan")
        every_f = _objective_every(diagnostics_interval, verbose)
        seq = self._epoch_sequence()
        if seq[0] >= 0:
            op.direct_cl(x, self.D, subset=seq[0])
        for e in range(n_epochs):
            ep = ep0 + e + 1
            last = e + 1 == n_epochs
            want_f = last or (every_f > 0 and (e + 1) % every_f == 0)
            nseq = None
            for j, blk in enumerate(seq):
                if blk >= 0:
                    self._dual(blk)
                    op.adjoint_cl(self.D, dz, subset=blk)
                    ip = inv_p
                else:                                # the TV block
                    self.k.tv_dual_local(q, gc, None, x.data, T.data, qx.data, qy.data, dqx.data, dqy.data,
                                         nbr[0].data, nbr[1].data, *tv_args, ncc)
                    self.k.tv_adjoint_local(q, gc, None, dqx.data, dqy.data, dz.data, nbr[2].data, nbr[3].data, ncc)
                    tree_step()
                    ip = np.float32(1.0 / self.tv_prob)
                self.k.spdhg_update(q, gc, None, x.data, np.uint64(0), z.data, np.uint64(0), T.data, np.uint64(0),
                                    dz.data, ip, lam, ncc)
                end_of_epoch = j + 1 == len(seq)
                if not end_of_epoch:
                    nb = seq[j + 1]
                elif not last:
                    nseq = self._epoch_sequence()
                    nb = nseq[0]
                else:
                    nb = None
                m_next = nb if nb is not None and nb >= 0 else None
                if end_of_epoch and want_f:
                    op.direct_cl(x, self.D)          # A x on every row (the next subset's among them)
                    f = self._deviance(self.D)
                    if self.tv > 0:
                        f += self.tv * tv_value()
                elif m_next is not None:
                    op.direct_cl(x, self.D, subset=m_next)
            if nseq is not None:
                seq = nseq
            q.finish()
            stats = {"epoch": ep, "f": f if want_f else None, "rho": self.rho_used,
                     "time": time.perf_counter() - t_start}
            self.iter_stats.append(stats)
            stop = False
            if callback is not None:
                if not x_on_gpu:
                    to_host(x, out=host_x)
                stop = bool(callback(ep, x if x_on_gpu else host_x, stats))
            if verbose and want_f:
                print(f"[spdhg epoch {ep:4d}] f={f:.8e} {time.perf_counter() - t_start:.1f} s", flush=True)
            if stop:
                break
        q.finish()
        self.state = {"epoch": ep0 + len(self.iter_stats), "z": to_host(z), "y": to_host(self.y)}
        if self.tv > 0:
            self.state.update(qx=to_host(qx), qy=to_host(qy))
            for a in [qx, qy, dqx, dqy] + nbr:
                a.base_data.release()
            if levels:
                self.state["tree_q"] = [(lev["qx"].get(), lev["qy"].get()) for lev in levels]
                for lev in levels:
                    for name in ("ptr", "idx", "map", "right", "down", "left", "up", "A", "qx", "qy"):
                        lev[name].base_data.release()
                for a in scr.values():
                    a.base_data.release()
        self.final_stats = {"epochs": len(self.iter_stats), "final_f": f, "setup_s": t_setup, "rho": self.rho_used,
                            "subsets": self.M, "resident": self.resident_used, "time": time.perf_counter() - t_start,
                            "tv": self.tv, "tv_prob": self.tv_prob, **self.scales}
        if not x_on_gpu:
            to_host(x, out=host_x)
            x.base_data.release()
        for a in ((z, T, dz) if workspace is not None else (z, T, dz, self.y, self.sig, self.D)):
            a.base_data.release()
        del uploaded
        self.b = self.w = self.g = self.bg = self._part = self.y = self.sig = self.D = None
        return x if x_on_gpu else host_x


def _tree_levels(q, op, tree, T, elementwise):
    """The device arrays of the hierarchical TV's levels (OrientationTree.levels()) on the local operator's coefficients:
    per level the node-pixels (a node with at least one coefficient in the pixel), CSR ptr / idx from the node-pixels to
    the flat coefficients, map = the node-pixel of a flat coefficient, right / down / left / up neighbours of a
    node-pixel (-1: none), A = the sum of the coefficients' primal steps T over the node-pixel, which takes the place of
    T in the dual step (module docstring), and the duals qx, qy."""
    k, iy, ix, pi = op._pairs()
    k, iy, ix, pi = (np.asarray(a, np.int64) for a in (k, iy, ix, pi))
    Ny, Nx = int(op.Ny), int(op.Nx)
    nc = int(op.n_coef)
    Th = T.get()
    out = []
    for node, edge in tree.levels():
        key = (node[k] * Ny + iy) * Nx + ix
        u, inv = np.unique(key, return_inverse=True)
        n = len(u)
        order = np.argsort(inv, kind="stable")
        ptr = np.r_[0, np.cumsum(np.bincount(inv, minlength=n))]
        map_ = np.full(nc, -1, np.int32)
        map_[pi] = inv
        uix, uiy = u % Nx, (u // Nx) % Ny

        def neighbour(key2, ok):
            j = np.minimum(np.searchsorted(u, key2), n - 1)
            return np.where(ok & (u[j] == key2), j, -1).astype(np.int32)
        arrays = {"ptr": ptr.astype(np.int32), "idx": pi[order].astype(np.int32), "map": map_,
                  "right": neighbour(u + 1, uix < Nx - 1), "down": neighbour(u + Nx, uiy < Ny - 1),
                  "left": neighbour(u - 1, uix > 0), "up": neighbour(u - Nx, uiy > 0),
                  "A": np.bincount(inv, weights=np.asarray(Th[pi], np.float64), minlength=n).astype(np.float32)}
        lev = {name: clarray.to_device(q, a) for name, a in arrays.items()}
        lev.update(n=n, edge=float(edge), qx=clarray.zeros(q, (n,), np.float32), qy=clarray.zeros(q, (n,), np.float32))
        lev["g"], lev["nn"] = elementwise(n)
        out.append(lev)
    return out


def patch_neighbours(op):
    """(right, down, left, up) int32 index arrays of the local operator's flat coefficients: the neighbour within the
    coefficient's patch (row-major h x w box at coff), -1 at the box edges."""
    P = op._patches
    coff = np.asarray(P["coff"], np.int64)
    h, w = np.asarray(P["h"], np.int64), np.asarray(P["w"], np.int64)
    sizes = h * w
    nc = int(op.n_coef)
    if not (np.array_equal(coff, np.r_[0, np.cumsum(sizes)[:-1]]) and int(sizes.sum()) == nc):
        raise RuntimeError("the local operator's patches are not stored contiguously")
    j = np.arange(nc, dtype=np.int64)
    loc = j - np.repeat(coff, sizes)
    ww, hh = np.repeat(w, sizes), np.repeat(h, sizes)
    r, c = loc // ww, loc % ww
    right = np.where(c < ww - 1, j + 1, -1)
    down = np.where(r < hh - 1, j + ww, -1)
    left = np.where(c > 0, j - 1, -1)
    up = np.where(r > 0, j - ww, -1)
    return [a.astype(np.int32) for a in (right, down, left, up)]
