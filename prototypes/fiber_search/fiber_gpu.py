"""Fiber search on the GPU (version 2).

A residual peak at rotation bin o, azimuth bin c in data channel p is the scattering vector g of some plane normal a of
that channel; every crystal orientation with U a = g (a fiber: the rotations about g of one such U) puts a spot there.
For every tile, the strongest peaks on the rays through it are the seeds; every symmetry class of the channel's plane
normals gives one fiber per seed. Pass 1 scores every point of every fiber (step dphi) on the strongest axes and keeps the
two best points per fiber; pass 2 scores the best fibers of each tile on all axes around those points (fitted and
held-out rotation angles). The score is the Poisson score test of the residual, summed over the predicted spots on the
tile's rays: z = sum w e / sqrt(sum w d) (as the grid search; e, d already carry attenuation, blur and scales).

Axes, their Bragg angles and weights come from a SinglePhaseForwardOperator (pole_axes_cpu, axis_two_theta_built,
axis_count_cpu x intens_cpu per channel): the same model as the fit, any crystal system.
"""
import numpy as np
import pyopencl as cl
import pyopencl.array as clarray
from scipy.spatial.transform import Rotation

SRC = r"""
#define TWO_PI 6.283185307179586f
#define PI_F 3.14159265358979f

__kernel void tile_rays(__global const float *e, __global const float *d, __global const int *y0, const int No, const int My,
                        const int Ns, const int width, __global float2 *ED)
{
    const int s = get_global_id(0), o = get_global_id(1), t = get_global_id(2);
    if (s >= Ns) return;
    const int yb = y0[t * No + o];
    float E = 0.f, D = 0.f;
    for (int j = 0; j < width; j++) {
        const int y = yb + j;
        if (y >= 0 && y < My) { const long k = ((long)o * My + y) * Ns + s; E += e[k]; D += d[k]; }
    }
    ED[((long)t * No + o) * Ns + s] = (float2)(E, D);
}

typedef struct { float4 p0, e2, k0, d0, d90; float om0, dom, eta0, deta; int No, Ne, P, pad; } Geo;

// scattering vector of a seed: rotation bin o, azimuth bin c, Bragg angle th: g = R(omega)^T u(eta, th)
inline float3 seed_g(const Geo *G, const int o, const int c, const float th)
{
    const float eta = G->eta0 + G->deta * (c + 0.5f), om = G->om0 + G->dom * (o + 0.5f);
    float se, ce, st, ct, so, co;
    se = sincos(eta, &ce); st = sincos(th, &ct); so = sincos(om, &co);
    const float3 d0 = G->d0.xyz, d90 = G->d90.xyz, p0 = G->p0.xyz, k = G->k0.xyz;
    const float3 u = ct * (ce * d0 + se * d90) - st * p0;
    const float3 g = u * co - cross(k, u) * so + k * dot(k, u) * (1.f - co);
    return normalize(g);
}

// U = Rot(g, phi) U0, U0 the smallest rotation taking a to g
inline void start_U(const float3 a, const float3 g, float *U0);
inline void rot_U(const float3 g, const float phi, const float *U0, float *U);
inline void fiber_U(const float3 a, const float3 g, const float phi, float *U)
{
    float U0[9];
    start_U(a, g, U0);
    rot_U(g, phi, U0, U);
}

inline void start_U(const float3 a, const float3 g, float *U0)
{
    const float3 v = cross(a, g);
    const float c = dot(a, g);
    if (c > -1.f + 1e-6f) {
        const float f = 1.f / (1.f + c);
        const float K[9] = {0.f, -v.z, v.y, v.z, 0.f, -v.x, -v.y, v.x, 0.f};
        for (int r = 0; r < 3; r++)
            for (int q = 0; q < 3; q++) {
                float kk = 0.f;
                for (int m = 0; m < 3; m++) kk += K[3 * r + m] * K[3 * m + q];
                U0[3 * r + q] = (r == q ? 1.f : 0.f) + K[3 * r + q] + f * kk;
            }
    } else {                                  // antiparallel: half turn about an axis perpendicular to a
        float3 p = (fabs(a.x) < 0.9f) ? cross(a, (float3)(1.f, 0.f, 0.f)) : cross(a, (float3)(0.f, 1.f, 0.f));
        p = normalize(p);
        const float pp[3] = {p.x, p.y, p.z};
        for (int r = 0; r < 3; r++)
            for (int q = 0; q < 3; q++) U0[3 * r + q] = 2.f * pp[r] * pp[q] - (r == q ? 1.f : 0.f);
    }
}

inline void rot_U(const float3 g, const float phi, const float *U0, float *U)
{
    float s, cc;
    s = sincos(phi, &cc);
    const float oc = 1.f - cc, gx = g.x, gy = g.y, gz = g.z;
    const float R[9] = {cc + oc * gx * gx, oc * gx * gy - s * gz, oc * gx * gz + s * gy,
                        oc * gy * gx + s * gz, cc + oc * gy * gy, oc * gy * gz - s * gx,
                        oc * gz * gx - s * gy, oc * gz * gy + s * gx, cc + oc * gz * gz};
    for (int r = 0; r < 3; r++)
        for (int q = 0; q < 3; q++)
            U[3 * r + q] = R[3 * r] * U0[q] + R[3 * r + 1] * U0[3 + q] + R[3 * r + 2] * U0[6 + q];
}

// sums of w e, w d over the predicted spots of U on axes [0, A): fitted (tr) and held-out (te) rotation bins
inline void spot_sums(const float *U, __global const float4 *ax, __global const int *ax_ch, __global const float2 *ax_tw,
                      __global const uchar *is_test, __global const float2 *EDt, const int A, const Geo *G,
                      float *Etr, float *Dtr, float *Ete, float *Dte)
{
    // Bragg condition rho cos(omega + alpha) = -sg sin(theta): omega = -alpha + s b, b = pi - b0 (sg = +1) or b0 (sg = -1),
    // b0 = acos(sin(theta) / rho); the rotated normal then has the e2 component s m, m = sqrt(rho^2 - sin^2 theta), so
    // the scattering direction is sg (s m e2 + n3 k0): two azimuths per axis, the other two are opposite (+pi)
    const float3 p0 = G->p0.xyz, e2 = G->e2.xyz, k0 = G->k0.xyz, d0 = G->d0.xyz, d90 = G->d90.xyz;
    const float sdom = (G->dom < 0.f) ? -1.f : 1.f, adom = fabs(G->dom);
    const int NeP = G->Ne * G->P;
    for (int k = 0; k < A; k++) {
        const float4 a = ax[k];
        const float3 n = (float3)(U[0] * a.x + U[1] * a.y + U[2] * a.z, U[3] * a.x + U[4] * a.y + U[5] * a.z,
                                  U[6] * a.x + U[7] * a.y + U[8] * a.z);
        const float n1 = dot(n, p0), n2 = dot(n, e2), n3 = dot(n, k0);
        const float rho2 = n1 * n1 + n2 * n2;
        const float2 tw = ax_tw[k];                 // (sin theta, weight)
        const float sth2 = tw.x * tw.x;
        if (sth2 > rho2) continue;
        const float rho = fmax(sqrt(rho2), 1e-12f);
        const float alpha = atan2(n2, n1), b0 = acos(tw.x / rho), m = sqrt(rho2 - sth2);
        const int ch = ax_ch[k];
        const float3 vA = m * e2 + n3 * k0, vB = -m * e2 + n3 * k0;
        const float etaA = atan2(dot(vA, d90), dot(vA, d0)), etaB = atan2(dot(vB, d90), dot(vB, d0));
        for (int h = 0; h < 4; h++) {
            const float b = (h < 2) ? (PI_F - b0) : b0;
            const float om = -alpha + ((h & 1) ? -b : b);
            float x = (om - G->om0) * sdom;
            x -= TWO_PI * floor(x / TWO_PI);
            const int ib = (int)floor(x / adom);
            if (ib < 0 || ib >= G->No) continue;
            const float eta = ((h & 1) ? etaB : etaA) + ((h < 2) ? 0.f : PI_F);
            float y = eta - G->eta0;
            y -= TWO_PI * floor(y / TWO_PI);
            int ic = (int)floor(y / G->deta);
            if (ic >= G->Ne) ic -= G->Ne;
            if (ic < 0) ic += G->Ne;
            const float2 val = EDt[(long)ib * NeP + ic * G->P + ch];
            if (is_test[ib]) { *Ete += tw.y * val.x; *Dte += tw.y * val.y; } else { *Etr += tw.y * val.x; *Dtr += tw.y * val.y; }
        }
    }
}

// pass 1: one work-group per fiber; per fiber the best point and the best point >= seps steps (cyclic) from it, scored on
// the A1 strongest axes and the fitted rotation angles
__kernel void pass1(__global const float2 *ED, __global const int2 *seeds, __global const int2 *items, __global const int *item_tile,
                    __global const float4 *cls, __global const int *cls_n, __global const float4 *ax, __global const int *ax_ch,
                    __global const float2 *ax_tw, __global const uchar *is_test, const int A1, const float dphi, const int seps,
                    const Geo G, __global float4 *best, __local float *zl, __local int *jl)
{
    const int j = get_local_id(0), i = get_group_id(0), ls = get_local_size(0);
    const int2 it = items[i];
    const int n = cls_n[it.y];
    __local float U0l[12];
    if (j == 0) {
        const float4 cl = cls[it.y];
        const int2 sd = seeds[it.x];
        const float3 g = seed_g(&G, sd.x, sd.y, cl.w);
        float U0[9];
        start_U(cl.xyz, g, U0);
        for (int r = 0; r < 9; r++) U0l[r] = U0[r];
        U0l[9] = g.x; U0l[10] = g.y; U0l[11] = g.z;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float z = -INFINITY;
    if (j < n) {
        float U0[9], U[9];
        for (int r = 0; r < 9; r++) U0[r] = U0l[r];
        rot_U((float3)(U0l[9], U0l[10], U0l[11]), j * dphi, U0, U);
        float Etr = 0.f, Dtr = 0.f, Ete = 0.f, Dte = 0.f;
        spot_sums(U, ax, ax_ch, ax_tw, is_test, ED + (long)item_tile[i] * G.No * G.Ne * G.P, A1, &G, &Etr, &Dtr, &Ete, &Dte);
        z = Etr / sqrt(fmax(Dtr, 1e-30f));
    }
    const float zj = z;
    zl[j] = z; jl[j] = j;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = ls / 2; s > 0; s >>= 1) {
        if (j < s && zl[j + s] > zl[j]) { zl[j] = zl[j + s]; jl[j] = jl[j + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float b1 = zl[0]; const int j1 = jl[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    int dj = abs(j - j1); dj = min(dj, n - dj);
    zl[j] = (j < n && dj >= seps) ? zj : -INFINITY; jl[j] = j;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = ls / 2; s > 0; s >>= 1) {
        if (j < s && zl[j + s] > zl[j]) { zl[j] = zl[j + s]; jl[j] = jl[j + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (j == 0) best[i] = (float4)(b1, (float)j1, zl[0], (float)jl[0]);
}

// pass 2: full score of candidates (item, phi)
__kernel void pass2(__global const float2 *ED, __global const int2 *seeds, __global const int2 *items, __global const int *item_tile,
                    __global const float4 *cls, __global const int *cand_item, __global const float *cand_phi, const int nc,
                    __global const float4 *ax, __global const int *ax_ch, __global const float2 *ax_tw, __global const uchar *is_test,
                    const int A, const Geo G, __global float *ztr, __global float *zte)
{
    const int c = get_global_id(0);
    if (c >= nc) return;
    const int i = cand_item[c];
    const int2 it = items[i];
    const float4 cl = cls[it.y];
    const int2 sd = seeds[it.x];
    const float3 g = seed_g(&G, sd.x, sd.y, cl.w);
    float U[9];
    fiber_U(cl.xyz, g, cand_phi[c], U);
    float Etr = 0.f, Dtr = 0.f, Ete = 0.f, Dte = 0.f;
    spot_sums(U, ax, ax_ch, ax_tw, is_test, ED + (long)item_tile[i] * G.No * G.Ne * G.P, A, &G, &Etr, &Dtr, &Ete, &Dte);
    ztr[c] = Etr / sqrt(fmax(Dtr, 1e-30f));
    zte[c] = Ete / sqrt(fmax(Dte, 1e-30f));
}

// full score of given rotations (n, 9) at given tiles
__kernel void score_U(__global const float2 *ED, __global const float *Us, __global const int *tile, const int nc,
                      __global const float4 *ax, __global const int *ax_ch, __global const float2 *ax_tw, __global const uchar *is_test,
                      const int A, const Geo G, __global float *ztr, __global float *zte)
{
    const int c = get_global_id(0);
    if (c >= nc) return;
    float U[9];
    for (int r = 0; r < 9; r++) U[r] = Us[9 * (long)c + r];
    float Etr = 0.f, Dtr = 0.f, Ete = 0.f, Dte = 0.f;
    spot_sums(U, ax, ax_ch, ax_tw, is_test, ED + (long)tile[c] * G.No * G.Ne * G.P, A, &G, &Etr, &Dtr, &Ete, &Dte);
    ztr[c] = Etr / sqrt(fmax(Dtr, 1e-30f));
    zte[c] = Ete / sqrt(fmax(Dte, 1e-30f));
}
"""

GEO_DTYPE = None


def _geo_dtype(device):
    global GEO_DTYPE
    if GEO_DTYPE is None:
        f4 = cl.cltypes.float4
        dt = np.dtype([("p0", f4), ("e2", f4), ("k0", f4), ("d0", f4), ("d90", f4), ("om0", np.float32), ("dom", np.float32),
                       ("eta0", np.float32), ("deta", np.float32), ("No", np.int32), ("Ne", np.int32), ("P", np.int32), ("pad", np.int32)])
        GEO_DTYPE, _ = cl.tools.match_dtype_to_c_struct(device, "Geo", dt)
    return GEO_DTYPE


def fiber_classes(ax, theta, G, tol=1e-4):
    """One representative plane normal per symmetry class of +-ax (proper rotations G): (normal, theta, fiber length deg)."""
    n = np.concatenate([ax, -ax]); th = np.concatenate([theta, theta]); seen = np.zeros(len(n), bool); out = []
    for i in range(len(n)):
        if seen[i]:
            continue
        im = G @ n[i]
        seen |= (np.abs(n[:, None] - im[None]).max(-1) < tol).any(1)
        out.append((n[i], th[i], 360.0 / int((np.abs(im - n[i]).max(-1) < tol).sum())))
    return out


def operator_axes(op):
    """(axes (A, 3), channel (A,), theta (A,), weight (A,)) of a SinglePhaseForwardOperator: plane normals (sign free) in
    the crystal frame, each axis's Bragg angle and its weight in the PF (images on it x the channel's intensity)."""
    st = np.asarray(op.axis_start_cpu); ch = np.repeat(np.arange(len(st) - 1), np.diff(st))
    w = np.asarray(op.axis_count_cpu, np.float64) * np.asarray(op.intens_cpu, np.float64)[ch]
    th = 0.5 * np.asarray(getattr(op, "axis_two_theta_built"), np.float64)
    if not getattr(op, "reflection_two_theta", False):
        th = 0.5 * np.asarray(op.two_theta_peaks, np.float64)[ch]
    return np.asarray(op.pole_axes_cpu, np.float64), ch, th, w


class Geometry:
    """Scan constants (as index_search.Geometry / the operator): rotation bins, azimuth bins, detector frame."""

    def __init__(self, cfg, Ne, P):
        self.No, self.Ne, self.P = int(cfg["N_Omega"]), int(Ne), int(P)
        ar = np.deg2rad(np.asarray(cfg["angle_range"], np.float64)); er = np.deg2rad(np.asarray(cfg.get("eta_angle_range", [0, 360]), np.float64))
        self.om0, self.dom = float(ar[0]), float((ar[1] - ar[0]) / self.No)
        self.eta0, self.deta = float(er[0]), float((er[1] - er[0]) / self.Ne)
        self.k0, self.p0 = (np.asarray(cfg[k], np.float64) for k in ("k_direction_0", "p_direction_0"))
        self.d0, self.d90 = (np.asarray(cfg[k], np.float64) for k in ("detector_direction_origin", "detector_direction_positive_90"))
        self.e2 = np.cross(self.k0, self.p0)

    def g(self, o, c, th):
        """Scattering vectors (n, 3) of seeds (rotation bin, azimuth bin, Bragg angle), float64."""
        eta = self.eta0 + self.deta * (np.asarray(c) + 0.5); om = self.om0 + self.dom * (np.asarray(o) + 0.5)
        u = np.cos(th)[:, None] * (np.cos(eta)[:, None] * self.d0 + np.sin(eta)[:, None] * self.d90) - np.sin(th)[:, None] * self.p0
        R = Rotation.from_rotvec(om[:, None] * self.k0)
        g = R.inv().apply(u)
        return g / np.linalg.norm(g, axis=1, keepdims=True)


def align(a, g):
    """Rotation matrices (n, 3, 3) taking unit vectors a to g (as the kernel)."""
    v = np.cross(a, g); c = np.einsum("ij,ij->i", a, g)
    K = np.zeros((len(a), 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = v[:, 2], -v[:, 1], v[:, 0]
    R = np.eye(3)[None] + K + K @ K / np.maximum(1 + c, 1e-12)[:, None, None]
    bad = c < -1 + 1e-6
    if bad.any():
        ab = a[bad]; p = np.where(np.abs(ab[:, :1]) < 0.9, np.cross(ab, [1.0, 0, 0]), np.cross(ab, [0, 1.0, 0])); p /= np.linalg.norm(p, axis=1, keepdims=True)
        R[bad] = 2 * p[:, :, None] * p[:, None, :] - np.eye(3)[None]
    return R


class FiberSearch:
    """GPU fiber search for one phase. axes (A, 3), channel (A,), theta (A,), weight (A,): see operator_axes; G proper
    rotations of the crystal; is_test (No,) held-out rotation bins; width: translation bins per tile."""

    def __init__(self, ctx, queue, geo, axes, channel, theta, weight, G, is_test, dphi=1.0, width=2, fast_math=False):
        self.ctx, self.q, self.geo, self.width, self.dphi = ctx, queue, geo, int(width), float(dphi)
        G = np.asarray(G, np.float64)
        prg = cl.Program(ctx, SRC).build(options=["-cl-fast-relaxed-math"] if fast_math else [])
        self.k_tile, self.k_p1, self.k_p2 = cl.Kernel(prg, "tile_rays"), cl.Kernel(prg, "pass1"), cl.Kernel(prg, "pass2")
        self.k_U = cl.Kernel(prg, "score_U")
        o = np.lexsort((channel, -weight))                  # strongest axes first: pass 1 uses a prefix
        self.ax_cpu, self.ch_cpu, self.th_cpu, self.w_cpu = axes[o], channel[o], theta[o], weight[o]
        self.A = len(o)
        self.ax = clarray.to_device(queue, np.concatenate([axes[o], np.zeros((len(o), 1))], 1).astype(np.float32))
        self.ax_ch = clarray.to_device(queue, channel[o].astype(np.int32))
        self.ax_tw = clarray.to_device(queue, np.stack([np.sin(theta[o]), weight[o]], 1).astype(np.float32))
        self.is_test = clarray.to_device(queue, np.asarray(is_test, np.uint8))
        # fiber classes per channel: rows (a, theta), steps
        cls, n, start = [], [], [0]
        for p in range(geo.P):
            m = channel == p
            cc = fiber_classes(axes[m], theta[m], G) if m.any() and weight[m].sum() > 0 else []
            for a, th, L in cc:
                cls.append(np.r_[a, th]); n.append(int(round(L / self.dphi)))
            start.append(len(cls))
        self.cls_cpu = np.array(cls, np.float64).reshape(-1, 4); self.cls_n_cpu = np.array(n, np.int32); self.cls_start = np.array(start)
        self.cls = clarray.to_device(queue, self.cls_cpu.astype(np.float32)); self.cls_n = clarray.to_device(queue, self.cls_n_cpu)
        self.maxsteps = int(self.cls_n_cpu.max()) if len(n) else 1
        self.ls1 = 1 << int(np.ceil(np.log2(max(self.maxsteps, 32))))
        dt = _geo_dtype(ctx.devices[0]); gg = np.zeros((), dt)
        f4 = lambda v: np.array([v[0], v[1], v[2], 0], np.float32)
        for k in ("p0", "e2", "k0", "d0", "d90"):
            gg[k] = tuple(float(x) for x in f4(getattr(geo, k)))
        for k in ("om0", "dom", "eta0", "deta"):
            gg[k] = getattr(geo, k)
        gg["No"], gg["Ne"], gg["P"] = geo.No, geo.Ne, geo.P
        self.G = gg

    def classes_per_seed(self, p):
        """Number of fibers of seeds in channels p."""
        return self.cls_start[np.asarray(p) + 1] - self.cls_start[np.asarray(p)]

    def n_axes(self, frac):
        """Number of strongest axes holding the share frac of the total axis weight."""
        c = np.cumsum(self.w_cpu) / self.w_cpu.sum()
        return int(min(len(c), np.searchsorted(c, frac - 1e-12) + 1))

    def ray_sums(self, e_dev, d_dev, y0):
        """(nt, No, Ns) float2 (E, D) of the tiles; y0 (nt, No) first translation bin of each tile's band."""
        g = self.geo; nt = len(y0); Ns = g.Ne * g.P
        y0d = clarray.to_device(self.q, np.ascontiguousarray(y0, np.int32))
        ED = clarray.empty(self.q, (nt, g.No, Ns, 2), np.float32)
        ls = 128
        self.k_tile(self.q, (-(-Ns // ls) * ls, g.No, nt), (ls, 1, 1), e_dev.data, d_dev.data, y0d.data, np.int32(g.No),
                    np.int32(e_dev.shape[1]), np.int32(Ns), np.int32(self.width), ED.data)
        return ED

    def items(self, seed_p):
        """(seed index, class index) of every fiber of seeds in channels seed_p."""
        s0, s1 = self.cls_start[seed_p], self.cls_start[np.asarray(seed_p) + 1]
        cnt = s1 - s0
        si = np.repeat(np.arange(len(seed_p)), cnt)
        ci = np.repeat(s0, cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        return np.stack([si, ci], 1).astype(np.int32)

    def upload(self, seeds, items, item_tile):
        return (clarray.to_device(self.q, np.ascontiguousarray(seeds, np.int32)), clarray.to_device(self.q, np.ascontiguousarray(items, np.int32)),
                clarray.to_device(self.q, np.ascontiguousarray(item_tile, np.int32)))

    def pass1(self, ED, dev, A1, seps=10):
        """Per fiber (best z, its step, best z >= seps steps away, its step) on the A1 strongest axes, fitted angles."""
        sd, it, tt = dev; n = it.shape[0]
        best = clarray.empty(self.q, (n, 4), np.float32)
        self.k_p1(self.q, (n * self.ls1,), (self.ls1,), ED.data, sd.data, it.data, tt.data, self.cls.data, self.cls_n.data, self.ax.data,
                  self.ax_ch.data, self.ax_tw.data, self.is_test.data, np.int32(A1), np.float32(np.deg2rad(self.dphi)), np.int32(seps), self.G,
                  best.data, cl.LocalMemory(4 * self.ls1), cl.LocalMemory(4 * self.ls1))
        return best

    def pass2(self, ED, dev, cand_item, cand_phi):
        """Full score (all axes; fitted, held-out) of candidates (fiber index, angle along the fiber in rad)."""
        sd, it, tt = dev; nc = len(cand_item)
        ci = clarray.to_device(self.q, np.ascontiguousarray(cand_item, np.int32)); cp = clarray.to_device(self.q, np.ascontiguousarray(cand_phi, np.float32))
        ztr = clarray.empty(self.q, (nc,), np.float32); zte = clarray.empty_like(ztr)
        ls = 64
        self.k_p2(self.q, (max(1, -(-nc // ls)) * ls,), (ls,), ED.data, sd.data, it.data, tt.data, self.cls.data, ci.data, cp.data, np.int32(nc),
                  self.ax.data, self.ax_ch.data, self.ax_tw.data, self.is_test.data, np.int32(self.A), self.G, ztr.data, zte.data)
        return ztr, zte

    def score_rotations(self, ED, U, tile):
        """Full score (fitted, held-out) of rotations U (n, 3, 3) at tiles (n,) of ED."""
        nc = len(U)
        Ud = clarray.to_device(self.q, np.ascontiguousarray(np.asarray(U).reshape(nc, 9), np.float32)); td = clarray.to_device(self.q, np.asarray(tile, np.int32))
        ztr = clarray.empty(self.q, (nc,), np.float32); zte = clarray.empty_like(ztr)
        self.k_U(self.q, (max(1, -(-nc // 64)) * 64,), (64,), ED.data, Ud.data, td.data, np.int32(nc), self.ax.data, self.ax_ch.data, self.ax_tw.data,
                 self.is_test.data, np.int32(self.A), self.G, ztr.data, zte.data)
        return ztr.get(), zte.get()

    def rotations(self, seeds, items, cand_item, cand_phi):
        """Candidate rotations (n, 3, 3), float64, as the kernel builds them."""
        it = items[cand_item]; cl_ = self.cls_cpu[it[:, 1]]; sd = seeds[it[:, 0]]
        g = self.geo.g(sd[:, 0], sd[:, 1], cl_[:, 3])
        U0 = align(cl_[:, :3], g)
        return Rotation.from_rotvec(np.asarray(cand_phi, np.float64)[:, None] * g).as_matrix() @ U0


GQ_CACHE = {}


def _qmul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0); bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def distinct(U, keep, sep, G):
    """Indices of up to keep rotations, in the given order, at least sep deg apart (crystal symmetry G on the right)."""
    key = id(G)
    if key not in GQ_CACHE:
        GQ_CACHE[key] = Rotation.from_matrix(np.asarray(G, np.float64)).as_quat()
    qa = Rotation.from_matrix(U).as_quat()
    Q = _qmul(qa[:, None, :], GQ_CACHE[key][None, :, :])
    c = np.cos(np.deg2rad(sep) / 2); out = [0] if len(U) else []
    for i in range(1, len(U)):
        if len(out) >= keep:
            break
        if np.abs(Q[out] @ qa[i]).max() <= c:
            out.append(i)
    return np.array(out, int)


def search(fs, data, peaks, tiles_t, G, M=1500, A1=None, n1=300, w=2, dphi2=None, seps=10, keep=20, sep=3.0, batch=16,
           seed_rank=None, verbose=True, log=print):
    """Fiber search over tiles for the real and the null residual.

    data: {"real": (e, d), "null": (e0, d0)} host arrays (No, My, Ns); peaks: {kind: (dict from index_search.residual_peaks,
    PeakIndex)}; tiles_t: (nt, No) detector coordinate (translation bins) of every tile's centre at every rotation angle.
    Returns dict: rots (n, 3, 3), idx (nt, keep) into rots, z (2, nt, keep) fitted / held-out, null (2, nt, 1), timing."""
    import time
    q = fs.q; g = fs.geo; nt = len(tiles_t)
    tiles_y0 = np.round(np.asarray(tiles_t) - (fs.width - 1) / 2).astype(np.int32)
    A1 = A1 or fs.n_axes(0.4); dphi2 = fs.dphi if dphi2 is None else dphi2
    k2 = int(round(w * fs.dphi / dphi2))                    # pass-2 points: +-w pass-1 steps at spacing dphi2
    out_idx = np.full((nt, keep), -1, np.int64); out_z = np.full((2, nt, keep), -1e30, np.float32); null = np.zeros((2, nt, 1), np.float32)
    rots = []; TT = {k: 0.0 for k in ("upload", "seeds", "rays", "pass1", "cands", "pass2", "post")}; n_fib = 0; n_pts = 0
    t0 = time.perf_counter()

    def tick(k, t):
        q.finish(); now = time.perf_counter(); TT[k] += now - t; return now

    for kind in ("real", "null"):
        tq = time.perf_counter()
        ed, dd = (clarray.to_device(q, np.ascontiguousarray(a, np.float32)) for a in data[kind])
        pk, idx = peaks[kind]
        tq = tick("upload", tq)
        for b0 in range(0, nt, batch):
            tl = np.arange(b0, min(b0 + batch, nt))
            tq = time.perf_counter()
            seeds, items, til = [], [], []; ns = 0
            for k, t in enumerate(tl):
                sel = idx.on_rays(tiles_t[t], tol=fs.width / 2 + 0.5)
                zz = pk["z"][sel] if seed_rank is None else seed_rank(pk, sel)
                if len(sel) > M:
                    sel = sel[np.argpartition(-zz, M - 1)[:M]]
                it = fs.items(pk["p"][sel]); it[:, 0] += ns; ns += len(sel)
                seeds.append(np.stack([pk["o"][sel], pk["c"][sel]], 1)); items.append(it); til.append(np.full(len(it), k))
            seeds, items, til = np.concatenate(seeds), np.concatenate(items), np.concatenate(til)
            dev = fs.upload(seeds, items, til)
            n_fib += len(items); n_pts += int(fs.cls_n_cpu[items[:, 1]].sum())
            tq = tick("seeds", tq)
            ED = fs.ray_sums(ed, dd, tiles_y0[tl])
            tq = tick("rays", tq)
            best = fs.pass1(ED, dev, A1, seps).get()
            tq = tick("pass1", tq)
            ni = len(items)
            tb = np.searchsorted(til, np.arange(len(tl) + 1))     # fibers are grouped by tile
            ci_l, ph_l = [], []
            offs = np.tile(np.arange(-k2, k2 + 1) * dphi2, 1)
            for k in range(len(tl)):
                a_, b_ = tb[k], tb[k + 1]
                if b_ <= a_:
                    continue
                zz = np.concatenate([best[a_:b_, 0], best[a_:b_, 2]]); jj = np.concatenate([best[a_:b_, 1], best[a_:b_, 3]])
                ii = np.concatenate([np.arange(a_, b_), np.arange(a_, b_)])
                if len(zz) > n1:
                    p_ = np.argpartition(-zz, n1 - 1)[:n1]; zz, jj, ii = zz[p_], jj[p_], ii[p_]
                ok = np.isfinite(zz); jj, ii = jj[ok], ii[ok]
                ci_l.append(np.repeat(ii, 2 * k2 + 1)); ph_l.append((np.repeat(jj * fs.dphi, 2 * k2 + 1) + np.tile(offs, len(ii))))
            ci = np.concatenate(ci_l); phi = np.deg2rad(np.concatenate(ph_l))
            o_ = np.argsort(ci, kind="stable"); ci, phi = ci[o_], phi[o_]
            L = np.deg2rad(fs.cls_n_cpu[items[ci, 1]] * fs.dphi); phi = np.mod(phi, L)
            ct = til[ci]
            tq = tick("cands", tq)
            ztr, zte = fs.pass2(ED, dev, ci, phi); ztr, zte = ztr.get(), zte.get()
            tq = tick("pass2", tq)
            bnd = np.searchsorted(ct, np.arange(len(tl) + 1))
            for k, t in enumerate(tl):
                a_, b_ = bnd[k], bnd[k + 1]
                if b_ <= a_:
                    continue
                zt, zh = ztr[a_:b_], zte[a_:b_]
                if kind == "null":
                    o64 = np.argsort(-zt)[:64]; null[0, t, 0], null[1, t, 0] = zt.max(), zh[o64].max()
                    continue
                o = np.argsort(-zt)[:400]
                U = fs.rotations(seeds, items, ci[a_ + o], phi[a_ + o])
                kp = distinct(U, keep, sep, G)
                out_idx[t, :len(kp)] = len(rots) + np.arange(len(kp)); out_z[0, t, :len(kp)], out_z[1, t, :len(kp)] = zt[o[kp]], zh[o[kp]]
                rots.extend(U[kp])
            tq = tick("post", tq)
            if verbose and (b0 // batch) % 50 == 0:
                log(f"  {kind} tiles {tl[-1] + 1}/{nt} ({time.perf_counter() - t0:.0f} s) " + ", ".join(f"{k} {v:.0f}" for k, v in TT.items()))
        del ed, dd
    return {"rots": np.array(rots).reshape(-1, 3, 3), "idx": out_idx, "z": out_z, "null": null, "timing": TT, "fibers": n_fib, "points": n_pts, "A1": A1}
