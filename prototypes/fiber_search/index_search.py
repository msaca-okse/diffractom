"""Candidate orientations from residual peaks, after ImageD11's point-by-point indexing: peaks of the standardised
residual, per tile the peaks on rays through the tile, orientations from pairs of peaks (two scattering vectors and two
plane normals whose angles match), support = peaks of the tile a candidate explains. Plain NumPy, geometry as diffractom's
SinglePhaseForwardOperator (probed direction v = R(omega)^T u(eta, theta), u = cos(theta)(cos(eta) d0 + sin(eta) d90) -
sin(theta) p0; detector coordinate of pixel (x, y) at angle a: t = X_a x + Y_a y + T0_a - cor, as differentiable.reference).
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation


class Geometry:
    def __init__(self, cfg, two_theta, Ne, voxel_size=None):
        No, My, Nx, Ny = int(cfg["N_Omega"]), int(cfg["My"]), int(cfg["Nx"]), int(cfg["Ny"])
        ar = np.deg2rad(np.asarray(cfg["angle_range"], np.float64))
        d = (ar[1] - ar[0]) / No
        self.omega = ar[0] + d * (np.arange(No) + 0.5)
        er = np.deg2rad(np.asarray(cfg.get("eta_angle_range", [0, 360]), np.float64))
        self.eta = er[0] + (er[1] - er[0]) / Ne * (np.arange(Ne) + 0.5)
        k0, p0 = (np.asarray(cfg[k], np.float64) for k in ("k_direction_0", "p_direction_0"))
        d0, d90 = (np.asarray(cfg[k], np.float64) for k in ("detector_direction_origin", "detector_direction_positive_90"))
        self.R = Rotation.from_rotvec(self.omega[:, None] * k0).as_matrix()          # (No, 3, 3)
        th = 0.5 * np.asarray(two_theta, np.float64)                                    # per channel
        e = np.cos(self.eta)[:, None] * d0 + np.sin(self.eta)[:, None] * d90          # (Ne, 3)
        u = np.cos(th)[None, :, None] * e[:, None, :] - np.sin(th)[None, :, None] * p0  # (Ne, P, 3)
        self.u = u
        # projection (native projector, image centred; voxel_size = pixel edge in detector bins)
        vs = 1.0 if voxel_size is None else float(voxel_size)
        rho = 1.0 / vs
        ang = self.omega
        self.X, self.Y = np.cos(ang - 0.5 * np.pi) / rho, np.sin(ang - 0.5 * np.pi) / rho
        self.T0 = (My - 1) / 2.0 - self.X * (Nx - 1) / 2.0 - self.Y * (Ny - 1) / 2.0
        self.cor = float(cfg.get("cor_offset", 0.0))
        self.My, self.Ne, self.P = My, Ne, len(th)
        self.No, self.th = No, th
        self.k0, self.p0, self.d0, self.d90 = k0, p0, d0, d90
        self.e2 = np.cross(k0, p0)
        self.om0, self.dom = float(ar[0]), float(d)
        self.eta0, self.deta = float(er[0]), float((er[1] - er[0]) / Ne)

    def v(self, o, c, p):
        """probed directions (n, 3) for peaks at omega bin o, eta bin c, channel p."""
        return np.einsum("nij,ni->nj", self.R[o], self.u[c, p])

    def t(self, px, py):
        """detector coordinate (bins) of image point (px, py) at every angle."""
        return self.X * px + self.Y * py + self.T0 - self.cor


def pole_axes(material, ring_reflections):
    """Distinct sign-free plane-normal directions (crystal frame) of every channel."""
    h = np.asarray(material.h_vecs_normed, np.float64)
    sym = np.asarray(material.point_group_matrices, np.float64).reshape(-1, 3, 3)
    out = []
    for refl in ring_reflections:
        img = np.concatenate([sym @ h[f] for f in refl])
        first = np.argmax(np.abs(img) > 1e-6, axis=1)
        img = img * np.sign(img[np.arange(len(img)), first])[:, None]
        u = np.unique(np.round(img, 6), axis=0)
        out.append(u / np.linalg.norm(u, axis=1, keepdims=True))
    return out


def residual_peaks(e, d, Ne, P, thr=3.0):
    """Local maxima of the standardised residual z = e / sqrt(d) ((b - mu) / sqrt(g mu), weight-scaled) in (omega, eta)
    per (translation, channel), z > thr. Returns dict of arrays o, y, c (eta bin), p, z."""
    No, My, Ns = e.shape
    z = np.where(d > 0, e / np.sqrt(np.maximum(d, 1e-30)), 0.0).astype(np.float32).reshape(No, My, Ne, P)
    mx = ndi.maximum_filter(z, size=(3, 1, 3, 1), mode=("nearest", "nearest", "wrap", "nearest"))
    o, y, c, p = np.nonzero((z > thr) & (z == mx))
    return {"o": o, "y": y, "c": c, "p": p, "z": z[o, y, c, p]}


class PeakIndex:
    """Peaks bucketed by (omega, translation) for the per-tile ray selection."""
    def __init__(self, pk, No, My):
        key = pk["o"] * My + pk["y"]
        self.order = np.argsort(key, kind="stable")
        self.start = np.searchsorted(key[self.order], np.arange(No * My + 1))
        self.My = My

    def on_rays(self, t, tol):
        """indices of peaks with |y - t[o]| <= tol, t: (No,) detector coordinate of a point."""
        lo = np.maximum(np.ceil(t - tol).astype(int), 0); hi = np.minimum(np.floor(t + tol).astype(int), self.My - 1)
        o = np.arange(len(t)); ok = hi >= lo
        a = self.start[o[ok] * self.My + lo[ok]]; b = self.start[o[ok] * self.My + hi[ok] + 1]
        n = b - a
        if n.sum() == 0:
            return np.zeros(0, int)
        idx = np.repeat(a - np.cumsum(np.r_[0, n[:-1]]), n) + np.arange(n.sum())
        return self.order[idx]


def _triad(a1, a2, b1, b2):
    """rotations U (n,3,3) with U a1 = b1 and U a2 in the plane of b1, b2 (rows of a*, b* are unit vectors)."""
    def frame(v1, v2):
        c2 = np.cross(v1, v2); c2 /= np.maximum(np.linalg.norm(c2, axis=-1, keepdims=True), 1e-12)
        return np.stack([v1, c2, np.cross(v1, c2)], axis=-1)
    return frame(b1, b2) @ np.transpose(frame(a1, a2), (0, 2, 1))


def spread_top(z, o, maxpk, block=10, per_block=2):
    """indices of up to maxpk peaks, strongest first, at most per_block per block of `block` omega bins: peaks of a
    crystal in the tile appear at all angles, those of crystals elsewhere on the rays only where the rays cross them."""
    order = np.argsort(-z); cnt = {}; out = []
    for i in order:
        k = int(o[i]) // block
        if cnt.get(k, 0) < per_block:
            cnt[k] = cnt.get(k, 0) + 1; out.append(i)
            if len(out) >= maxpk:
                break
    return np.array(out, int)


def index_tile(g, p, z, axes, maxpk=24, tol=1.0, min_angle=5.0, support_tol=1.0, o=None, block=10, per_block=2, min_dom=0):
    """Candidate orientations of one tile from pairs of its strongest peaks (scattering vectors g (n,3) in channels p, scores z).
    Returns (U (m,3,3), support (m,)) sorted by support: support = peaks of the tile explained within support_tol deg."""
    if len(g) < 2:
        return np.zeros((0, 3, 3)), np.zeros(0, int)
    top = np.argsort(-z)[:maxpk] if o is None else spread_top(z, o, maxpk, block, per_block)
    ct, cs = np.cos(np.deg2rad(tol)), np.cos(np.deg2rad(support_tol))
    Us = []
    for ii in range(len(top)):
        for jj in range(ii + 1, len(top)):
            i, j = top[ii], top[jj]
            if o is not None and abs(int(o[i]) - int(o[j])) < min_dom:
                continue                                              # pairs from one omega window: often one foreign crystal
            cg = float(abs(g[i] @ g[j]))
            if cg > np.cos(np.deg2rad(min_angle)):
                continue
            A, B = axes[p[i]], axes[p[j]]
            ch = np.abs(A @ B.T)                                      # sign-free angles between plane normals
            ia, ib = np.nonzero(np.abs(np.degrees(np.arccos(np.clip(ch, 0, 1))) - np.degrees(np.arccos(min(cg, 1.0)))) < tol)
            if not len(ia):
                continue
            a1, a2 = A[ia], B[ib]
            s = np.sign(np.einsum("ni,ni->n", a1, a2)) * np.sign(g[i] @ g[j])
            a2 = a2 * np.where(s == 0, 1, s)[:, None]                 # same relative sign as the measured pair
            U = _triad(a1, a2, np.broadcast_to(g[i], a1.shape), np.broadcast_to(g[j], a1.shape))
            Us.append(U)
    if not Us:
        return np.zeros((0, 3, 3)), np.zeros(0, int)
    U = np.concatenate(Us)
    # support: for every candidate the tile peaks whose channel holds a plane normal U a within support_tol of +-g
    sup = np.zeros(len(U), int)
    for pp in np.unique(p):
        m = p == pp
        Ua = np.einsum("uij,aj->uai", U, axes[pp])                     # (m_u, a, 3)
        c = np.abs(np.einsum("uai,ni->uan", Ua, g[m])).max(axis=1)     # (m_u, n)
        sup += (c >= cs).sum(axis=1)
    o = np.argsort(-sup)
    return U[o], sup[o]


def merge(U, w, G, tol=1.5):
    """Greedy merge of orientations within tol deg (symmetry G): keeps the first (largest w) of each group, sums w."""
    q = Rotation.from_matrix(U).as_quat(); S = Rotation.from_matrix(G)
    keep, tot = [], []
    used = np.zeros(len(U), bool)
    for i in range(len(U)):
        if used[i]:
            continue
        qi = Rotation.from_quat(q[i])
        best = np.zeros(len(U))
        for s in S:
            best = np.maximum(best, np.abs(q @ (qi * s).as_quat()))
        grp = (~used) & (np.degrees(2 * np.arccos(np.clip(best, 0, 1))) < tol)
        used |= grp; keep.append(i); tot.append(w[grp].sum())
    return np.array(keep, int), np.array(tot)


# ---------------------------------------------------------------------------------------------------------------------
# Fibers: the orientations that can produce one spot
# ---------------------------------------------------------------------------------------------------------------------
def predict_spots(geo, U, axes, ax_channel):
    """Where candidates diffract: U (C, 3, 3), axes (A, 3) crystal plane normals in channels ax_channel (A,). Bragg condition
    R(omega) U a = s u(eta, theta), s = +-1: rho cos(omega + alpha) = -s sin(theta). Returns o, c (C, A, 4) omega and eta bins
    of the up to four solutions (-1 where there is none or omega is outside the scan)."""
    n = np.einsum("cij,aj->cai", U, axes)
    n1, n2, n3 = n @ geo.p0, n @ geo.e2, n @ geo.k0
    rho, alpha = np.hypot(n1, n2), np.arctan2(n2, n1)
    th = geo.th[ax_channel][None, :]
    o = np.full(n.shape[:2] + (4,), -1, np.int32); c = o.copy()
    for i, (sg, pm) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        arg = -sg * np.sin(th) / np.maximum(rho, 1e-12)
        ok = np.abs(arg) <= 1
        om = -alpha + pm * np.arccos(np.clip(arg, -1, 1))
        x = np.mod((om - geo.om0) * np.sign(geo.dom), 2 * np.pi) / abs(geo.dom)
        ib = np.floor(x).astype(np.int32)
        ok &= ib < geo.No
        co, si = np.cos(om), np.sin(om)
        m2 = n1 * si + n2 * co                                       # m = R n along e2; along k0: n3; along p0: fixed by Bragg
        v = sg * (m2[..., None] * geo.e2 + n3[..., None] * geo.k0)
        eta = np.arctan2(v @ geo.d90, v @ geo.d0)
        ic = np.floor(np.mod(eta - geo.eta0, 2 * np.pi) / geo.deta).astype(np.int32) % geo.Ne
        o[..., i] = np.where(ok, ib, -1); c[..., i] = np.where(ok, ic, -1)
    return o, c


def tile_rays(arr, geo, px, py, width):
    """(No, Ns) sum of a data array (No, My, Ns) over the `width` translation bins through the point (px, py) at every angle."""
    y0 = np.round(geo.t(px, py) - (width - 1) / 2).astype(int)
    out = np.zeros((geo.No, arr.shape[2]), np.float32)
    for j in range(width):
        y = y0 + j; ok = (y >= 0) & (y < arr.shape[1])
        out[ok] += arr[np.nonzero(ok)[0], y[ok]]
    return out


def fiber(a, g, dphi_deg):
    """Orientations U with U a = g: the rotations about g of one such orientation; a, g unit vectors."""
    U0, _ = Rotation.align_vectors(g[None], a[None])
    phi = np.deg2rad(np.arange(0, 360, dphi_deg))
    return (Rotation.from_rotvec(phi[:, None] * g) * U0).as_matrix()


def score_fibers(U, Et, Dt, geo, axes_all, ax_channel, ax_weight, chunk=8000):
    """z = sum w Et / sqrt(sum w Dt) of every candidate over its predicted spots; Et, Dt: (No, Ne * P) of the tile's rays."""
    z = np.zeros(len(U), np.float32)
    P = geo.P
    for c0 in range(0, len(U), chunk):
        o, c = predict_spots(geo, U[c0:c0 + chunk], axes_all, ax_channel)
        seg = c * P + ax_channel[None, :, None]
        ok = o >= 0
        idx = np.nonzero(ok)
        w = ax_weight[idx[1]]
        E = np.bincount(idx[0], w * Et[o[ok], seg[ok]], minlength=o.shape[0])
        D = np.bincount(idx[0], w * Dt[o[ok], seg[ok]], minlength=o.shape[0])
        z[c0:c0 + chunk] = E / np.sqrt(np.maximum(D, 1e-30))
    return z
