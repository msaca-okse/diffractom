"""Prototype (NumPy) of a PF matrix stored as spot parameters (idea 6, 2026-12-08).

A pole n of ring p (Bragg angle theta) seen at rotation angle omega:
    n.v(omega, eta) = A cos(eta - phi) - B,   A = cos(theta) sqrt(x^2 + y^2),  B = sin(theta) z,
x, y, z = (R(omega) n).(d0, d90, p0), sinusoids of omega (R: as the operator's probed directions). With x^2 + y^2 + z^2 = 1
the best eta gives A - B = cos(psi), psi = theta + asin(z): psi(omega) is the angular distance of the pole from the
diffraction cone. The kernel exp(-(1 - n.v) / sigma^2) factorizes exactly into
    a(omega) = exp(-(1 - cos psi) / sigma^2)        (amplitude along the track)
    exp(-A (1 - cos(eta - phi)) / sigma^2)          (eta profile about phi(omega), width sigma / sqrt(A))
Models of the PF entries (bin means over (omega, eta) bins, as the operator):
  "track": the exact a(omega), phi(omega), A(omega) at omega quadrature nodes; the eta profile as a Gaussian of
           the same width, integrated over the eta bin in closed form (erf). Spot = signed pole + omega interval.
  "local": one spot per crossing of the cone (psi = 0) at (omega0, eta0): a(omega) linearized, psi ~ psi' (omega -
           omega0) -> width sigma_omega = sigma / |psi'|, the eta center linear phi ~ eta0 + s (omega - omega0) (shear
           s = phi'), eta width sigma / cos(theta): 4 numbers per spot (omega0, eta0, sigma_omega, s). Profile "bspline"
           (quadratic B-spline of the same variance in both directions, closed-form bin integrals, support 3 sigma) or
           "gauss".
  "null":  as local, but sigma_omega = sigma / cos(theta) and no shear (no geometry in the shape).
"""
import numpy as np
from scipy.special import ndtr

SQ2PI = np.sqrt(2 * np.pi)


def load(path):
    z = np.load(path, allow_pickle=False)
    g = {k[2:]: z[k] for k in z.files if k.startswith("g_")}
    shape = tuple(int(s) for s in z["shape"])
    return g, shape, z["idx"], z["val"]


def to_dense(shape, idx, val, dtype=np.float32):
    pf = np.zeros(int(np.prod(shape)), dtype)
    pf[idx] = val
    return pf.reshape(shape)


def rodrigues(n, w, k):
    """R(w) n about the unit axis k (scipy's from_rotvec(w k)), n (..., 3), w (...)."""
    c, s = np.cos(w)[..., None], np.sin(w)[..., None]
    kn = np.sum(n * k, -1)[..., None]
    return n * c + np.cross(k, n) * s + k * kn * (1 - c)


def frame(g):
    """d0, d90, p0 and the rotation axis; the operator's probed direction v = R(omega)^T v0 (einsum 'oij,i->j')."""
    return (np.asarray(g["e0"], float), np.asarray(g["e90"], float), np.asarray(g["beam"], float),
            np.asarray(g["rot_axis"], float))


def proj(n, w, g):
    """x, y, z of the poles n at the angles w: (R(w) n).(d0, d90, p0); v = R^T v0 so n.v = (R n).v0."""
    d0, d90, p0, k = frame(g)
    m = rodrigues(n, w, k)
    return m @ d0, m @ d90, m @ p0


def sinusoid(n, g, which):
    """Coefficients (alpha, beta, gamma) of f(w) = alpha cos w + beta sin w + gamma, f = x, y or z of poles n."""
    i = "xyz".index(which)
    f0 = proj(n, np.zeros(n.shape[:-1]), g)[i]
    f1 = proj(n, np.full(n.shape[:-1], np.pi / 2), g)[i]
    f2 = proj(n, np.full(n.shape[:-1], np.pi), g)[i]
    gam = (f0 + f2) / 2
    return (f0 - f2) / 2, f1 - gam, gam


def bins(g):
    """omega bin edges (R, 2) and eta bins (lo, width, C, full)."""
    c, w = np.asarray(g["angles"], float), np.asarray(g["rotation_widths"], float)
    e = np.asarray(g["eta_angle_range"], float)
    C = int(g["N_eta"])
    full = abs(e[1] - e[0] - 2 * np.pi) < 1e-6
    return np.stack([c - w / 2, c + w / 2], 1), (e[0], (e[1] - e[0]) / C, C, full)


def omega_nodes(g, kind="fine", n_fine=16):
    """Nodes (R, n) and weights (n,) of the omega mean of every bin: the operator's ("op") or n_fine Gauss points."""
    ob, _ = bins(g)
    if kind == "op":
        S = int(g["S"])
        nodes = np.asarray(g["angles_sub"], float).reshape(-1, S)
        qw = np.asarray(g["qw"], float)
        w = np.full(S, 1.0 / S) if qw.size == 0 else qw.reshape(S, int(g["S_eta"])).sum(1)
        return nodes, w
    x, w = np.polynomial.legendre.leggauss(n_fine)
    lo, hi = ob[:, :1], ob[:, 1:]
    nodes = lo + (x[None, :] + 1) / 2 * (hi - lo)
    if np.all(hi - lo == 0):
        return lo[:, :1], np.ones(1)
    return nodes, w / 2


def bspline_cdf(t):
    """CDF of the centered quadratic B-spline with unit knot spacing (support [-1.5, 1.5], variance 1/4)."""
    t = np.clip(t, -1.5, 1.5)
    out = np.where(t < -0.5, (t + 1.5) ** 3 / 6,
                   np.where(t < 0.5, 0.5 + 0.75 * t - t ** 3 / 3, 1 - (1.5 - t) ** 3 / 6))
    return out


def bspline_pdf(t):
    a = np.abs(t)
    return np.where(a < 0.5, 0.75 - a * a, np.where(a < 1.5, 0.5 * (1.5 - a) ** 2, 0.0))


def profile_frac(lo, hi, mu, sd, kind):
    """Integral over [lo, hi] of the unit-peak profile of width sd about mu (Gaussian: exp(-u^2 / 2 sd^2);
    bspline: the same integral, sqrt(2 pi) sd, as a quadratic B-spline of variance sd^2)."""
    if kind == "gauss":
        return SQ2PI * sd * (ndtr((hi - mu) / sd) - ndtr((lo - mu) / sd))
    h = 2 * sd
    return SQ2PI * sd * (bspline_cdf((hi - mu) / h) - bspline_cdf((lo - mu) / h))


def profile_val(u, sd, kind):
    """Unit-peak (Gaussian) / same-integral (bspline) profile value at u."""
    if kind == "gauss":
        return np.exp(-0.5 * (u / sd) ** 2)
    h = 2 * sd
    return SQ2PI * sd / h * bspline_pdf(u / h)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Problem:
    def __init__(self, g):
        self.g = g
        self.poles = np.asarray(g["poles"], float)                       # (K, A, 3)
        self.K, self.A = self.poles.shape[:2]
        st = np.asarray(g["axis_start"])
        self.P = len(st) - 1
        self.ring = np.repeat(np.arange(self.P), np.diff(st))             # (A,)
        self.count = np.asarray(g["axis_count"], float)
        self.sigma = np.asarray(g["sigma"], float)                       # (K,)
        self.theta = np.asarray(g["two_theta"], float)[self.ring] / 2   # (A,)
        self.norm = 1.0 / (8 * np.pi * self.sigma ** 2)
        self.cut = float(g["pf_cut"])
        self.ob, (self.e_lo, self.de, self.C, self.full) = bins(g)
        self.R = len(self.ob)
        self.intens = np.ones(self.P) if bool(g["normalized"]) else np.asarray(g["intens"], float)

    # ---- spot lists ----
    def crossings(self, ks):
        """The local spots of orientations ks: arrays over (k, a, sign, root) where the signed pole crosses the cone:
        k, a, omega0, eta0, sigma_omega, shear, plus psi'(omega0) and the tangency measure |c*|."""
        n = self.poles[ks][:, :, None, :] * np.array([1.0, -1.0])[None, None, :, None]   # (Kc, A, 2, 3)
        az, bz, gz = sinusoid(n, self.g, "z")
        ax, bx, gx = sinusoid(n, self.g, "x")
        ay, by, gy = sinusoid(n, self.g, "y")
        th = self.theta[None, :, None]
        Rz = np.hypot(az, bz)
        cstar = (-np.sin(th) - gz) / np.maximum(Rz, 1e-12)
        out = []
        for root in (1.0, -1.0):
            ok = np.abs(cstar) <= 1
            w0 = np.arctan2(bz, az) + root * np.arccos(np.clip(cstar, -1, 1))
            dz = -az * np.sin(w0) + bz * np.cos(w0)
            x = ax * np.cos(w0) + bx * np.sin(w0) + gx
            y = ay * np.cos(w0) + by * np.sin(w0) + gy
            dx = -ax * np.sin(w0) + bx * np.cos(w0)
            dy = -ay * np.sin(w0) + by * np.cos(w0)
            dpsi = dz / np.cos(th)
            eta0 = np.arctan2(y, x)
            shear = (x * dy - y * dx) / (x * x + y * y)
            kk, aa, ss = np.nonzero(ok)
            out.append(dict(k=np.asarray(ks)[kk], a=aa, sign=ss, w0=w0[ok] % (2 * np.pi), eta0=eta0[ok],
                            dpsi=dpsi[ok], shear=shear[ok], cstar=np.abs(cstar[ok])))
        return {key: np.concatenate([o[key] for o in out]) for key in out[0]}

    # ---- PF evaluation ----
    def _accumulate(self, pf, k, a, r, wgt, mu, sd, kind):
        """pf[r, k, c, ring(a)] += wgt * (1/de) int_bin(c) profile(eta; mu, sd)."""
        if len(k) == 0:
            return
        mu = self.e_lo + np.mod(mu - self.e_lo, 2 * np.pi)
        c0 = np.floor((mu - self.e_lo) / self.de).astype(np.int64)
        J = int(np.ceil(4.0 * sd.max() / self.de)) + 1
        p = self.ring[a]
        for j in range(-J, J + 1):
            c = c0 + j
            lo = self.e_lo + c * self.de
            f = profile_frac(lo, lo + self.de, mu, sd, kind) / self.de
            if self.full:
                cc = np.mod(c, self.C)
            else:
                cc = c
            m = (f > 0) & (cc >= 0) & (cc < self.C)
            np.add.at(pf, (r[m], k[m], cc[m], p[m]), (wgt * f)[m])

    def pf_track(self, ks, nodes, wts, eta_kind="gauss"):
        """Exact track amplitude at the omega nodes, closed-form eta bin integral. Returns pf (R, len(ks), C, P), and
        the number of signed-pole omega intervals (spots) per orientation."""
        Kc = len(ks)
        pf = np.zeros((self.R, Kc, self.C, self.P))
        n = self.poles[ks][:, :, None, :] * np.array([1.0, -1.0])[None, None, :, None]   # (Kc, A, 2, 3)
        sig = self.sigma[ks][:, None, None]
        th = self.theta[None, :, None]
        active_any = np.zeros((self.R, Kc, self.A, 2), bool)
        for i in range(nodes.shape[1]):
            for r in range(self.R):
                w = nodes[r, i]
                x, y, z = proj(n, np.full(n.shape[:-1], w), self.g)
                psi = th + np.arcsin(np.clip(z, -1, 1))
                e = (1 - np.cos(psi)) / sig ** 2
                act = e < self.cut
                if not act.any():
                    continue
                active_any[r] |= act
                kk, aa, ss = np.nonzero(act)
                Aa = np.cos(th[0, aa, 0]) * np.sqrt(np.maximum(1 - z[act] ** 2, 0))
                sd = self.sigma[ks][kk] / np.sqrt(Aa)
                amp = np.exp(-e[act]) * self.count[aa] * self.norm[ks][kk] * self.intens[self.ring[aa]] * wts[i]
                self._accumulate(pf, kk, aa, np.full(len(kk), r), amp, np.arctan2(y[act], x[act]), sd, eta_kind)
        # spots = contiguous runs of active omega bins per signed pole
        runs = (active_any[0] & True).astype(int) + np.sum(active_any[1:] & ~active_any[:-1], axis=0)
        return pf, runs.sum(axis=(1, 2))

    def pf_local(self, ks, nodes, wts, kind="bspline", null=False, sigma_omega_max=np.deg2rad(60)):
        """Local spot model; returns pf (R, len(ks), C, P), the spot list, and the number of spots per orientation."""
        Kc = len(ks)
        pf = np.zeros((self.R, Kc, self.C, self.P))
        sp = self.crossings(ks)
        kl = np.searchsorted(ks, sp["k"])
        sig = self.sigma[sp["k"]]
        th = self.theta[sp["a"]]
        sdw = np.minimum(sig / np.maximum(np.abs(sp["dpsi"]), 1e-9), sigma_omega_max)
        shear = sp["shear"]
        if null:
            sdw = sig / np.cos(th)
            shear = np.zeros_like(shear)
        sde = sig / np.cos(th)
        amp0 = self.count[sp["a"]] * self.norm[sp["k"]] * self.intens[self.ring[sp["a"]]]
        reach = (4.0 if kind == "gauss" else 3.0) * sdw
        for i in range(nodes.shape[1]):
            for r in range(self.R):
                u = wrap(nodes[r, i] - sp["w0"])
                m = np.abs(u) < reach
                if not m.any():
                    continue
                val = profile_val(u[m], sdw[m], kind)
                if kind == "gauss":
                    val = np.where(0.5 * (u[m] / sdw[m]) ** 2 < self.cut, val, 0.0)
                self._accumulate(pf, kl[m], sp["a"][m], np.full(m.sum(), r), amp0[m] * val * wts[i],
                                 sp["eta0"][m] + shear[m] * u[m], sde[m], kind)
        nsp = np.bincount(kl, minlength=Kc)
        return pf, sp, nsp


# ---------------------------------------------------------------------------------------------------------------------
# Spot lists and their evaluation per spot (the layout a GPU implementation would use; also fast enough in NumPy for
# large operators). A spot of the track model = (k, axis a, sign, omega interval); entries are computed only in the
# omega bins the interval meets.
# ---------------------------------------------------------------------------------------------------------------------

def track_intervals(pr, ks):
    """Omega intervals where the signed poles of orientations ks are within the cut of the cone, |psi| < psi_c:
    dict of arrays k, a, sign, lo, hi (radians, lo < hi, unwrapped about the sinusoid's phase; hi - lo <= 2 pi)."""
    ks = np.asarray(ks)
    n = pr.poles[ks][:, :, None, :] * np.array([1.0, -1.0])[None, None, :, None]   # (Kc, A, 2, 3)
    az, bz, gz = sinusoid(n, pr.g, "z")
    th = pr.theta[None, :, None]
    sig = pr.sigma[ks][:, None, None]
    psic = np.arccos(np.clip(1 - pr.cut * sig ** 2, -1, 1))
    zl = np.sin(np.clip(-th - psic, -np.pi / 2, np.pi / 2))
    zh = np.sin(np.clip(-th + psic, -np.pi / 2, np.pi / 2))
    Rz = np.maximum(np.hypot(az, bz), 1e-12)
    phz = np.arctan2(bz, az)
    cl, ch = (zl - gz) / Rz, (zh - gz) / Rz
    ok = (cl <= 1) & (ch >= -1)
    t1 = np.arccos(np.clip(ch, -1, 1))          # |t| >= t1 (cos t <= ch)
    t2 = np.arccos(np.clip(cl, -1, 1))          # |t| <= t2 (cos t >= cl)
    out = []
    # t in [t1, t2] and [-t2, -t1]; one interval [-t2, t2] when t1 = 0, [t1, 2 pi - t1] when t2 = pi
    merged0 = ok & (t1 <= 0)
    mergedpi = ok & ~merged0 & (t2 >= np.pi)
    two = ok & ~merged0 & ~mergedpi
    for m, lo, hi in ((merged0, phz - t2, phz + t2), (mergedpi, phz + t1, phz + 2 * np.pi - t1),
                      (two, phz + t1, phz + t2), (two, phz - t2, phz - t1)):
        kk, aa, ss = np.nonzero(m)
        out.append(dict(k=ks[kk], a=aa, sign=ss, lo=lo[m], hi=hi[m]))
    return {key: np.concatenate([o[key] for o in out]) for key in out[0]}


def spot_bins(pr, lo, hi):
    """(spot index, omega bin) pairs of the bins whose [lo_r, hi_r] meets [lo, hi] (mod 2 pi)."""
    ob = pr.ob
    sp, rr = [], []
    for shift in (-4 * np.pi, -2 * np.pi, 0.0, 2 * np.pi, 4 * np.pi):
        a, b = lo + shift, hi + shift
        # bins r with ob[r, 1] > a and ob[r, 0] < b (bins sorted by angle)
        order = np.argsort(ob[:, 0])
        o0, o1 = ob[order, 0], np.maximum.accumulate(ob[order, 1])
        first = np.searchsorted(o1, a, side="right")
        last = np.searchsorted(o0, b, side="left")
        cnt = np.maximum(last - first, 0)
        if cnt.sum() == 0:
            continue
        s = np.repeat(np.arange(len(lo)), cnt)
        off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        r = order[np.repeat(first, cnt) + off]
        keep = (ob[r, 1] > a[s]) & (ob[r, 0] < b[s])
        sp.append(s[keep])
        rr.append(r[keep])
    sp, rr = np.concatenate(sp), np.concatenate(rr)
    u = np.unique(sp * len(ob) + rr)
    return u // len(ob), u % len(ob)


def _coo(pr, ks, r, k, a, wgt, mu, sd, kind):
    """COO (r, k, j, val) of sum over entries of wgt * (1/de) int_bin(c) profile(eta; mu, sd), j = c P + ring(a)."""
    mu = pr.e_lo + np.mod(mu - pr.e_lo, 2 * np.pi)
    c0 = np.floor((mu - pr.e_lo) / pr.de).astype(np.int64)
    J = int(np.ceil(4.0 * sd.max() / pr.de)) + 1 if len(sd) else 0
    p = pr.ring[a]
    keys, vals = [], []
    for j in range(-J, J + 1):
        c = c0 + j
        lo = pr.e_lo + c * pr.de
        f = profile_frac(lo, lo + pr.de, mu, sd, kind) / pr.de
        cc = np.mod(c, pr.C) if pr.full else c
        m = (f > 0) & (cc >= 0) & (cc < pr.C)
        keys.append(((r[m] * pr.K + k[m]) * pr.C + cc[m]) * pr.P + p[m])
        vals.append((wgt * f)[m])
    keys, vals = np.concatenate(keys), np.concatenate(vals)
    u, inv = np.unique(keys, return_inverse=True)
    v = np.bincount(inv.ravel(), weights=vals)
    rr = u // (pr.K * pr.C * pr.P)
    rest = u % (pr.K * pr.C * pr.P)
    return rr, rest // (pr.C * pr.P), rest % (pr.C * pr.P), v


def coo_track(pr, ks, nodes, wts, eta_kind="gauss"):
    """Track model as COO (r, k, j, val) for orientations ks, evaluated per spot; also the spot list."""
    sp = track_intervals(pr, ks)
    s, r = spot_bins(pr, sp["lo"], sp["hi"])
    k, a = sp["k"][s], sp["a"][s]
    sgn = 1.0 - 2.0 * sp["sign"][s]
    n = pr.poles[k, a] * sgn[:, None]
    th = pr.theta[a]
    sig = pr.sigma[k]
    R_, K_, A_ = [], [], []
    W_, MU_, SD_ = [], [], []
    for i in range(nodes.shape[1]):
        x, y, z = proj(n, nodes[r, i], pr.g)
        psi = th + np.arcsin(np.clip(z, -1, 1))
        e = (1 - np.cos(psi)) / sig ** 2
        m = e < pr.cut
        Aa = np.cos(th[m]) * np.sqrt(np.maximum(1 - z[m] ** 2, 0))
        R_.append(r[m]); K_.append(k[m]); A_.append(a[m])
        W_.append(np.exp(-e[m]) * pr.count[a[m]] * pr.norm[k[m]] * pr.intens[pr.ring[a[m]]] * wts[i])
        MU_.append(np.arctan2(y[m], x[m])); SD_.append(sig[m] / np.sqrt(Aa))
    cat = np.concatenate
    return _coo(pr, ks, cat(R_), cat(K_), cat(A_), cat(W_), cat(MU_), cat(SD_), eta_kind), sp, len(s)


def coo_local(pr, ks, nodes, wts, kind="bspline", sigma_omega_max=np.deg2rad(60)):
    """Local spot model as COO for orientations ks, evaluated per spot; also the spot list."""
    sp = pr.crossings(np.asarray(ks))
    sig = pr.sigma[sp["k"]]
    sdw = np.minimum(sig / np.maximum(np.abs(sp["dpsi"]), 1e-9), sigma_omega_max)
    reach = (4.0 if kind == "gauss" else 3.0) * sdw
    s, r = spot_bins(pr, sp["w0"] - reach, sp["w0"] + reach)
    k, a = sp["k"][s], sp["a"][s]
    sde = pr.sigma[k] / np.cos(pr.theta[a])
    amp0 = pr.count[a] * pr.norm[k] * pr.intens[pr.ring[a]]
    R_, K_, A_, W_, MU_, SD_ = [], [], [], [], [], []
    for i in range(nodes.shape[1]):
        u = wrap(nodes[r, i] - sp["w0"][s])
        m = np.abs(u) < reach[s]
        val = profile_val(u[m], sdw[s][m], kind)
        if kind == "gauss":
            val = np.where(0.5 * (u[m] / sdw[s][m]) ** 2 < pr.cut, val, 0.0)
        R_.append(r[m]); K_.append(k[m]); A_.append(a[m]); W_.append(amp0[m] * val * wts[i])
        MU_.append(sp["eta0"][s][m] + sp["shear"][s][m] * u[m]); SD_.append(sde[m])
    cat = np.concatenate
    return _coo(pr, ks, cat(R_), cat(K_), cat(A_), cat(W_), cat(MU_), cat(SD_), kind), sp, len(s)
