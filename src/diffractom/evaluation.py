"""Held-out evaluation: which rotation angles to fit, subsets of them for the stochastic solvers, and the Poisson
deviance of a prediction (the metric the model comparisons use: lower is better, comparable within one dataset).

The split the rock and Al1050 fits use holds out every fifth block of 5 consecutive angles (block_split()): the held-out
angles are spread over the whole rotation, and a block is wider than the kernel smearing between neighbouring angles,
so a fit cannot reproduce a held-out angle by interpolating its neighbours.

Noise floor of the deviance per point: for a perfect model with many counts per point, E[deviance] is about 1/2 per
data point (less for points with few counts); values far above it mean model error, not noise.
"""
import numpy as np


def block_split(n_omega, block=5, period=5, held=2):
    """Bool (n_omega,): True for the angles to fit. Blocks of `block` consecutive angles, every `period`-th block
    (block index % period == held) held out: the default holds out 20 % of the angles in blocks of 5."""
    i = np.arange(int(n_omega))
    return (i // int(block)) % int(period) != int(held)


def interleaved_subsets(fitted, n_subsets):
    """n_subsets interleaved subsets of the fitted angles (subset m: every n_subsets-th of them, from the m-th), for
    SPDHG / OSEM (subsets=...). fitted: a bool array of length N_Omega or the indices of the fitted
    angles. The angles in no subset are not fitted."""
    f = np.asarray(fitted)
    idx = np.flatnonzero(f) if f.dtype == bool else np.asarray(f, np.int64)
    return [idx[m::int(n_subsets)] for m in range(int(n_subsets))]



def total_variation(x, support=None):
    """The total variation TV(x) of (K, Ny, Nx) coefficients, as the regularizer TV(weight) uses it: the isotropic
    total variation of every orientation's image (forward differences, none across the image edge), summed over the
    orientations. support: an (Ny, Nx) bool mask; differences then only between two voxels inside it (the solvers'
    definition when they are given a support). NumPy or pyopencl arrays; accumulated in float64.

    The TV weight that makes the term about c of the loss D at a first fit x0 (c ~ 0.01-0.1, chosen on held-out data):
    TV(c * D / total_variation(x0))."""
    x = _host(x)
    if x.ndim != 3:
        raise ValueError(f"total_variation needs (K, Ny, Nx) coefficients, got shape {x.shape}")
    x = x.astype(np.float64)
    gx = np.zeros_like(x)
    gy = np.zeros_like(x)
    gx[:, :, :-1] = np.diff(x, axis=2)
    gy[:, :-1, :] = np.diff(x, axis=1)
    if support is not None:
        m = np.asarray(_host(support), bool)
        if m.shape != x.shape[1:]:
            raise ValueError(f"support must have shape {x.shape[1:]}, got {m.shape}")
        mx = np.zeros_like(m)
        my = np.zeros_like(m)
        mx[:, :-1] = m[:, :-1] & m[:, 1:]
        my[:-1, :] = m[:-1, :] & m[1:, :]
        gx *= mx
        gy *= my
    return float(np.sqrt(gx ** 2 + gy ** 2).sum())

def _host(a):
    if a is None:
        return None
    return a.get() if hasattr(a, "get") and not isinstance(a, np.ndarray) else np.asarray(a)


def _per_row(a, dshape, name):
    """A per-ring, per-segment, per-(translation, segment) or data-shaped array as an array broadcastable to one
    angle's (My, N_seg) or, for the data shape, (N_Omega, My, N_eta, N_rings)."""
    if a is None:
        return None
    from .utils.arrays import flat_data_shape, per_point_host
    h = per_point_host(a, dshape, name).astype(np.float64)
    n_om, my, n_seg = flat_data_shape(dshape)
    if h.size == n_seg:
        return h
    if h.size == my * n_seg:
        return h.reshape(my, n_seg)
    return h.reshape(n_om, my, n_seg)


def poisson_deviance(b, mu, gain=None, weights=None, background=None, rows=None, eps_counts=1e-3,
                     per_point=False):
    """The Poisson deviance of the prediction mu (= A x, data shape (N_Omega, My, N_eta, N_rings)) for the data b, as the
    solvers' objective (optimization.losses.Poisson):

        sum_i w_i / g_i [ mu_i' - b_i + b_i log(b_i / mu_i') ],   mu_i' = max(mu_i, 0) + bg_i + eps_counts g_i,

    over the angles `rows` (a bool mask or indices; None: all), in photons. gain, weights, background: per segment,
    per (translation, segment) or data-shaped (as in the solvers; None: gain 1, weights 1, no background). NumPy or
    pyopencl arrays (copied to the host), summed in float64 one angle at a time. per_point: divided by the number of
    counted points (weight != 0) in those rows (the "held-out deviance per point" of the model comparisons).
    Returns a float."""
    from .utils.arrays import flat_data_shape
    b, mu = _host(b), _host(mu)
    shape = tuple(b.shape) if b.ndim >= 3 else tuple(mu.shape)   # (N_Omega, My, N_eta, N_rings) or the flat form
    dshape = flat_data_shape(shape)
    b = b.reshape(dshape)
    mu = mu.reshape(dshape)
    g = _per_row(_host(gain), shape, "gain")
    w = _per_row(_host(weights), shape, "weights")
    bg = _per_row(_host(background), shape, "background")
    if rows is None:
        idx = np.arange(dshape[0])
    else:
        r = np.asarray(rows)
        idx = np.flatnonzero(r) if r.dtype == bool else r.astype(np.int64)
    total, count = 0.0, 0
    for a in idx:
        ga = 1.0 if g is None else (g[a] if g.ndim == 3 else g)
        wa = 1.0 if w is None else (w[a] if w.ndim == 3 else w)
        ba = 0.0 if bg is None else (bg[a] if bg.ndim == 3 else bg)
        bi = b[a].astype(np.float64)
        m = np.maximum(mu[a].astype(np.float64), 0.0) + ba + eps_counts * np.asarray(ga, np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = m - bi + np.where(bi > 0, bi * np.log(np.where(bi > 0, bi, 1.0) / m), 0.0)
        wg = np.broadcast_to(np.asarray(wa, np.float64) / np.asarray(ga, np.float64), t.shape)
        total += float((wg * t)[wg != 0].sum())
        count += int(np.count_nonzero(wg))
    if per_point:
        return total / max(count, 1)
    return total


def poisson_best_scale(b, mu, gain=None, weights=None, background=None, rows=None, eps_counts=1e-3, tol=1e-10,
                       max_iter=50):
    """The global scale s >= 0 that minimizes the Poisson deviance of s * mu (poisson_deviance, same arguments; mu =
    A x, the background not scaled) over the angles `rows`: Newton's method on the convex function of s.

    Solvers stop with the overall scale of x off its optimum (SPDHG on the ID11 datasets, 2026-12-10: 1.27 on a Ni
    superalloy, held-out deviance -5 %; -18 % on NMC), and this scalar, chosen on the fitted angles, removes that
    without a tunable parameter: ``x *= poisson_best_scale(b, A x, ..., rows=fitted)``. Returns a float (1.0 when mu
    is zero on those angles)."""
    from .utils.arrays import flat_data_shape
    b, mu = _host(b), _host(mu)
    shape = tuple(b.shape) if b.ndim >= 3 else tuple(mu.shape)
    dshape = flat_data_shape(shape)
    b, mu = b.reshape(dshape), mu.reshape(dshape)
    g = _per_row(_host(gain), shape, "gain")
    w = _per_row(_host(weights), shape, "weights")
    bg = _per_row(_host(background), shape, "background")
    if rows is None:
        idx = np.arange(dshape[0])
    else:
        r = np.asarray(rows)
        idx = np.flatnonzero(r) if r.dtype == bool else r.astype(np.int64)
    # f(s) = s sum (w/g) p - sum_{b > 0} (w/g) b log(s p + c) + const: the cells without counts enter through one
    # sum, so only the cells with counts are kept (float32 copies: memory ~ 12 bytes per nonzero cell)
    terms, s1, any_p = [], 0.0, False
    for a in idx:
        shp = mu[a].shape
        ga = np.broadcast_to(np.asarray(1.0 if g is None else (g[a] if g.ndim == 3 else g), np.float64), shp)
        wa = np.broadcast_to(np.asarray(1.0 if w is None else (w[a] if w.ndim == 3 else w), np.float64), shp)
        wg = wa / ga
        p = np.maximum(mu[a], 0.0)
        any_p = any_p or bool((p[wg != 0] > 0).any())
        s1 += float((wg * p).sum(dtype=np.float64))
        nz = (b[a] != 0) & (wg != 0)
        if not nz.any():
            continue
        ba = np.asarray(0.0 if bg is None else (bg[a] if bg.ndim == 3 else bg), np.float64)
        c = np.broadcast_to(ba, shp)[nz] + eps_counts * ga[nz]
        terms.append((p[nz].astype(np.float32), c.astype(np.float32), (wg[nz] * b[a][nz]).astype(np.float32)))
    if not any_p:
        return 1.0
    s = 1.0
    for _ in range(int(max_iter)):
        d1, d2 = s1, 0.0
        for p, c, wb in terms:
            p64 = p.astype(np.float64)
            m = s * p64 + c
            q = wb * p64 / m
            d1 -= float(q.sum())
            d2 += float((q * p64 / m).sum())
        if d2 <= 0.0:
            break
        step = d1 / d2
        s_new = max(s - step, 0.2 * s)      # stay positive (Newton from the right of a convex function)
        if abs(s_new - s) <= tol * s:
            s = s_new
            break
        s = s_new
    return float(s)


_NULL_KERNELS = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define PER(a, p, i) ((p) ? (a)[(i) % (p)] : 0.0f)
// per (angle, translation) oy: G = sum_k (w/g) p_k b / mu, H = sum_k (w/g) p_k   (mu = s p_k + bg + eps g)
__kernel void null_rows(__global const float *b, __global const float *s, __global const float *p,
                        __global const float *w, const ulong pw, __global const float *g, const ulong pg,
                        __global const float *bg, const ulong pbg, const float eps, const ulong NK, const ulong row,
                        __global double *G, __global double *H, const ulong noy)
{
    const ulong oy = get_global_id(0);
    if (oy >= noy) return;
    double gs = 0.0, hs = 0.0;
    const float so = s[oy];
    for (ulong k = 0; k < NK; k++) {
        const ulong i = oy * NK + k;
        const float wi = pw ? w[i % pw] : 1.0f;
        if (wi == 0.0f) continue;
        const float gi = pg ? g[i % pg] : 1.0f;
        const double mu = (double)so * p[k] + PER(bg, pbg, i) + (double)eps * gi;
        const double c = (double)wi / gi * p[k];
        gs += c * b[i] / mu;
        hs += c;
    }
    G[oy] = gs;
    H[oy] = hs;
}
// per segment k, over the fitted angles: N = sum (w/g) s b / mu, D = sum (w/g) s
__kernel void null_cols(__global const float *b, __global const float *s, __global const float *p,
                        __global const float *w, const ulong pw, __global const float *g, const ulong pg,
                        __global const float *bg, const ulong pbg, const float eps, const ulong NK, const ulong My,
                        __global const uchar *fit, const ulong NO, __global double *N, __global double *D)
{
    const ulong k = get_global_id(0);
    if (k >= NK) return;
    double ns = 0.0, ds = 0.0;
    for (ulong o = 0; o < NO; o++) {
        if (!fit[o]) continue;
        for (ulong y = 0; y < My; y++) {
            const ulong oy = o * My + y, i = oy * NK + k;
            const float wi = pw ? w[i % pw] : 1.0f;
            if (wi == 0.0f) continue;
            const float gi = pg ? g[i % pg] : 1.0f;
            const double mu = (double)s[oy] * p[k] + PER(bg, pbg, i) + (double)eps * gi;
            const double c = (double)wi / gi * s[oy];
            ns += c * b[i] / mu;
            ds += c;
        }
    }
    N[k] = ns;
    D[k] = ds;
}
"""


class NullModel:
    """The texture-free model of a fit (null_model): density (Ny, Nx) x profile (data_shape[2:]), and its prediction
    in the operator's data units (A x convention: the background not included)."""

    def __init__(self, density, profile, sino, data_shape, history):
        self.density, self.profile, self._sino = density, profile, sino
        self.data_shape = tuple(data_shape)
        self.history = history

    def prediction(self):
        """(N_Omega, My, N_eta, N_rings) float32: s(omega, y) p(eta, ring)."""
        n_seg = int(np.prod(self.data_shape[2:]))
        return (self._sino[:, :, None] * self.profile.reshape(1, 1, n_seg)).astype(np.float32).reshape(self.data_shape)


def null_model(op, loss, n_iter=80, support="fov", verbose=False):
    """The null model of the model comparisons: a texture-free sample, the per-voxel density d (Ny, Nx) times ONE
    (eta, ring) profile p shared by all voxels and angles (powder rings with whatever intensity and eta variation the
    data have),

        mu(omega, y, eta, ring) = (R d)(omega, y) p(eta, ring) + background,

    R the parallel projection of the operator's geometry (op.angles, cor_offset, image_width). Fitted by EM (maximum
    Poisson likelihood, alternating p and d; multiplicative, d >= 0 on the support) on the loss's fitted angles: the
    loss's data, gain, weights and background (a Poisson loss; SparseCounts data are densified). The texture model
    should beat it on held-out angles; the ratio of the two held-out deviances is the reports' "texture gain".

    Returns a NullModel: .prediction() (data shape, the A x convention), .density, .profile, .history (verbose:
    the fitted deviance per point every 10 iterations). GPU memory: the data (4 bytes per point) and the periodic weights;
    the sums in double precision."""
    import pyopencl as cl
    import pyopencl.array as clarray
    from .operators.parallel_radon import ParallelRadon
    from .optimization.prox import support_mask_to_gpu
    from .utils.arrays import flat_data_shape, per_point_host
    q = op.queue
    dshape = tuple(op.data_shape)
    NO, My, NK = flat_data_shape(dshape)
    b = np.ascontiguousarray(np.asarray(loss.b, np.float32).reshape(NO, My, NK))
    fit = np.zeros(NO, bool)
    fit[loss.fitted_rows()] = True

    def per(a):
        if a is None:
            return clarray.zeros(q, 1, np.float32), 0
        h = per_point_host(_host(a), dshape, "null_model")
        return clarray.to_device(q, h), h.size
    (w, pw), (g, pg), (bg, pbg) = per(loss.weights), per(getattr(loss, "gain", None)), \
        per(getattr(loss, "background", None))
    eps = np.float32(getattr(loss, "eps_counts", 1e-3))
    Rd = ParallelRadon(q, (op.Nx, op.Ny), op.angles, My, image_width=op.image_width, detector_width=float(My),
                       detector_shift=op.cor_offset, angle_weights=1.0)
    npx = op.Nx * op.Ny
    sm = support_mask_to_gpu(q, op, support)
    inside = np.ones(npx, bool) if sm is None else sm.get().astype(bool)
    img = clarray.zeros(q, (npx, 4), np.float32)
    sino = clarray.zeros(q, (NO, My, 4), np.float32)

    def fwd(d):
        h = np.zeros((npx, 4), np.float32)
        h[:, 0] = d
        img.set(h)
        Rd.forward(img, sino, 4)
        return np.ascontiguousarray(sino.get()[:, :, 0], np.float64)

    def bwd(sv):
        h = np.zeros((NO, My, 4), np.float32)
        h[:, :, 0] = sv
        sino.set(h)
        Rd.backward(sino, img, 4)
        return img.get()[:, 0].astype(np.float64)

    prg = cl.Program(op.ctx, _NULL_KERNELS).build()
    k_rows, k_cols = cl.Kernel(prg, "null_rows"), cl.Kernel(prg, "null_cols")
    b_d = clarray.to_device(q, b.ravel())
    fit_d = clarray.to_device(q, fit.astype(np.uint8))
    s_d = clarray.empty(q, NO * My, np.float32)
    p_d = clarray.empty(q, NK, np.float32)
    G = clarray.empty(q, NO * My, np.float64)
    H = clarray.empty(q, NO * My, np.float64)
    Nn = clarray.empty(q, NK, np.float64)
    Dn = clarray.empty(q, NK, np.float64)
    args_w = (w.data, np.uint64(pw), g.data, np.uint64(pg), bg.data, np.uint64(pbg), eps, np.uint64(NK))

    d = inside.astype(np.float64)
    s = fwd(d)
    bgh = np.zeros(1) if pbg == 0 else np.resize(bg.get(), My * NK).reshape(My, NK)
    p = np.maximum((b[fit] - bgh).mean((0, 1)), 1e-6) / max(s[fit].mean(), 1e-9)
    loc = 64
    history = []
    for it in range(int(n_iter)):
        s_d.set(s.astype(np.float32).ravel())
        p_d.set(p.astype(np.float32))
        k_cols(q, (-(-NK // loc) * loc,), (loc,), b_d.data, s_d.data, p_d.data, *args_w, np.uint64(My), fit_d.data,
               np.uint64(NO), Nn.data, Dn.data)
        num, den = Nn.get(), Dn.get()
        p = np.where(den > 0, p * num / np.maximum(den, 1e-300), p)
        p_d.set(p.astype(np.float32))
        k_rows(q, (-(-NO * My // loc) * loc,), (loc,), b_d.data, s_d.data, p_d.data, *args_w, np.uint64(My * NK),
               G.data, H.data, np.uint64(NO * My))
        Gh = G.get().reshape(NO, My) * fit[:, None]
        Hh = H.get().reshape(NO, My) * fit[:, None]
        den_x = bwd(Hh)
        d = np.where(inside & (den_x > 0), d * bwd(Gh) / np.maximum(den_x, 1e-300), 0.0)
        s = fwd(d)
        if verbose and ((it + 1) % 10 == 0 or it + 1 == n_iter):   # a host pass over the data: only when asked
            m = NullModel(d.reshape(op.Ny, op.Nx), p.reshape(dshape[2:]), s, dshape, None)
            f = loss(m.prediction(), per_point=True)
            history.append({"iteration": it + 1, "fitted_per_point": f})
            print(f"[null model {it + 1}] fitted deviance per point {f:.4f}", flush=True)
    return NullModel(d.reshape(op.Ny, op.Nx), p.reshape(dshape[2:]), s, dshape, history)


def coarse_deviance(b, mu, gain=None, weights=None, background=None, rows=None, rotation_bins=1, eta_bins=1,
                    translation_bins=1, eps_counts=1e-3, per_point=True):
    """The Poisson deviance in a COARSE common space, so that fits with different binning (or different models of the
    same data) are scored on the same counts: data and expected counts converted to photons (b / g, (max(mu, 0) + bg)
    / g), summed over blocks of rotation_bins x translation_bins x eta_bins cells (sums of Poisson counts are
    Poisson), then the deviance of the sums. A coarse cell counts only if every fine cell in it has weight != 0 (the
    weights mark valid cells here; their values are not used), and a coarse angle block only if all its angles are in
    `rows` (None: all). The data shape must be (N_Omega, My, N_eta, N_rings); incomplete blocks at the end are left
    out. Use the same coarse cell size in degrees for every fit that is compared (e.g. 1 x 1 deg in rotation x eta:
    rotation_bins = 1 deg / rotation bin width, eta_bins = 1 deg / eta bin width).
    Returns the deviance (per coarse point with per_point)."""
    b, mu = _host(b), _host(mu)
    if b.ndim != 4:
        raise ValueError("coarse_deviance needs the data shape (N_Omega, My, N_eta, N_rings)")
    NO, My, NE, NR = b.shape
    ko, kt, ke = int(rotation_bins), int(translation_bins), int(eta_bins)
    no, ny, ne = NO // ko, My // kt, NE // ke
    shape = tuple(b.shape)

    def full(a, dflt):
        if a is None:
            return np.full((1, 1, 1), dflt, np.float64)
        h = _per_row(_host(a), shape, "coarse_deviance")
        return h.reshape(h.shape[:-1] + (NE, NR)) if h.ndim >= 1 else h
    g, w, bg = full(gain, 1.0), full(weights, 1.0), full(background, 0.0)
    pick = lambda a, i: a[i] if a.ndim == 4 else a       # data-shaped arrays per angle, the others as they are

    rmask = np.ones(NO, bool)
    if rows is not None:
        r = np.asarray(rows)
        rmask = np.zeros(NO, bool)
        rmask[np.flatnonzero(r) if r.dtype == bool else r.astype(np.int64)] = True
    total, count = 0.0, 0
    for c in range(no):
        idx = np.arange(c * ko, (c + 1) * ko)
        if not rmask[idx].all():
            continue
        d = np.zeros((ny, ne, NR))
        m = np.zeros((ny, ne, NR))
        valid = np.ones((ny, ne, NR), bool)
        for i in idx:
            gi = np.broadcast_to(pick(g, i), (My, NE, NR))[:ny * kt, :ne * ke]
            wi = np.broadcast_to(pick(w, i), (My, NE, NR))[:ny * kt, :ne * ke]
            bgi = np.broadcast_to(pick(bg, i), (My, NE, NR))[:ny * kt, :ne * ke]
            bi = b[i, :ny * kt, :ne * ke].astype(np.float64)
            mi = np.maximum(mu.reshape(shape)[i, :ny * kt, :ne * ke].astype(np.float64), 0.0) + bgi
            blk = lambda a: a.reshape(ny, kt, ne, ke, NR).sum((1, 3))
            d += blk(bi / gi)
            m += blk(mi / gi)
            valid &= (wi != 0).reshape(ny, kt, ne, ke, NR).all((1, 3))
        m += eps_counts
        with np.errstate(divide="ignore", invalid="ignore"):
            t = m - d + np.where(d > 0, d * np.log(np.where(d > 0, d, 1.0) / m), 0.0)
        total += float(t[valid].sum())
        count += int(valid.sum())
    return total / max(count, 1) if per_point else total
