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
    without a tunable parameter: x *= poisson_best_scale(b, A x, ..., rows=fitted). Returns a float (1.0 when mu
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
    terms = []
    for a in idx:      # per angle: (w/g, p, c, b) of the counted points, float64
        ga = np.asarray(1.0 if g is None else (g[a] if g.ndim == 3 else g), np.float64)
        wa = np.asarray(1.0 if w is None else (w[a] if w.ndim == 3 else w), np.float64)
        ba = np.asarray(0.0 if bg is None else (bg[a] if bg.ndim == 3 else bg), np.float64)
        shp = mu[a].shape
        wg = np.broadcast_to(wa / ga, shp)
        keep = wg != 0
        terms.append((wg[keep], np.maximum(mu[a].astype(np.float64), 0.0)[keep],
                      (np.broadcast_to(ba, shp) + eps_counts * np.broadcast_to(ga, shp))[keep],
                      b[a].astype(np.float64)[keep]))
    if not any(t[1].any() for t in terms):
        return 1.0
    s = 1.0
    for _ in range(int(max_iter)):
        d1 = d2 = 0.0
        for wg, p, c, bb in terms:
            m = s * p + c
            d1 += float((wg * p * (1.0 - bb / m)).sum())
            d2 += float((wg * p * p * bb / (m * m)).sum())
        if d2 <= 0.0:
            break
        step = d1 / d2
        s_new = max(s - step, 0.2 * s)      # stay positive (Newton from the right of a convex function)
        if abs(s_new - s) <= tol * s:
            s = s_new
            break
        s = s_new
    return float(s)
