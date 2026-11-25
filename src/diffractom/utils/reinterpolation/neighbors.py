"""The sparse interpolation matrices G (CSR, rows sorted by column) of so3.py and s2.py for large orientation sets, built
on the host with a KD-tree: only pairs within the cutoff are visited (O(M log K) instead of testing all M x K pairs on the GPU), and the
rows are in a fixed order, so the interpolation is reproducible bitwise."""
import numpy as np
from scipy.spatial import cKDTree

KDTREE_MIN_K = 100_000   # method="auto": the KD-tree above this many grid orientations (V100: the GPU build of 2e4 x 2e4
                         # took 0.3 s, the KD-tree 1.4 s; the GPU's cost grows with K, the tree's with log K)


def sort_rows(row_ptr, cols, vals):
    """Device CSR arrays (rows filled in any order) -> host arrays with every row sorted by column."""
    rp = row_ptr.get().astype(np.int64)
    n = int(rp[-1])
    c = cols.get()[:n].astype(np.int64)
    v = vals.get()[:n]
    rows = np.repeat(np.arange(len(rp) - 1), np.diff(rp))
    order = np.lexsort((c, rows))
    return rp.astype(np.int32), c[order].astype(np.int32), v[order].astype(np.float32)


def _quat_mul_inv(a, b):
    """a * b^-1 for quaternions (x, y, z, w), broadcast."""
    bx, by, bz, bw = -b[..., 0], -b[..., 1], -b[..., 2], b[..., 3]
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def _csr(rows_m, cols_k, vals, M):
    order = np.lexsort((cols_k, rows_m))
    rows_m, cols_k, vals = rows_m[order], cols_k[order], vals[order]
    row_ptr = np.zeros(M + 1, np.int64)
    np.cumsum(np.bincount(rows_m, minlength=M), out=row_ptr[1:])
    if row_ptr[-1] > np.iinfo(np.int32).max:
        raise ValueError("the interpolation matrix has more than 2^31 entries; use a smaller cutoff_sigma")
    return row_ptr.astype(np.int32), cols_k.astype(np.int32), vals.astype(np.float32)


def so3_csr(grid_quat, eval_quat, sym_quat, sigma, cutoff_sigma, chunk=20000):
    """G[m, k] = exp(-angle^2 / (2 sigma^2)) for angle = min_s misorientation(eval_m s^-1, grid_k) < cutoff_sigma sigma.
    Quaternions (x, y, z, w), (K, 4), (M, 4), (Ns, 4)."""
    g = np.asarray(grid_quat, np.float64)
    e = np.asarray(eval_quat, np.float64)
    s = np.asarray(sym_quat, np.float64)
    K, M = len(g), len(e)
    cos_half = np.cos(0.5 * cutoff_sigma * sigma)
    radius = np.sqrt(max(0.0, 2.0 - 2.0 * cos_half)) * (1 + 1e-9) + 1e-12  # |q - p| for unit quaternions
    tree = cKDTree(np.vstack([g, -g]))
    rows, cols, vals = [], [], []
    for m0 in range(0, M, chunk):
        T = _quat_mul_inv(e[m0:m0 + chunk, None, :], s[None, :, :])        # (n, Ns, 4)
        n, Ns = T.shape[:2]
        hits = tree.query_ball_point(T.reshape(-1, 4), radius, workers=-1)
        lens = np.fromiter((len(h) for h in hits), np.int64, n * Ns)
        if lens.sum() == 0:
            continue
        mm = np.repeat(np.arange(n * Ns) // Ns, lens)
        kk = np.concatenate([np.asarray(h, np.int64) for h in hits if len(h)]) % K
        key = np.unique(mm * K + kk)
        mm, kk = key // K, key % K
        d = np.max(np.abs(np.einsum("psi,pi->ps", T[mm], g[kk])), axis=1)  # cos(angle / 2) of the closest equivalent
        keep = d >= cos_half
        mm, kk, d = mm[keep], kk[keep], np.clip(d[keep], 0.0, 1.0)
        ang = 2.0 * np.arccos(d)
        rows.append(mm + m0)
        cols.append(kk)
        vals.append(np.exp(-0.5 * (ang / sigma) ** 2))
    if not rows:
        return np.zeros(M + 1, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)
    return _csr(np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), M)


def s2_csr(grid_poles, eval_poles, sigma, cutoff_sigma, chunk=200000):
    """G[m, k] = exp(-angle^2 / (2 sigma^2)) for the axial angle arccos|p_m . q_k| < min(cutoff_sigma sigma, pi/2)."""
    g = np.asarray(grid_poles, np.float64)
    e = np.asarray(eval_poles, np.float64)
    K, M = len(g), len(e)
    cut = min(cutoff_sigma * sigma, 0.5 * np.pi)
    cos_cut = np.cos(cut)
    radius = np.sqrt(max(0.0, 2.0 - 2.0 * cos_cut)) * (1 + 1e-9) + 1e-12
    tree = cKDTree(np.vstack([g, -g]))
    rows, cols, vals = [], [], []
    for m0 in range(0, M, chunk):
        P = e[m0:m0 + chunk]
        hits = tree.query_ball_point(P, radius, workers=-1)
        lens = np.fromiter((len(h) for h in hits), np.int64, len(P))
        if lens.sum() == 0:
            continue
        mm = np.repeat(np.arange(len(P)), lens)
        kk = np.concatenate([np.asarray(h, np.int64) for h in hits if len(h)]) % K
        key = np.unique(mm * K + kk)
        mm, kk = key // K, key % K
        d = np.clip(np.abs(np.einsum("pi,pi->p", P[mm], g[kk])), 0.0, 1.0)
        keep = d >= cos_cut
        mm, kk, d = mm[keep], kk[keep], d[keep]
        rows.append(mm + m0)
        cols.append(kk)
        vals.append(np.exp(-0.5 * (np.arccos(d) / sigma) ** 2))
    if not rows:
        return np.zeros(M + 1, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)
    return _csr(np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), M)
