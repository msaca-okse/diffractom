"""The rotation-axis position of a 360-degree scan from Friedel symmetry (rotation_center_friedel).

The counts of a ring summed over eta at (rotation omega, translation y) equal those at (omega + pi, 2c - y), with c
the translation at which the beam crosses the rotation axis (absorption and the Lorentz factor aside: the same
grains diffract into the same ring, the path through the sample reversed). It needs no image and no model, and it
works for half scans (translations on one side of the axis, as the ID11 superalloy MA-4752: 362 deg, dty -130..+5 um),
where the centroid sinusoid of the sinogram is biased (-43 um there, Friedel -0.3 um): only translations whose mirror
2c - y lies inside the scanned range enter, so the scan must reach a little past the axis.
"""
import numpy as np


def rotation_center_friedel(b, rotation_angles, translations, candidates=None, rings=None):
    """The axis position c (in the unit of `translations`) that best maps the data at omega onto omega + pi mirrored.

    b : (N_Omega, My, N_eta, N_rings) ring data, (N_Omega, My, N_rings) summed over eta, or (N_Omega, My).
    rotation_angles : (N_Omega,) bin centers in radians, sorted; the scan should cover about 2 pi.
    translations : (My,) translation of each data column, sorted ascending.
    candidates : the c values to test (default: 201 values across the middle half of the translation range).
    rings : ring indices to use (default all).

    For each candidate c the relative mismatch sum (A - B)^2 / sum ((A + B) / 2)^2 is computed over every (omega,
    y) with omega + pi inside the scan (nearest bin, within half a bin) and 2c - y inside the translations (linear
    interpolation in y), A = S(omega, y), B = S(omega + pi, 2c - y). Returns a dict: center (a parabola through the
    best candidate and its neighbors), best_candidate, candidates, mismatch, pairs (number of (omega, y) pairs)."""
    S = np.asarray(b, np.float64)
    if S.ndim == 4:
        S = S.sum(axis=2)
    if S.ndim == 2:
        S = S[..., None]
    if S.ndim != 3:
        raise ValueError(f"b must be (N_Omega, My[, N_eta], N_rings) or (N_Omega, My), got {np.shape(b)}")
    if rings is not None:
        S = S[..., list(rings)]
    rot = np.asarray(rotation_angles, np.float64)
    y = np.asarray(translations, np.float64)
    if rot.shape != (S.shape[0],) or y.shape != (S.shape[1],):
        raise ValueError("rotation_angles / translations do not match the data's first two axes")
    if np.any(np.diff(rot) <= 0) or np.any(np.diff(y) <= 0):
        raise ValueError("rotation_angles and translations must be sorted ascending")
    NB = len(rot)
    tgt = rot + np.pi
    j = np.clip(np.searchsorted(rot, tgt), 1, NB - 1)
    j = np.where(np.abs(rot[j] - tgt) < np.abs(rot[j - 1] - tgt), j, j - 1)
    half_bin = 0.5 * float(np.median(np.diff(rot)))
    okb = np.abs(rot[j] - tgt) <= half_bin * 1.001
    if not okb.any():
        raise ValueError("no rotation bin has its omega + pi inside the scan: the scan must cover more than pi")
    if candidates is None:
        lo, hi = y[0] + 0.25 * (y[-1] - y[0]), y[-1] - 0.25 * (y[-1] - y[0])
        candidates = np.linspace(lo, hi, 201)
    cands = np.asarray(candidates, np.float64)
    A_all = S[okb]                       # (n_ok, My, R) at omega
    Bsrc = S[j[okb]]                     # (n_ok, My, R) at omega + pi
    mism, pairs = np.full(len(cands), np.inf), np.zeros(len(cands), np.int64)
    for i, c in enumerate(cands):
        ym = 2.0 * c - y
        inside = (ym >= y[0]) & (ym <= y[-1])
        if not inside.any():
            continue
        k = np.clip(np.searchsorted(y, ym[inside]), 1, len(y) - 1)
        t = ((ym[inside] - y[k - 1]) / (y[k] - y[k - 1]))[None, :, None]
        B = (1.0 - t) * Bsrc[:, k - 1] + t * Bsrc[:, k]
        A = A_all[:, inside]
        den = (((A + B) / 2.0) ** 2).sum()
        if den > 0:
            mism[i] = float(((A - B) ** 2).sum() / den)
            pairs[i] = int(A.shape[0] * A.shape[1])
    if not np.isfinite(mism).any():
        raise ValueError("no candidate has mirrored translations inside the scan")
    ib = int(np.argmin(mism))
    center = float(cands[ib])
    if 0 < ib < len(cands) - 1 and np.all(np.isfinite(mism[ib - 1:ib + 2])):
        f0, f1, f2 = mism[ib - 1:ib + 2]
        d = f0 - 2.0 * f1 + f2
        if d > 0:
            center = float(cands[ib] + 0.5 * (f0 - f2) / d * (cands[ib + 1] - cands[ib]))
    return {"center": center, "best_candidate": float(cands[ib]), "candidates": cands, "mismatch": mism,
            "pairs": pairs}


def sample_radius(b, translations, center, threshold=0.1, margin=2.0):
    """The sample radius about the rotation axis from the translations that carry signal (rotation invariant).

    b : data with rotation first and translation second ((N_Omega, My, ...)); summed over everything but translation.
    translations : (My,) translation of each column; center : the axis position (same unit, e.g.
    rotation_center_friedel()["center"]). A translation carries signal when its mean is above threshold x the largest.
    Returns the largest |y - center| over those translations plus margin translation steps (same unit)."""
    b = np.asarray(b)
    prof = b.reshape(b.shape[0], b.shape[1], -1).astype(np.float64).sum(axis=(0, 2))
    y = np.asarray(translations, np.float64)
    if prof.max() <= 0:
        raise ValueError("no signal in the data")
    inside = prof > threshold * prof.max()
    step = float(np.median(np.abs(np.diff(y))))
    return float(np.abs(y[inside] - center).max() + margin * step)


def disk_support(shape, radius, center=None):
    """(Ny, Nx) boolean disk mask for the solvers' `support` (in place of "fov", which for a half scan keeps only
    the strip seen at all angles). radius and center in pixels; center (row, col) defaults to the grid center (the
    rotation axis on the reconstruction grid)."""
    Ny, Nx = shape
    cy, cx = ((Ny - 1) / 2.0, (Nx - 1) / 2.0) if center is None else center
    ii, jj = np.mgrid[0:Ny, 0:Nx]
    return (ii - cy) ** 2 + (jj - cx) ** 2 <= float(radius) ** 2
