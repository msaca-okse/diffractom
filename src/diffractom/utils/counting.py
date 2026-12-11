"""Counting statistics of integrated diffraction data: the gain of a data point (variance / mean, in data units
per detected photon), as the Poisson loss needs it (gain=).

A photon-counting detector gives Poisson counts c_p per pixel. pyFAI's integrate2d returns per (azimuthal, radial)
bin I = sum_p c_p / sum_p n_p, with n_p the pixel's normalisation (solid angle x polarization x flat field ...).
For counts proportional to n_p within the bin (a smooth signal), E[I] = lambda and var[I] = lambda / sum_p n_p, so
the bin has the gain 1 / sum_p n_p. Summing the radial bins of a ring window with a flat profile gives the mean of
their gains. Later reduction steps change the gain as follows:

    summing data points (frames, omega bins)        gain unchanged
    averaging n repeated measurements               gain / n
    multiplying the data by s (e.g. ring scaling)   gain x s

so for data summed over omega bins, with repeated translations averaged and the rings rescaled, the gain of a data
point (translation y, eta bin, ring r) is s_r * g(eta, r) / n_repeats(y).
"""
import numpy as np


def pyfai_gain(ai, mask, npt_rad, npt_azim, ring_windows, unit="q_nm^-1", radial_range=None, azimuth_range=None,
               polarization_factor=None, method=("no", "csr", "cython"), **integrate_kwargs):
    """
    Gain of ring-window sums of pyFAI integrate2d bins, per (azimuthal bin, ring).

    ai : pyFAI AzimuthalIntegrator (the geometry of the integration)
    mask : the detector mask of the integration (nonzero = masked)
    npt_rad, npt_azim, unit, radial_range, azimuth_range, polarization_factor, integrate_kwargs : exactly as passed to
        integrate2d for the data (they set the bins and the normalisation); method only needs to reproduce the
        pixel splitting ("no" splitting: every pixel counted in one bin).
    ring_windows : (lo, hi) of every ring in the radial unit; a ring is the sum of the radial bins with
        lo <= centre < hi.
    returns (gain, n_pixels): gain (npt_azim, n_rings), the mean over the window's non-empty radial bins of
        1 / sum(normalisation) (NaN where a window has no pixels), and the number of pixels per (azimuthal bin, ring).
    """
    ones = np.ones(ai.detector.shape, np.float32)
    kw = dict(npt_rad=npt_rad, npt_azim=npt_azim, unit=unit, mask=mask, method=method,
              polarization_factor=polarization_factor, **integrate_kwargs)
    if radial_range is not None:
        kw["radial_range"] = tuple(radial_range)
    if azimuth_range is not None:
        kw["azimuth_range"] = tuple(azimuth_range)
    res = ai.integrate2d_ng(ones, **kw)
    sum_norm = np.asarray(res.sum_normalization, dtype=np.float64)
    count = np.asarray(res.count, dtype=np.float64)
    if sum_norm.ndim == 3:
        sum_norm = sum_norm[..., 0]
    if count.ndim == 3:
        count = count[..., 0]
    radial = np.asarray(res.radial)
    if sum_norm.shape != (npt_azim, len(radial)):
        sum_norm, count = sum_norm.T, count.T
    gain = np.full((npt_azim, len(ring_windows)), np.nan)
    npix = np.zeros((npt_azim, len(ring_windows)))
    for r, (lo, hi) in enumerate(ring_windows):
        sel = (radial >= lo) & (radial < hi)
        sn = sum_norm[:, sel]
        ok = sn > 0
        g = np.where(ok, 1.0 / np.where(ok, sn, 1.0), 0.0)
        nb = ok.sum(axis=1)
        gain[:, r] = np.where(nb > 0, g.sum(axis=1) / np.maximum(nb, 1), np.nan)
        npix[:, r] = count[:, sel].sum(axis=1)
    return gain, npix


def gain_from_pairs(a, b, axis=None, max_mean=None):
    """
    Empirical gain from two measurements a, b of the same quantities (e.g. a translation recorded twice):
    sum((a - b)^2 / 2) / sum((a + b) / 2) over `axis` (None: all). Data points whose mean exceeds max_mean are left
    out (bright spots, where scatter between the measurements other than counting noise dominates). Includes any
    non-Poisson scatter; compare with pyfai_gain.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = 0.5 * (a + b)
    v = 0.5 * (a - b) ** 2
    ok = np.isfinite(m) & np.isfinite(v)
    if max_mean is not None:
        ok &= m <= max_mean
    return np.where(ok, v, 0).sum(axis=axis) / np.where(ok, m, 0).sum(axis=axis)


def median_background(b, rotation_bins, eta_bins, rows=None):
    """A background per (translation, eta, ring) that does not depend on the rotation angle: the median over the
    rotation of coarse cells (rotation_bins x eta_bins fine bins summed), divided by the cell size and spread evenly
    over the fine eta bins inside. Diffraction spots occupy a few rotation bins of a cell's history, the diffuse
    background all of them, so the median ignores the spots. Summing first matters at fine binning: a fine bin holds
    about one count, and the median of such small integers is biased low (ID11 open data 2026-12-10: ~1 x 1 deg cells).

    b: (N_Omega, My, N_eta, N_rings) counts (or data units, background in the same units); rotation_bins, eta_bins:
    the cell size in fine bins (N_eta must be a multiple of eta_bins; incomplete rotation blocks at the end are left
    out); rows: the angles whose cells enter the median (bool (N_Omega,) or indices; e.g. the fitted angles; a block
    enters only if all its angles do). Returns (My, N_eta, N_rings) float32, per fine rotation bin."""
    b = np.asarray(b)
    if b.ndim != 4:
        raise ValueError("median_background needs b shaped (N_Omega, My, N_eta, N_rings)")
    NO, My, NE, NR = b.shape
    ko, ke = int(rotation_bins), int(eta_bins)
    if NE % ke:
        raise ValueError(f"N_eta = {NE} is not a multiple of eta_bins = {ke}")
    noc = NO // ko
    use = np.ones(NO, bool)
    if rows is not None:
        r = np.asarray(rows)
        use = np.zeros(NO, bool)
        use[np.flatnonzero(r) if r.dtype == bool else r.astype(np.int64)] = True
    keep = use[:noc * ko].reshape(noc, ko).all(1)
    if not keep.any():
        raise ValueError("no complete rotation block among the rows")
    cells = np.stack([b[c * ko:(c + 1) * ko].reshape(ko, My, NE // ke, ke, NR).sum((0, 3), dtype=np.float64)
                      for c in np.flatnonzero(keep)])
    return np.repeat(np.median(cells, axis=0) / (ko * ke), ke, axis=1).astype(np.float32)


def _translation_block(b, ys):
    """b[:, ys] as a dense float32 array; b dense or SparseCounts (without densifying the rest)."""
    if hasattr(b, "indptr"):
        No, My = b.shape[0], b.shape[1]
        seg = b.row // My
        out = np.zeros((No, len(ys), seg), np.float32)
        pos = {int(y): i for i, y in enumerate(ys)}
        for a in range(No):
            lo, hi = b.indptr[a], b.indptr[a + 1]
            idx, val = b.indices[lo:hi].astype(np.int64), b.values[lo:hi]
            yy = idx // seg
            for y, i in pos.items():
                sel = yy == y
                out[a, i, idx[sel] - y * seg] = val[sel]
        return out.reshape((No, len(ys)) + tuple(b.shape[2:]))
    return np.asarray(b[:, ys], np.float32)


def spot_widths(b, rotation_step, eta_step, gain=1.0, translations=6, k_sigma=8.0, factor=2.0, rows=None):
    """The median FWHM of the diffraction spots in rotation and in eta, measured on ring data, and the bins they suggest.

    b : (N_Omega, My, N_eta, N_rings) at the native (or a fine) binning, dense or SparseCounts.
    rotation_step, eta_step : the bin widths of b (any angle unit; the results are in the same unit).
    gain : data units per photon (scalar or broadcastable to (N_eta, N_rings)), to set the peak threshold in counts.
    translations : how many central translations to measure (int), or their indices.
    k_sigma : a peak must exceed median + k_sigma sqrt(median + 1) (in counts) of its series.
    factor : the suggested bin = factor x the median FWHM (2: the ID11 fits of 2026-12-10, bins of about 2 x FWHM won
        on held-out data in 3 of 4 datasets, tie in the 4th).
    rows : rotation angles to use (bool or indices; default all).

    Every (translation, eta, ring) series along the rotation and every (rotation, translation, ring) series along eta
    (periodic) is searched for isolated peaks; their widths at half height above the local base (scipy peak_widths)
    give the FWHM. Spots that overlap only widen the estimate (the suggested bins err on the coarse side). Returns a
    dict: fwhm_rotation, fwhm_eta (medians), per_ring [{ring, fwhm_rotation, fwhm_eta, n_rotation, n_eta}],
    bin_rotation, bin_eta (factor x FWHM, never below the step) and rotation_binning, eta_binning (the integer factors
    on the given steps)."""
    from scipy.signal import find_peaks, peak_widths
    shape = tuple(b.shape)
    if len(shape) != 4:
        raise ValueError(f"b must be (N_Omega, My, N_eta, N_rings), got {shape}")
    No, My, NE, NR = shape
    ys = np.asarray(translations, np.int64) if np.ndim(translations) else \
        np.arange(max(0, My // 2 - int(translations) // 2), min(My, My // 2 - int(translations) // 2 + int(translations)))
    d = _translation_block(b, ys)
    if rows is not None:
        rr = np.asarray(rows)
        d = d[np.flatnonzero(rr) if rr.dtype == bool else rr]
    c = d / np.broadcast_to(np.asarray(gain, np.float32), (NE, NR))[None, None]      # counts

    def widths(series, wrap):
        out = []
        for s_ in series:
            med = float(np.median(s_))
            thr = med + k_sigma * np.sqrt(med + 1.0)
            if s_.max() <= thr:
                continue
            y = np.concatenate([s_, s_[:min(50, len(s_))]]) if wrap else s_
            pk, pr = find_peaks(y, height=thr, prominence=0.5 * (thr - med))
            if wrap:
                keep = pk < len(s_)
                pk = pk[keep]
                pr = {k_: v[keep] for k_, v in pr.items()}
            if pk.size:
                w = peak_widths(y, pk, rel_height=0.5, prominence_data=(pr["prominences"], pr["left_bases"],
                                                                         pr["right_bases"]))[0]
                out.append(w)
        return np.concatenate(out) if out else np.zeros(0)

    per_ring, wr_all, we_all = [], [], []
    for r in range(NR):
        wr = widths(c[:, :, :, r].reshape(c.shape[0], -1).T, False) * rotation_step
        we = widths(c[:, :, :, r].reshape(-1, NE), True) * eta_step
        wr_all.append(wr)
        we_all.append(we)
        per_ring.append({"ring": r, "fwhm_rotation": float(np.median(wr)) if wr.size else None,
                         "fwhm_eta": float(np.median(we)) if we.size else None,
                         "n_rotation": int(wr.size), "n_eta": int(we.size)})
    wr, we = np.concatenate(wr_all), np.concatenate(we_all)
    fr = float(np.median(wr)) if wr.size else None
    fe = float(np.median(we)) if we.size else None
    out = {"fwhm_rotation": fr, "fwhm_eta": fe, "per_ring": per_ring, "translations": [int(v) for v in ys],
           "factor": float(factor)}
    for name, f, step in (("rotation", fr, rotation_step), ("eta", fe, eta_step)):
        bn = None if f is None else max(float(step), factor * f)
        out[f"bin_{name}"] = bn
        out[f"{name}_binning"] = None if bn is None else max(1, int(round(bn / step)))
    return out
