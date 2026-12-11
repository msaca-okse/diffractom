"""Per-(eta, ring) detector corrections for integrated ring data: live-pixel coverage, polarization, solid angle, and
the Lorentz-blind band about the rotation axis. Geometry-agnostic: the pixel 2theta / eta (and optionally the cosine
of the angle between each pixel's ray and the detector normal) come from any calibration (pyFAI, ImageD11, ...).

Typical use with integrated data b (N_Omega, My, N_eta, N_rings) in counts:
    cov, npix, factor = cell_corrections(tth, eta, ring_edges, n_eta, live=~mask, cos_normal=cosn)
    gain = cov * factor                    # expected counts per unit model intensity, per (eta, ring) cell
    weights = (cov >= 0.9) & ~lorentz_band(eta_centers, eta_axis, np.deg2rad(5))[:, None]
and pass gain / weights to Poisson(b, gain=..., weights=...).
Angles in radians; eta in the convention of the data (diffractom: right-handed about the beam from eta_0_direction).
"""
import numpy as np


def polarization_factor(two_theta, eta, eta_polarization, degree=0.99):
    """Polarization factor of a linearly polarized beam (fraction `degree` along eta_polarization, the rest
    perpendicular): P = f (1 - sin^2 2th cos^2(eta - eta_pol)) + (1 - f) (1 - sin^2 2th sin^2(eta - eta_pol)).
    A horizontally polarized synchrotron beam: eta_polarization = the eta of the horizontal direction in the
    plane of the ring (scattering in the polarization plane is the weakest)."""
    s2 = np.sin(two_theta) ** 2
    c2 = np.cos(np.asarray(eta) - eta_polarization) ** 2
    return degree * (1.0 - s2 * c2) + (1.0 - degree) * (1.0 - s2 * (1.0 - c2))


def cell_corrections(two_theta, eta, ring_edges, n_eta, live=None, cos_normal=None, eta_polarization=None,
                     polarization_degree=0.99, eta_start=-np.pi):
    """Coverage and mean correction factor of each (eta bin, ring) cell from per-pixel geometry.

    two_theta, eta : pixel arrays (any shape, radians). ring_edges : (N_rings, 2) [lo, hi) 2theta windows.
    n_eta : eta bins of width 2 pi / n_eta from eta_start. live : boolean pixel array (True = not masked).
    cos_normal : |cos| of the angle between each pixel's ray and the detector normal (solid angle ~ cos^3 for a
    flat detector); None leaves the solid angle out. eta_polarization : see polarization_factor; None leaves the
    polarization out.
    Returns coverage (live / all pixels), npix (all pixels), factor (mean of polarization x solid angle over the
    live pixels; 1 where neither is given), each (n_eta, N_rings)."""
    tth = np.asarray(two_theta, np.float64).ravel()
    et = np.asarray(eta, np.float64).ravel()
    lv = np.ones(tth.size, bool) if live is None else np.asarray(live, bool).ravel()
    edges = np.asarray(ring_edges, np.float64).reshape(-1, 2)
    NR = len(edges)
    ring = np.full(tth.size, -1, np.int64)
    for k, (lo, hi) in enumerate(edges):
        ring[(tth >= lo) & (tth < hi)] = k
    eb = np.floor(np.mod(et - eta_start, 2 * np.pi) / (2 * np.pi) * n_eta).astype(np.int64)
    eb = np.clip(eb, 0, n_eta - 1)
    on = ring >= 0
    cell = eb[on] * NR + ring[on]
    n_all = np.bincount(cell, minlength=n_eta * NR).astype(np.float64)
    n_live = np.bincount(cell, lv[on].astype(np.float64), minlength=n_eta * NR)
    f = np.ones(on.sum())
    if eta_polarization is not None:
        f = f * polarization_factor(tth[on], et[on], eta_polarization, polarization_degree)
    if cos_normal is not None:
        f = f * np.abs(np.asarray(cos_normal, np.float64).ravel()[on]) ** 3
    fac = np.bincount(cell, f * lv[on], minlength=n_eta * NR) / np.maximum(n_live, 1)
    fac[n_live == 0] = 0.0
    shape = (n_eta, NR)
    return (n_live / np.maximum(n_all, 1)).reshape(shape), n_all.reshape(shape), fac.reshape(shape)


def lorentz_band(eta_centers, eta_axis, half_width, eta_bin_width=None):
    """Boolean (N_eta,) True for eta bins touching the Lorentz-blind band: |sin(eta - eta_axis)| < sin(half_width +
    half a bin), eta_axis = the eta of the rotation axis projected on the detector (both signs of the axis are in
    the band). Spots there cross the Ewald sphere slowly and smear over many rotation angles; give them weight 0."""
    e = np.asarray(eta_centers, np.float64)
    w = (2 * np.pi / len(e)) if eta_bin_width is None else eta_bin_width
    return np.abs(np.sin(e - eta_axis)) < np.sin(half_width + w / 2.0)
