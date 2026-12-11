"""utils.detector_corrections: coverage, polarization x solid angle per (eta, ring) cell, Lorentz band."""
import numpy as np


def test_cell_corrections_match_reference():
    from diffractom.utils.detector_corrections import cell_corrections
    rng = np.random.default_rng(1)
    n = 200000
    tth = rng.uniform(0.02, 0.2, n); eta = rng.uniform(-np.pi, np.pi, n)
    live = rng.random(n) > 0.1; cosn = rng.uniform(0.9, 1.0, n)
    edges = np.array([[0.05, 0.06], [0.1, 0.12], [0.15, 0.151]])
    n_eta, f = 36, 0.99
    cov, npix, fac = cell_corrections(tth, eta, edges, n_eta, live=live, cos_normal=cosn, eta_polarization=np.pi / 2,
                                      polarization_degree=f)
    # reference: the ID11 open-data loader's formula (ImageD11 eta, horizontal polarization at eta 90 deg)
    s2, se = np.sin(tth) ** 2, np.sin(eta) ** 2
    P = (f * (1 - s2 * se) + (1 - f) * (1 - s2 * (1 - se))) * cosn ** 3
    eb = np.clip(np.floor((np.degrees(eta) + 180) / 360 * n_eta).astype(int), 0, n_eta - 1)
    for k, (lo, hi) in enumerate(edges):
        r = (tth >= lo) & (tth < hi)
        for e in (0, 9, 20):
            c = r & (eb == e)
            assert npix[e, k] == c.sum()
            if c.sum():
                assert np.isclose(cov[e, k], (c & live).sum() / c.sum())
                assert np.isclose(fac[e, k], P[c & live].mean())


def test_lorentz_band():
    from diffractom.utils.detector_corrections import lorentz_band
    n = 360
    eta = np.deg2rad(-180 + (np.arange(n) + 0.5))
    m = lorentz_band(eta, 0.0, np.deg2rad(5.0))
    ref = np.abs(np.sin(eta)) < np.sin(np.deg2rad(5.0 + 0.5))
    assert np.array_equal(m, ref)
