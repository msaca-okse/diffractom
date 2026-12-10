"""evaluation.coarse_deviance (2026-12-11): the deviance in a common coarse space (CPU only)."""
import numpy as np


def test_coarse_deviance_matches_a_direct_sum():
    from diffractom.evaluation import coarse_deviance, poisson_deviance
    rng = np.random.default_rng(0)
    NO, My, NE, NR = 12, 6, 8, 3
    mu = rng.random((NO, My, NE, NR)).astype(np.float32) * 5
    g = np.array([0.5, 1.0, 2.0], np.float32)
    bg = np.float32(0.2)
    b = (rng.poisson((mu + bg) / g) * g).astype(np.float32)
    w = np.ones((NE, NR), np.float32)
    w[3, 1] = 0.0
    rows = np.ones(NO, bool)
    rows[4] = False
    # 1 x 1 x 1 blocks: poisson_deviance in photons (gain 1 on b / g, background folded in), weight-0 cells out
    f1 = coarse_deviance(b, mu, gain=g, weights=w, background=bg, rows=rows, per_point=False)
    ref = poisson_deviance(b / g, (mu + bg) / g, weights=w, rows=rows, eps_counts=1e-3)
    assert abs(f1 - ref) <= 1e-6 * ref
    # 2 x 1 x 2 blocks by hand
    f2 = coarse_deviance(b, mu, gain=g, weights=w, background=bg, rows=rows, rotation_bins=2, eta_bins=2,
                         per_point=False)
    d = (b / g).reshape(6, 2, My, 4, 2, NR).sum((1, 4)).astype(np.float64)
    m = ((mu + bg) / g).reshape(6, 2, My, 4, 2, NR).sum((1, 4)).astype(np.float64) + 1e-3
    valid = np.broadcast_to((w != 0).reshape(4, 2, NR).all(1), d.shape).copy()
    valid[2] = False                                            # angles 4, 5: angle 4 held out
    t = m - d + np.where(d > 0, d * np.log(np.where(d > 0, d, 1) / m), 0)
    assert abs(f2 - t[valid].sum()) <= 1e-6 * f2
