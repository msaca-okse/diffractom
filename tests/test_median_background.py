"""utils.counting.median_background (2026-12-11, CPU only)."""
import numpy as np


def test_median_background_ignores_spots():
    from diffractom.utils.counting import median_background
    rng = np.random.default_rng(1)
    NO, My, NE, NR = 40, 3, 16, 2
    lam = np.full((My, NE, NR), 0.3)
    lam[:, :, 1] = 1.2
    b = rng.poisson(np.broadcast_to(lam, (NO, My, NE, NR))).astype(np.float32)
    b[5:7, 1, 4:6, 0] += 200.0                                  # a spot
    bg = median_background(b, rotation_bins=4, eta_bins=4)
    assert bg.shape == (My, NE, NR)
    assert abs(bg[..., 0].mean() - 0.3) < 0.06 and abs(bg[..., 1].mean() - 1.2) < 0.15
    assert bg[1, 4, 0] < 1.0                                    # the spot left out
    # rows: only the blocks whose angles are all in rows
    rows = np.ones(NO, bool)
    rows[:8] = False
    assert np.allclose(median_background(b, 4, 4, rows=rows), median_background(b[8:], 4, 4))
