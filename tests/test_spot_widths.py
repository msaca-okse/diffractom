"""utils.counting.spot_widths: the median spot FWHM in rotation and eta from ring data, and the suggested bins."""
import numpy as np


def _spots(fr=3.0, fe=2.0, seed=0):
    rng = np.random.default_rng(seed)
    No, My, NE, NR = 360, 9, 240, 2
    o, e = np.arange(No)[:, None], np.arange(NE)[None, :]
    lam = np.full((No, My, NE, NR), 0.5)
    sr, se = fr / 2.3548, fe / 2.3548
    for _ in range(400):
        a, y, k, r = rng.integers(No), rng.integers(My), rng.integers(NE), rng.integers(NR)
        de = (e - k + NE // 2) % NE - NE // 2            # periodic in eta
        lam[:, y, :, r] += 200.0 * np.exp(-0.5 * ((o - a) / sr) ** 2 - 0.5 * (de / se) ** 2)
    return rng.poisson(lam).astype(np.float32)


def test_spot_widths_recovers_fwhm():
    from diffractom.utils.counting import spot_widths
    b = _spots()
    s = spot_widths(b, rotation_step=0.25, eta_step=0.5, translations=9)
    assert abs(s["fwhm_rotation"] - 0.75) < 0.12 * 0.75          # 3 steps of 0.25
    assert abs(s["fwhm_eta"] - 1.0) < 0.12 * 1.0                 # 2 steps of 0.5
    assert s["rotation_binning"] == 6 and s["eta_binning"] == 4
    assert all(p["n_rotation"] > 50 for p in s["per_ring"])


def test_spot_widths_sparse_counts():
    from diffractom.optimization.sparse_counts import SparseCounts
    from diffractom.utils.counting import spot_widths
    b = _spots(seed=1)
    a = spot_widths(b, 0.25, 0.5, translations=4)
    c = spot_widths(SparseCounts.from_dense(b), 0.25, 0.5, translations=4)
    assert a["fwhm_rotation"] == c["fwhm_rotation"] and a["fwhm_eta"] == c["fwhm_eta"]
