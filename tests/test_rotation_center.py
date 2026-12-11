"""utils.rotation_center.rotation_center_friedel: the axis of a 360-degree scan from Friedel symmetry, also for a
half scan (translations on one side of the axis)."""
import numpy as np
import pytest


def _sino(c, y, rot, seed=0, n=60):
    rng = np.random.default_rng(seed)
    p = rng.uniform(-30, 30, (n, 2))
    amp = rng.uniform(1, 5, (n, 2))
    ph = rng.uniform(0, np.pi, (n, 2))
    S = np.zeros((len(rot), len(y), 2))
    for g in range(n):
        proj = c + p[g, 0] * np.cos(rot) + p[g, 1] * np.sin(rot)              # (N_Omega,)
        for r in range(2):
            a = amp[g, r] * (1.2 + np.cos(2 * rot + ph[g, r]))                  # period pi (Friedel)
            S[:, :, r] += a[:, None] * np.exp(-0.5 * ((y[None, :] - proj[:, None]) / 1.5) ** 2)
    return S


@pytest.mark.parametrize("y0, y1", [(-45.0, 45.0), (-45.0, 6.0)])
def test_center_full_and_half_scan(y0, y1):
    from diffractom.utils.rotation_center import rotation_center_friedel
    rot = np.deg2rad(np.arange(0.25, 362, 0.5))
    y = np.arange(y0, y1 + 1e-9, 1.0)
    c = -0.37
    S = _sino(c, y, rot)
    out = rotation_center_friedel(S, rot, y, candidates=np.arange(-3, 3.001, 0.1))
    assert abs(out["center"] - c) < 0.05
    assert out["pairs"].max() > 0


def test_center_rejects_short_scan():
    from diffractom.utils.rotation_center import rotation_center_friedel
    rot = np.deg2rad(np.arange(0.25, 170, 0.5))
    y = np.arange(-10, 10.1, 1.0)
    with pytest.raises(ValueError):
        rotation_center_friedel(np.ones((len(rot), len(y))), rot, y)
