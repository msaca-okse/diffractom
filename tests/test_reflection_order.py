"""Reflection order is deterministic: families with the same d-spacing that are not symmetry-equivalent (hkl / khl of a
6/m phase) are ordered by hkl, not by float noise (which differs between CPUs); reflection_index finds a family by any
member."""
import numpy as np

from diffractom.crystallography.material import Material, _order_reflections


def _hex_6m():
    m = Material.from_sites([("Ca", 0.3333, 0.6667, 0.0010), ("P", 0.3987, 0.3685, 0.25), ("O", 0.3272, 0.4847, 0.25)],
                            a=9.6, c=6.8, alpha=90, beta=90, gamma=120, space_group=176, wavelength_A=0.35, q_min=0.5, q_max=4.0)
    return m


def test_ties_ordered_by_hkl():
    m = _hex_6m()
    h = m.reflections["hkl"]
    tt = m.reflections["two_theta"]
    tol = 1e-9 * tt.max()
    ties = 0
    for i in range(len(tt) - 1):
        if tt[i + 1] - tt[i] <= tol:
            ties += 1
            assert tuple(h[i]) < tuple(h[i + 1])
    assert ties > 0                                    # 6/m has hkl / khl pairs with equal 2θ


def test_order_ignores_float_noise():
    rng = np.random.default_rng(0)
    key = np.repeat(np.arange(10.0), 3)
    hkl = rng.integers(-5, 6, (30, 3))
    a = _order_reflections(key, hkl)
    for _ in range(5):
        b = _order_reflections(key * (1 + rng.uniform(-1e-14, 1e-14, key.size)), hkl)
        assert np.array_equal(a, b)


def test_reflection_index():
    m = _hex_6m()
    h = m.reflections["hkl"]
    assert m.reflection_index(h[5]) == 5
    assert np.array_equal(m.reflection_index(h[[3, 1, 7]]), [3, 1, 7])
    k = m.reflection_index(-h[4])                     # Friedel mate (Laue symmetry)
    assert k == 4
