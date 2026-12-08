"""reconstruct_odf(rotation_binning=...): the bulk ODF on coarser rotation bins (odf_basis.bin_rotations)."""
import numpy as np
import pytest

CFG = {"Nx": 8, "Ny": 8, "translations": np.arange(9), "rotation_angles": np.deg2rad((np.arange(12) + 0.5) * 15),
       "rotation_motion": "continuous", "eta_angles": np.deg2rad((np.arange(12) + 0.5) * 30),
       "eta_0_direction": [0, -1, 0], "wavelength": 0.35}


def test_bin_rotations_continuous_step_and_partial_bin():
    from diffractom.odf_basis import bin_rotations
    from diffractom.operators._cfg import resolve_cfg
    data = np.random.default_rng(0).random((12, 2, 3)).astype(np.float32)
    # 12 bins of 15 deg, k 5: two bins of 75 deg and a partial last bin (2 bins, 30 deg)
    cfg, d, n = bin_rotations(CFG, data, 5)
    np.testing.assert_array_equal(n, [5, 5, 2])
    np.testing.assert_allclose(np.rad2deg(cfg["rotation_angles"]), [37.5, 112.5, 165.0])
    np.testing.assert_allclose(np.rad2deg(cfg["rotation_bin_width"]), [75.0, 75.0, 30.0])
    np.testing.assert_allclose(d, [data[:5].mean(0), data[5:10].mean(0), data[10:].mean(0)], rtol=1e-6)
    assert d.dtype == np.float32 and cfg["Nx"] == 8 and CFG["rotation_motion"] == "continuous"
    # k 4: equal contiguous bins, the resolved scan is the range [0, 180] deg in 3 bins
    scan = resolve_cfg(bin_rotations(CFG, data, 4)[0])
    np.testing.assert_allclose(np.rad2deg(scan.angle_range), [0.0, 180.0])
    np.testing.assert_allclose(np.rad2deg(scan.angles), [30.0, 90.0, 150.0])
    # a decreasing step scan: each frame counts as one step of rotation
    step = {**CFG, "rotation_angles": np.deg2rad(180.0 - 15.0 * np.arange(12)), "rotation_motion": "step"}
    cfg, d, n = bin_rotations(step, data, 4)
    assert cfg["rotation_motion"] == "continuous"
    np.testing.assert_allclose(np.rad2deg(cfg["rotation_angles"]), [157.5, 97.5, 37.5])
    np.testing.assert_allclose(np.rad2deg(cfg["rotation_bin_width"]), [60.0, 60.0, 60.0])
    # k 1: unchanged
    cfg, d, n = bin_rotations(CFG, data, 1)
    assert cfg == CFG and np.array_equal(d, data) and np.array_equal(n, np.ones(12))
    with pytest.raises(ValueError):
        bin_rotations(CFG, data, 13)


def test_smallest_fitting_k():
    from diffractom.odf_basis import _smallest_fitting_k
    for first, k_max, expected in [(1, 13, 1), (7, 13, 7), (2, 13, 2), (13, 13, 13), (20, 13, 13), (5, 1, 1)]:
        calls = []
        k = _smallest_fitting_k(lambda k: calls.append(k) or k >= first, k_max)
        assert k == expected, (first, k_max, k)
        assert len(calls) <= 2 * int(np.log2(k_max)) + 2


CFG72 = {**CFG, "rotation_angles": np.deg2rad((np.arange(72) + 0.5) * 2.5),
         "eta_angles": np.deg2rad((np.arange(36) + 0.5) * 10)}


def _problem():
    from conftest import cl_context
    from diffractom import Material, OrientationSet, SinglePhaseForwardOperator
    ctx, queue = cl_context()
    mat = Material.from_lattice_parameters(a=4.05, b=4.05, c=4.05, alpha=90, beta=90, gamma=90,
                                           crystal_system="cubic", wavelength_A=0.35,
                                           hkl_list=np.array([[1, 1, 1], [2, 0, 0]]))
    grid = OrientationSet.random_fundamental_zone(4, "cubic", np.deg2rad(6.0), seed=1)
    op = SinglePhaseForwardOperator(CFG72, mat, grid, pf_mode="dense", ctx=ctx, queue=queue)
    b = op.direct(np.random.default_rng(3).random(op.coeff_shape).astype(np.float32))
    op.free_memory()
    w = np.ascontiguousarray(np.broadcast_to(np.array([1.0, 0.5], np.float32), b.shape[2:]))
    kw = dict(spacing=np.deg2rad(20.0), levels=2, niter=15, niter_first=10, normalized=True, verbose=0,
              ctx=ctx, queue=queue)
    return mat, b, w, kw


def _same(a, c):
    assert len(a) == len(c)
    for la, lc in zip(a, c):
        np.testing.assert_array_equal(la.q, lc.q)
        np.testing.assert_array_equal(la.w, lc.w)
        assert la.residual == lc.residual


def test_reconstruct_odf_rotation_binning():
    """rotation_binning=1 gives the levels of the default; an int k the levels of the binned bulk data with the binned
    cfg (here with a partial last bin); a custom fit sees the counts; "auto" picks k per level within 10 degrees."""
    pytest.importorskip("orix")
    from diffractom.odf_basis import bin_rotations, bulk_data, reconstruct_odf
    mat, b, w, kw = _problem()
    ref = reconstruct_odf(CFG72, mat, b, weights=w, **kw)
    assert all(lv.rotation_binning == 1 for lv in ref)
    _same(ref, reconstruct_odf(CFG72, mat, b, weights=w, rotation_binning=1, **kw))
    binned = reconstruct_odf(CFG72, mat, b, weights=w, rotation_binning=5, **kw)
    assert [lv.rotation_binning for lv in binned] == [5, 5]
    cfg5, b5, n5 = bin_rotations(CFG72, bulk_data(b), 5, mat)
    assert list(n5) == [5] * 14 + [2]
    _same(binned, reconstruct_odf(cfg5, mat, b5, weights=w, **kw))
    seen = []

    def fit(op, bb, ww, niter):
        seen.append((op.N_Omega, bb.shape[0], list(op.rotation_bin_counts)))
        return np.ones(op.coeff_shape, np.float32)

    reconstruct_odf(CFG72, mat, b, weights=w, rotation_binning=5, fit=fit, **{**kw, "levels": 1})
    assert seen == [(15, 15, [5] * 14 + [2])]
    auto = reconstruct_odf(CFG72, mat, b, weights=w, rotation_binning="auto", **kw)
    assert all(1 <= lv.rotation_binning <= 4 for lv in auto)          # 2.5 deg bins: at most 4 per 10 deg
    for bad in (0, 73, 2.5, "fine"):
        with pytest.raises(ValueError):
            reconstruct_odf(CFG72, mat, b, weights=w, rotation_binning=bad, **kw)


def test_rotation_binning_changes_between_levels(monkeypatch):
    """"auto" may pick another k at every level: each level bins the full data (here k 2, then 3)."""
    pytest.importorskip("orix")
    from diffractom import odf_basis
    mat, b, w, kw = _problem()
    picks = iter([2, 3])
    monkeypatch.setattr(odf_basis, "_auto_rotation_binning", lambda *a, **k: (next(picks), kw["ctx"], kw["queue"]))
    levels = odf_basis.reconstruct_odf(CFG72, mat, b, weights=w, rotation_binning="auto", **kw)
    assert [lv.rotation_binning for lv in levels] == [2, 3]
    ref = odf_basis.reconstruct_odf(CFG72, mat, b, weights=w, rotation_binning=2, **kw)
    _same(levels[:1], ref[:1])


def test_auto_rotation_binning_budget():
    """The auto search: k 1 when the PF fits the budget, the coarsest allowed (10 deg: k 4) when nothing does."""
    pytest.importorskip("orix")
    from diffractom.odf_basis import (_auto_rotation_binning, bin_rotations, bulk_data,
                                      uniform_fundamental_zone)
    mat, b, w, kw = _problem()
    bb = bulk_data(b)
    q = uniform_fundamental_zone(np.deg2rad(20.0), mat)
    args = (lambda k: bin_rotations(CFG72, bb, k, mat), mat, q, np.deg2rad(2.0), 4.0, kw["ctx"], kw["queue"])
    assert _auto_rotation_binning(*args, budget_gb=1e3)[0] == 1
    assert _auto_rotation_binning(*args, budget_gb=0.0)[0] == 4
