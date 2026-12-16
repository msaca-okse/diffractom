"""RingTable and RingBinner (CPU only): the binned counts equal a pixel-by-pixel reference, the gain is the live
fraction x mean pixel factor, the cfg keys are geometry_from_pyfai's, and ring tables merge, select and round-trip."""
import numpy as np
import pytest

pyFAI = pytest.importorskip("pyFAI")


def _material():
    from diffractom import Material
    return Material.from_lattice_parameters(a=4.05, b=4.05, c=4.05, alpha=90, beta=90, gamma=90, crystal_system="cubic",
                                            wavelength_A=0.3, hkl_list=np.array([[1, 1, 1], [2, 0, 0], [2, 2, 0],
                                                                                 [3, 1, 1], [2, 2, 2]]))


def _ai(shape=(180, 200)):
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    from pyFAI.detectors import Detector
    det = Detector(pixel1=150e-6, pixel2=150e-6, max_shape=shape)
    return AzimuthalIntegrator(dist=0.12, poni1=0.4 * shape[0] * 150e-6, poni2=0.55 * shape[1] * 150e-6, rot1=0.02,
                               rot2=-0.01, detector=det, wavelength=0.3e-10)


def _table(mat, hw=np.deg2rad(0.25)):
    from diffractom import RingTable
    return RingTable.from_material(mat, half_width=hw)


def test_counts_match_pixel_reference():
    from diffractom import RingBinner
    ai, mat = _ai(), _material()
    rings = _table(mat)
    shape = ai.detector.shape
    mask = np.zeros(shape, bool); mask[40:60, 20:140] = True; mask[:, 100:103] = True
    b = RingBinner(ai, rings, 36, mask=mask, rotation_axis="up", rows="up", columns="right")
    rng = np.random.default_rng(0)
    frames = rng.poisson(3.0, (5,) + shape).astype(np.uint32)
    got = b(frames, chunk=2, raw=True)
    assert np.allclose(b(frames, chunk=3), got * b.gain, rtol=1e-6)            # default: counts x gain
    tth = ai.center_array(shape, unit="2th_rad"); chi = ai.center_array(shape, unit="chi_rad")
    ref = np.zeros((5, 36, len(rings)))
    for (i, j) in zip(*np.nonzero(~mask)):
        for k, (lo, hi) in enumerate(rings.windows):
            if lo <= tth[i, j] < hi:
                e = min(int(np.floor((chi[i, j] + np.pi) / (2 * np.pi) * 36)), 35)
                ref[:, e, k] += frames[:, i, j]
    assert np.array_equal(got, ref.astype(np.float32))
    assert np.array_equal(b(frames[3], raw=True), got[3])                    # one frame
    assert got.sum() == ref.sum() > 0


def test_gain_coverage_and_weights():
    from diffractom import RingBinner
    ai, mat = _ai(), _material()
    rings = _table(mat)
    shape = ai.detector.shape
    mask = np.zeros(shape, bool); mask[:, :60] = True
    b = RingBinner(ai, rings, 24, mask=mask, rotation_axis="up", rows="up", columns="right")
    tth = ai.center_array(shape, unit="2th_rad").ravel(); chi = ai.center_array(shape, unit="chi_rad").ravel()
    f = (ai.solidAngleArray(shape) * ai.polarization(shape, factor=0.99)).ravel()
    for k, (lo, hi) in enumerate(rings.windows):
        e = np.clip(np.floor((chi + np.pi) / (2 * np.pi) * 24).astype(int), 0, 23)
        for ee in range(24):
            sel = (tth >= lo) & (tth < hi) & (e == ee)
            liv = sel & ~mask.ravel()
            assert b.n_pixels[ee, k] == sel.sum()
            if liv.sum():
                cov = liv.sum() / sel.sum()
                assert np.isclose(b.gain[ee, k], 1.0 / (cov * f[liv].mean()), rtol=1e-6)
                assert b.weights[ee, k] == float(cov >= 0.9)
            else:
                assert b.weights[ee, k] == 0 and b.gain[ee, k] == 1
    nb = RingBinner(ai, rings, 24, mask=mask, rotation_axis="up", rows="up", columns="right", solid_angle=False,
                    polarization_factor=None)
    live = nb.coverage > 0
    assert np.allclose(nb.gain[live], 1.0 / nb.coverage[live])               # no response factors: 1 / live fraction


def test_cfg_is_geometry_from_pyfai():
    from diffractom import RingBinner, geometry_from_pyfai
    ai, mat = _ai(), _material()
    for rows, sign in (("down", 1), ("up", -1)):
        b = RingBinner(ai, _table(mat), 72, rotation_axis="up", rows=rows, columns="right")
        g = geometry_from_pyfai(ai, "up", rows=rows, columns="right")
        assert b.cfg["eta_sign"] == g["eta_sign"] == sign and b.cfg["eta_0_direction"] == g["eta_0_direction"]
        assert np.array_equal(b.cfg["eta_angles"], b.chi) and np.isclose(b.cfg["wavelength"], 0.3)
    assert np.allclose(np.diff(b.chi), 2 * np.pi / 72) and np.isclose(b.chi[0], -np.pi + np.pi / 72)
    with pytest.raises(TypeError, match="rows="):
        RingBinner(ai, _table(mat), 72, rotation_axis="up")
    with pytest.warns(DeprecationWarning, match="rows='up'"):                # 0.5.0's origin: the same directions
        o = RingBinner(ai, _table(mat), 72, rotation_axis="up", origin="bottom left")
    assert "eta_sign" not in o.cfg and np.array_equal(o.cfg["eta_angles"], -b.chi)


def test_ring_table_merge_select_roundtrip(tmp_path):
    from diffractom import RingTable
    mat = _material()
    tt = np.sort(np.asarray(mat.reflections["two_theta"]))
    gap = np.min(np.diff(tt))
    narrow = RingTable.from_material(mat, half_width=0.4 * gap)
    assert len(narrow) == len(tt)
    wide = RingTable.from_material(mat, half_width=0.6 * gap)                  # the closest pair shares a window
    assert len(wide) == len(tt) - 1 and max(len(r["hkl"]) for r in wide) == 2
    assert all(r["lo"] <= min(r["members_two_theta"]) and max(r["members_two_theta"]) <= r["hi"] for r in wide)
    groups = wide.operator_rings(mat)
    assert sorted(i for g, _ in groups for i in g) == list(range(len(tt)))
    sub = narrow.select([0, 2]); assert len(sub) == 2 and sub[1]["hkl"] == narrow[2]["hkl"]
    assert len(narrow.drop([0])) == len(narrow) - 1
    narrow.save(tmp_path / "t.json")
    back = RingTable.load(tmp_path / "t.json")
    assert np.allclose(back.windows, narrow.windows) and [r["hkl"] for r in back] == [r["hkl"] for r in narrow]
    import json                                                              # the ID11 scripts' degree format
    json.dump({"rings": [dict(tth=float(np.rad2deg(r["two_theta"])), lo=float(np.rad2deg(r["lo"])),
                              hi=float(np.rad2deg(r["hi"])), hkl=r["hkl"]) for r in narrow]}, open(tmp_path / "d.json", "w"))
    assert np.allclose(RingTable.load(tmp_path / "d.json").windows, narrow.windows)
    with pytest.raises(ValueError, match="overlap"):
        RingTable([dict(two_theta=0.1, lo=0.09, hi=0.11, hkl=[[1, 1, 1]]), dict(two_theta=0.105, lo=0.1, hi=0.12,
                                                                                hkl=[[2, 0, 0]])])


def test_shape_checks():
    from diffractom import RingBinner
    ai, mat = _ai(), _material()
    b = RingBinner(ai, _table(mat), 12, rotation_axis="up", rows="up", columns="right")
    with pytest.raises(ValueError, match="shape"):
        b(np.zeros((2, 10, 10)))
    with pytest.raises(ValueError, match="mask"):
        RingBinner(ai, _table(mat), 12, rotation_axis="up", rows="up", columns="right", mask=np.zeros((5, 5), bool))
