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


def _peak(x, fwhm=np.deg2rad(0.09), share=0.2):
    """Pseudo-Voigt, 1 at the center."""
    g = 0.5 * fwhm
    return (1 - share) * np.exp(-np.log(2) * (x / g) ** 2) + share / (1 + (x / g) ** 2)


def _background_case():
    """Geometry, ring table, mask, pixel angles, and the pixel factor (solid angle x polarization)."""
    from diffractom import RingTable
    from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    from pyFAI.detectors import Detector
    shape = (400, 420)
    ai = AzimuthalIntegrator(dist=0.2, poni1=0.5 * shape[0] * 100e-6, poni2=0.45 * shape[1] * 100e-6,
                             detector=Detector(pixel1=100e-6, pixel2=100e-6, max_shape=shape), wavelength=0.3e-10)
    centers = np.deg2rad([2.2, 3.1, 3.6, 4.7])
    rings = RingTable([dict(two_theta=t, lo=t - np.deg2rad(0.15), hi=t + np.deg2rad(0.15), hkl=[[1, 0, i]])
                       for i, t in enumerate(centers)])
    mask = np.zeros(shape, bool); mask[180:190] = True; mask[:, 300:306] = True
    tth = ai.center_array(shape, unit="2th_rad"); chi = ai.center_array(shape, unit="chi_rad")
    return ai, rings, mask, tth, chi, ai.solidAngleArray(shape) * ai.polarization(shape, factor=0.99)


def _binner(ai, rings, mask, **kw):
    from diffractom import RingBinner
    return RingBinner(ai, rings, 90, mask=mask, rotation_axis="up", rows="up", columns="right", **kw)


def test_background_straight_line_is_exact():
    """A background that is a straight line in two-theta (times the pixel factor) is recovered to rounding in every
    cell, next to masked bands and at the detector's edge too; the rings' own counts do not enter."""
    ai, rings, mask, tth, chi, fac = _background_case()
    line = fac * (3.0 - 20.0 * tth)
    inside = np.zeros(tth.shape, bool)
    for lo, hi in rings.windows:
        inside |= (tth >= lo) & (tth < hi)
    b = _binner(ai, rings, mask, side_windows=rings.side_windows(margin=0.02 * np.pi / 180))
    d, bg = b(np.stack([line, line + 50.0 * inside]), background=True, dtype=np.float64)
    live = b.coverage > 0
    assert np.allclose(bg[0][live], d[0][live], rtol=2e-3)                   # pixel centers: the cell mean of the line
    assert np.array_equal(bg[0], bg[1])
    raw, bgraw = b(line, background=True, raw=True, dtype=np.float64)
    assert np.allclose(bgraw * b.gain, bg[0]) and np.allclose(raw * b.gain, d[0])
    assert np.array_equal(b(line), b(line, background=True)[0])              # the data do not depend on the option
    plain = _binner(ai, rings, mask)
    assert np.array_equal(plain(line), b(line))
    with pytest.raises(ValueError, match="side_windows"):
        plain(line, background=True)
    with pytest.raises(ValueError, match="expected"):
        _binner(ai, rings, mask, side_windows=rings.side_windows()[:2])


def test_background_powder_equals_grains():
    """The same intensity as a powder and as a few strong spots on the same background: the same background, with and
    without noise (a median over the rotation, which relies on the gaps between spots, is far off for the powder)."""
    from diffractom.utils.counting import median_background
    ai, rings, mask, tth, chi, fac = _background_case()
    nf = 40
    back = fac * (0.5 * np.exp(-tth / np.deg2rad(4.0)))
    peaks = fac * sum(_peak(tth - t) for t in rings.two_theta)
    sector = np.clip(((chi + np.pi) / (2 * np.pi) * nf).astype(int), 0, nf - 1)
    order = np.random.default_rng(1).permutation(nf)
    grains = np.stack([back + nf * peaks * (sector == order[f]) for f in range(nf)])      # one 9 deg arc per frame
    powder = np.repeat((back + peaks)[None], nf, 0)
    assert np.allclose(grains.mean(0), powder[0])
    b = _binner(ai, rings, mask, side_windows=rings.side_windows(profile=ai.integrate1d(
        powder[0], 2000, unit="2th_rad", mask=mask, polarization_factor=0.99)))
    truth = b(np.where(mask, 0, back), dtype=np.float64)
    ok = b.weights > 0
    bp, bg = (b(v, background=True, dtype=np.float64)[1] for v in (powder, grains))
    assert np.allclose(bp.mean(0), bg.mean(0), rtol=1e-9)                                  # linear in the counts
    assert np.all(np.abs(bp[0][ok] / truth[ok] - 1) < 0.10)                                # what the peak tails add
    rng = np.random.default_rng(2)
    res = {}
    for name, v in (("powder", powder), ("grains", grains)):
        d, g = b(rng.poisson(v), background=True, dtype=np.float64)
        res[name] = g.mean(0)[ok].sum() / truth[ok].sum() - 1
        med = median_background(d[:, None], 5, 2)[0]
        if name == "powder":
            assert med[ok].sum() / truth[ok].sum() > 1.5
    assert abs(res["powder"]) < 0.05 and abs(res["grains"]) < 0.05 and abs(res["powder"] - res["grains"]) < 0.03


def test_side_windows_choice():
    from diffractom import RingTable
    d = np.deg2rad
    ring = lambda t, h, i: dict(two_theta=d(t), lo=d(t - h), hi=d(t + h), hkl=[[i, 0, 0]])
    rt = RingTable([ring(5.0, 0.05, 1), ring(5.3, 0.05, 2), ring(8.0, 0.05, 3)])
    sw = rt.side_windows()                                                   # from the table alone: nearest free place
    off = np.rad2deg(sw - rt.two_theta[:, None, None])
    assert np.allclose(off[2], [[-0.2, -0.15], [0.15, 0.2]])                 # one window width from the edge, half as wide
    for lo, hi in rt.windows:                                                # none of them touches a ring's window
        assert np.all((sw[..., 1] <= lo + 1e-12) | (sw[..., 0] >= hi - 1e-12))
    t = np.linspace(d(4), d(9), 20001)
    y = 1.0 - 0.02 * np.rad2deg(t) + 5 * sum(_peak(t - c, d(0.04)) for c in rt.two_theta) + 3 * _peak(t - d(8.17), d(0.04))
    pw = np.rad2deg(rt.side_windows(profile=(t, y)))
    assert pw[2, 1, 0] > 8.2 or pw[2, 1, 1] < 8.13                           # clear of the foreign peak at 8.17 deg
    assert np.all(np.diff(pw, axis=2) > 0) and np.all(pw[:, 0, 1] < np.rad2deg(rt.windows[:, 0]) + 1e-9)
    assert np.all(pw[:, 1, 0] > np.rad2deg(rt.windows[:, 1]) - 1e-9)
    av = np.rad2deg(rt.side_windows(avoid=np.deg2rad([[8.1, 8.4]])))
    assert av[2, 1, 0] >= 8.4 - 1e-9
    one = rt.select([2]).side_windows(avoid=np.deg2rad([[8.0, 20.0]]))       # nothing free above: the lower side only
    assert np.isnan(one[0, 1]).all() and np.isfinite(one[0, 0]).all()
    with pytest.raises(ValueError, match="no free side window"):
        rt.side_windows(avoid=np.deg2rad([[0.0, 20.0]]))
    with pytest.raises(ValueError, match="increase"):
        rt.side_windows(profile=(t[::-1], y))
