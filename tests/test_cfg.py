"""The cfg keys (diffractom.operators._cfg): the new keys give the operator of the equivalent old keys (bit for bit for
equally spaced bins), step scans and unequal bins, the rotation axis position, and the helpers geometry_from_pyfai
and rotation_angles_from_frames."""
import warnings

import numpy as np
import pytest

OLD = {"Nx": 12, "Ny": 12, "My": 13, "N_Omega": 24, "angle_range": [0, 360], "cor_offset": 0.5, "N_eta": 36,
       "eta_angle_range": [0, 360], "energy": 12.398 / 0.35, "k_direction_0": [0, 0, 1], "p_direction_0": [1, 0, 0],
       "detector_direction_origin": [0, -1, 0], "detector_direction_positive_90": [0, 0, -1]}
NEW = {"Nx": 12, "Ny": 12, "translations": np.arange(13) * 0.01, "rotation_axis_position": 0.055,
       "rotation_angles": np.deg2rad((np.arange(24) + 0.5) * 15), "rotation_motion": "continuous",
       "eta_angles": np.deg2rad((np.arange(36) + 0.5) * 10), "eta_0_direction": [0, -1, 0],
       "energy": 12.398 / 0.35}


def _context():
    from conftest import cl_context
    return cl_context()


def _operator(cfg, ctx, queue, quadrature="auto", K=8):
    from diffractom import Material, OrientationSet, SinglePhaseForwardOperator
    mat = Material.from_lattice_parameters(a=4.05, b=4.05, c=4.05, alpha=90, beta=90, gamma=90, crystal_system="cubic",
                                           wavelength_A=0.35, hkl_list=np.array([[1, 1, 1], [2, 0, 0]]))
    np.random.seed(2)
    grid = OrientationSet.random_fundamental_zone(K, "cubic", np.deg2rad(5.0))
    return SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, normalized=True, pf_mode="dense",
                                      projector="native", quadrature=quadrature, ctx=ctx, queue=queue)


def test_old_keys_resolve_like_new():
    from diffractom.operators._cfg import resolve_cfg
    with pytest.warns(DeprecationWarning, match="angle_range -> rotation_angles"):
        a = resolve_cfg(OLD)
    b = resolve_cfg(NEW)
    for f in ("angles", "rotation_widths", "angle_range", "eta_angles", "eta_angle_range", "eta_0_direction",
              "eta_90_direction"):                      # old keys in degrees, new in radians: equal to rounding
        assert np.allclose(getattr(a, f), getattr(b, f), rtol=0, atol=1e-12), f
    assert (a.My, a.N_Omega, a.N_eta, a.voxel_size, a.wavelength) == (b.My, b.N_Omega, b.N_eta, b.voxel_size,
                                                                      b.wavelength)
    assert b.cor_offset == pytest.approx(a.cor_offset, abs=1e-12)
    # a decreasing scan (the other sense of rotation)
    c = resolve_cfg({**NEW, "rotation_angles": NEW["rotation_angles"][::-1]})
    with pytest.warns(DeprecationWarning):
        d = resolve_cfg({**OLD, "angle_range": [360, 0]})
    assert np.allclose(c.angles, d.angles, rtol=0, atol=1e-12)
    assert np.allclose(c.angle_range, d.angle_range, rtol=0, atol=1e-12)


def test_degrees_raise():
    """Angles in degrees (diffractom <= 0.3) are caught: |angle| > 4 pi raises; the message names np.deg2rad."""
    from diffractom.operators._cfg import resolve_cfg
    for key, val in (("rotation_angles", (np.arange(24) + 0.5) * 15), ("eta_angles", (np.arange(36) + 0.5) * 10),
                     ("rotation_bin_width", 15.0)):
        with pytest.raises(ValueError, match="looks like degrees"):
            resolve_cfg({**NEW, key: val})


def test_upgrade_cfg_gives_radians():
    from diffractom import upgrade_cfg
    from diffractom.operators._cfg import resolve_cfg
    u = upgrade_cfg(OLD)
    assert np.allclose(u["rotation_angles"], NEW["rotation_angles"]) and np.allclose(u["eta_angles"], NEW["eta_angles"])
    with pytest.warns(DeprecationWarning):
        a = resolve_cfg(OLD)
    b = resolve_cfg(u)
    assert np.allclose(a.angles, b.angles, rtol=0, atol=1e-12)


def test_cfg_errors():
    from diffractom.operators._cfg import resolve_cfg
    bad = [({**NEW, "rotation_angles": np.deg2rad([0, 10, 30])}, "equally spaced"),
           ({**NEW, "My": 13}, "mixes"),
           ({**NEW, "rotation_angle": [0]}, "unknown cfg key"),
           ({k: v for k, v in NEW.items() if k != "rotation_motion"}, "rotation_motion"),
           ({**NEW, "rotation_motion": "step", "rotation_bin_width": np.deg2rad(1.0)}, "continuous"),
           ({**NEW, "eta_0_direction": [1, 0, 0]}, "perpendicular to the beam"),
           ({**NEW, "eta_90_direction": [0, 0, -1]}, "right-handed about beam_direction"),
           ({**NEW, "wavelength": 0.35}, "exactly one"),
           ({**NEW, "translations": [0, 1, 3]}, "equally spaced")]
    for cfg, msg in bad:
        with pytest.raises((ValueError, KeyError), match=msg):
            resolve_cfg(cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        with pytest.raises(ValueError, match="rotation axis"):
            resolve_cfg({**OLD, "k_direction_0": [0, 1, 0]})
    # a cfg with the old keys ignores unknown ones (as diffractom <= 0.3 did) and names them in the warning
    with pytest.warns(DeprecationWarning, match="ignored: N_theta"):
        assert resolve_cfg({**OLD, "N_theta": 4}).N_Omega == 24


def test_cfg_keys_as_overrides():
    """Every cfg key can be given as a keyword argument of the operator instead, by the same name."""
    from diffractom.operators._cfg import CFG_KEYS, merge_cfg, resolve_cfg
    full = {**NEW, "voxel_size": 0.005, "N_Omega_subdivisions": 1, "N_eta_subdivisions": 1,
            "beam_direction": [1, 0, 0], "rotation_axis": [0, 0, 1]}
    assert set(full) | {"wavelength", "rotation_bin_width"} == set(CFG_KEYS)
    for key in full:
        rest = {k: v for k, v in full.items() if k != key}
        a, b = resolve_cfg(merge_cfg(rest, {key: full[key]}, "op")), resolve_cfg(full)
        for f in ("Nx", "Ny", "My", "angles", "rotation_widths", "eta_angles", "cor_offset", "voxel_size",
                  "wavelength", "eta_0_direction"):
            assert np.array_equal(getattr(a, f), getattr(b, f)), (key, f)
    with pytest.raises(TypeError, match="unknown argument"):
        merge_cfg(NEW, {"rotation_angle": [0.0]}, "op")
    with pytest.raises(ValueError, match="mixes"):
        resolve_cfg(merge_cfg(NEW, {"N_Omega": 24}, "op"))


def test_translations_units():
    """Lengths in the unit of translations: voxel size and axis position become translation steps."""
    from diffractom.operators._cfg import resolve_cfg
    s = resolve_cfg({**NEW, "translations": 2.0 - np.arange(13) * 0.5, "voxel_size": 0.25,
                     "rotation_axis_position": 0.5})
    assert s.voxel_size == 0.5                                  # 0.25 / |step|
    assert s.cor_offset == pytest.approx(6 - 3)                 # the axis at index 3 (2.0 - 3 * 0.5 = 0.5)
    assert resolve_cfg({k: v for k, v in NEW.items() if k != "rotation_axis_position"}).cor_offset == 0.0


def test_step_and_unequal_bins():
    from diffractom.operators._cfg import resolve_cfg
    s = resolve_cfg({**NEW, "rotation_motion": "step", "rotation_angles": np.deg2rad([0, 10, 30, 31])})
    assert s.angle_range is None and np.all(s.rotation_widths == 0)
    assert np.allclose(np.degrees(s.angles), [0, 10, 30, 31])
    u = resolve_cfg({**NEW, "rotation_angles": np.deg2rad([0, 10, 30, 31]), "rotation_bin_width": np.deg2rad([2, 2, 1, 1])})
    assert u.angle_range is None and np.allclose(np.degrees(u.rotation_widths), [2, 2, 1, 1])


def test_operator_old_and_new_keys_identical():
    """The operator from the old keys (degrees) and from the new ones (radians): the same nodes and data to
    rounding."""
    ctx, q = _context()
    with pytest.warns(DeprecationWarning):
        a = _operator(dict(OLD), ctx, q)
    b = _operator(dict(NEW), ctx, q)
    assert np.allclose(a.angles_subdivided, b.angles_subdivided, rtol=0, atol=1e-12)    # degrees vs radians
    assert np.allclose(a.eta_angles_subdivided, b.eta_angles_subdivided, rtol=0, atol=1e-12)
    x = np.random.default_rng(0).random(a.coeff_shape).astype(np.float32)
    ya, yb = a.direct(x), b.direct(x)
    assert np.abs(ya - yb).max() <= 1e-6 * np.abs(ya).max()     # cor_offset 0.5 vs 0.5000000000000004
    assert a.cfg is not OLD and "angle_range" in a.cfg           # op.cfg: the caller's keys


def test_rotation_axis_position():
    """A voxel on the rotation axis projects onto the translation at rotation_axis_position at every angle."""
    ctx, q = _context()
    cfg = {**NEW, "Nx": 1, "Ny": 1, "translations": 4.0 - np.arange(9) * 0.5, "voxel_size": 0.5,
           "rotation_axis_position": 1.5}                       # translation index 5
    op = _operator(cfg, ctx, q, K=8)
    y = op.direct(np.ones(op.coeff_shape, np.float32)).sum(axis=2)
    assert np.count_nonzero(y[:, 5]) >= op.N_Omega // 2
    assert np.all(y[:, [0, 1, 2, 3, 4, 6, 7, 8]] == 0)


def test_step_scan_is_the_midpoint_of_bins():
    """A step scan's pole figures are those at the angles themselves: the midpoint rule of continuous bins (one node
    per bin, at its center) gives the same data."""
    ctx, q = _context()
    auto = _operator({**NEW, "rotation_motion": "step"}, ctx, q)
    assert auto.N_Omega_subdivisions == 1 and np.array_equal(auto.angles_subdivided, auto.angles)
    step = _operator({**NEW, "rotation_motion": "step"}, ctx, q, quadrature="midpoint")
    mid = _operator(dict(NEW), ctx, q, quadrature="midpoint")
    x = np.random.default_rng(1).random(step.coeff_shape).astype(np.float32)
    ys, ym = step.direct(x), mid.direct(x)
    assert np.abs(ys - ym).max() <= 1e-5 * np.abs(ym).max()


def test_unequal_bins_are_rows_of_the_full_scan():
    """Bins left out of an equally spaced scan (any spacing, widths given): the data of the remaining bins are the
    rows of the full scan's."""
    ctx, q = _context()
    full = _operator(dict(NEW), ctx, q)
    keep = np.array([0, 1, 2, 5, 6, 11, 12, 13, 20, 23])
    part = _operator({**NEW, "rotation_angles": NEW["rotation_angles"][keep], "rotation_bin_width": np.deg2rad(15.0)}, ctx, q)
    assert part.angle_range is None and part.quadrature == full.quadrature
    x = np.random.default_rng(2).random(full.coeff_shape).astype(np.float32)
    yf, yp = full.direct(x)[keep], part.direct(x)
    assert np.abs(yf - yp).max() <= 1e-5 * np.abs(yf).max()


def test_geometry_from_pyfai_matches_chi():
    """eta computed from a pixel's direction with geometry_from_pyfai's directions equals pyFAI's chi of the pixel."""
    pyFAI = pytest.importorskip("pyFAI")
    from diffractom import geometry_from_pyfai
    try:
        from pyFAI.integrator.azimuthal import AzimuthalIntegrator
    except ImportError:
        from pyFAI.azimuthalIntegrator import AzimuthalIntegrator
    from pyFAI.detectors import Detector
    ai = AzimuthalIntegrator(dist=0.2, poni1=0.05, poni2=0.05, rot1=0.02, rot2=-0.01, rot3=0.3,
                             detector=Detector(1e-4, 1e-4, max_shape=(1000, 1000)), wavelength=0.35e-10)
    d1, d2 = np.array([100.0, 900.0, 520.0, 30.0]), np.array([700.0, 50.0, 480.0, 980.0])
    z, y, x = ai.calc_pos_zyx(d1=d1, d2=d2)
    chi = ai.chi(d1, d2)
    for axis, z_model in (("up", np.array([0.0, 1, 0])), ("down", np.array([0.0, -1, 0]))):
        g = geometry_from_pyfai(ai, axis)
        assert g["wavelength"] == pytest.approx(0.35)
        y_model = np.cross(z_model, [0.0, 0, 1])
        v = np.stack([z, x * y_model[0] + y * y_model[1], x * z_model[0] + y * z_model[1]], -1)   # model frame
        assert set(g) == {"eta_0_direction", "wavelength"}
        eta_90 = np.cross([1.0, 0, 0], g["eta_0_direction"])     # eta is right-handed about the beam (+x)
        eta = np.arctan2(v @ eta_90, v @ g["eta_0_direction"])
        assert np.allclose(np.angle(np.exp(1j * (eta - chi))), 0, atol=1e-9)


def test_rotation_angles_from_frames():
    from diffractom import rotation_angles_from_frames
    om = np.deg2rad(10.0 + np.arange(12) * 0.12 + np.random.default_rng(0).normal(0, 1e-4, 12))
    c = rotation_angles_from_frames(om, "start", frames_per_bin=6)
    assert np.allclose(c, np.deg2rad([10.36, 11.08]), atol=2e-5)
    assert np.allclose(rotation_angles_from_frames(om, "end", frames_per_bin=6), c - np.deg2rad(0.12), atol=2e-5)
    with pytest.raises(ValueError, match="looks like degrees"):
        rotation_angles_from_frames(np.arange(12) * 30.0, "start")
    with pytest.raises(ValueError, match="label"):
        rotation_angles_from_frames(om, "middle")


def test_eta_right_handed_about_the_beam():
    """eta = 90 deg lies along beam_direction x eta_0_direction; eta_90_direction is gone (a key or a keyword raises
    and says what to do instead)."""
    from diffractom.operators._cfg import merge_cfg, resolve_cfg
    sc = resolve_cfg(NEW)
    np.testing.assert_array_equal(sc.eta_90_direction, [0, 0, -1])
    sc = resolve_cfg({**NEW, "eta_0_direction": [0, 0, 1]})
    np.testing.assert_array_equal(sc.eta_90_direction, [0, -1, 0])
    for bad in ({**NEW, "eta_90_direction": [0, 0, 1]}, {**OLD, "eta_90_direction": [0, 0, -1]}):
        with pytest.raises(ValueError, match="negate eta_angles"):
            resolve_cfg(bad)
    with pytest.raises(ValueError, match="eta_90_direction was removed"):
        merge_cfg(NEW, {"eta_90_direction": [0, 0, -1]}, "SinglePhaseForwardOperator")


def test_upgrade_left_handed_old_pair():
    """An old cfg whose eta ran the other way about the beam: upgrade_cfg negates eta_angles, and the eta
    directions cos(eta) d0 + sin(eta) d90 stay the same."""
    from diffractom import upgrade_cfg
    from diffractom.operators._cfg import resolve_cfg
    for d90 in ([0, 0, -1], [0, 0, 1]):
        old = {**OLD, "detector_direction_positive_90": d90}
        with pytest.warns(DeprecationWarning):
            a = resolve_cfg(old)
        b = resolve_cfg(upgrade_cfg(old))
        u = lambda s: (np.cos(s.eta_angles)[:, None] * s.eta_0_direction
                       + np.sin(s.eta_angles)[:, None] * s.eta_90_direction)
        np.testing.assert_allclose(u(a), u(b), rtol=0, atol=1e-12)
        assert np.all(np.sign(np.diff(b.eta_angles)) == (1 if d90 == [0, 0, -1] else -1))


def test_left_handed_old_pair_same_operator():
    """The same data model from an old cfg with a left-handed pair and from its upgrade (eta negated)."""
    from diffractom import upgrade_cfg
    ctx, queue = _context()
    old = {**OLD, "detector_direction_positive_90": [0, 0, 1]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        a = _operator(old, ctx, queue)
    b = _operator(upgrade_cfg(old), ctx, queue)
    x = np.random.default_rng(1).random(a.coeff_shape, dtype=np.float32)
    np.testing.assert_allclose(b.direct(x), a.direct(x), rtol=2e-5, atol=1e-6 * np.abs(a.direct(x)).max())
