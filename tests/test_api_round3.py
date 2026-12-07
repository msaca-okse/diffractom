"""API round 3: normalized="auto", the material's wavelength as the cfg default, evaluation.total_variation (the TV
of the solvers), the names moved out of the top level."""
import warnings

import numpy as np
import pytest

CFG = {"Nx": 8, "Ny": 8, "translations": np.arange(9), "rotation_angles": np.deg2rad((np.arange(12) + 0.5) * 15),
       "rotation_motion": "continuous", "eta_angles": np.deg2rad((np.arange(12) + 0.5) * 30), "eta_0_direction": [0, -1, 0]}
AL_CIF = """data_al
_cell_length_a 4.05
_cell_length_b 4.05
_cell_length_c 4.05
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'F m -3 m'
_symmetry_Int_Tables_number 225
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Al1 Al 0 0 0 1
"""


def _context():
    from conftest import cl_context
    return cl_context()


def _lattice_material(lam=0.35):
    from diffractom import Material
    return Material.from_lattice_parameters(a=4.05, b=4.05, c=4.05, alpha=90, beta=90, gamma=90,
                                            crystal_system="cubic", wavelength_A=lam,
                                            hkl_list=np.array([[1, 1, 1], [2, 0, 0]]))


def _cif_material(tmp_path, lam=0.35):
    from diffractom import Material
    p = tmp_path / "al.cif"
    p.write_text(AL_CIF)
    return Material.from_cif(p, wavelength_A=lam, hkl_list=np.array([[1, 1, 1], [2, 0, 0]]))


def _op(mat, cfg=CFG, **kw):
    from diffractom import OrientationSet, SinglePhaseForwardOperator
    ctx, queue = _context()
    grid = OrientationSet.random_fundamental_zone(4, "cubic", np.deg2rad(6.0), seed=1)
    return SinglePhaseForwardOperator(cfg, mat, grid, pf_mode="dense", ctx=ctx, queue=queue, **kw)


def test_resolve_normalized():
    from diffractom.operators.single_phase_forward_operator import resolve_normalized
    lat = _lattice_material()
    assert resolve_normalized("auto", lat) is True
    assert resolve_normalized(False, lat) is False and resolve_normalized(True, lat) is True
    with pytest.raises(ValueError, match="'auto'"):
        resolve_normalized("yes", lat)


def test_normalized_auto(tmp_path):
    op = _op(_lattice_material(), wavelength=0.35)
    assert op.normalized is True
    cif = _cif_material(tmp_path)
    op2 = _op(cif, wavelength=0.35)
    assert op2.normalized is False
    ref = _op(cif, wavelength=0.35, normalized=False)
    x = np.random.default_rng(0).random(op2.coeff_shape).astype(np.float32)
    assert np.array_equal(op2.direct(x), ref.direct(x))


def test_wavelength_from_material():
    mat = _lattice_material(0.35)
    assert mat.wavelength_A == 0.35
    op = _op(mat)                                                 # cfg has no wavelength
    ref = _op(mat, wavelength=0.35)
    assert op.wavelength == 0.35
    x = np.random.default_rng(0).random(op.coeff_shape).astype(np.float32)
    assert np.array_equal(op.direct(x), ref.direct(x))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _op(mat, energy=12.39842 / 0.35)                          # the same wavelength in keV: no warning
    with pytest.warns(UserWarning, match="differs from the material"):
        op3 = _op(mat, wavelength=0.30)
    assert op3.wavelength == 0.30


def test_no_wavelength_anywhere_raises():
    from diffractom import Material
    mat = Material.from_lattice_parameters(a=4.05, b=4.05, c=4.05, alpha=90, beta=90, gamma=90,
                                           crystal_system="cubic", q_min=1.0, q_max=4.0)
    assert mat.wavelength_A is None
    with pytest.raises(ValueError, match="material made with a wavelength"):
        _op(mat)


def test_total_variation_matches_the_solvers_tv():
    import pyopencl.array as clarray
    from diffractom.evaluation import total_variation
    from diffractom.optimization.tv_metric import MetricTV
    ctx, queue = _context()
    rng = np.random.default_rng(3)
    x = rng.random((3, 7, 9)).astype(np.float32)
    sup = rng.random((7, 9)) > 0.3
    # host reference, no support: forward differences, none across the edge
    gx = np.zeros(x.shape)
    gy = np.zeros(x.shape)
    gx[:, :, :-1] = np.diff(x.astype(np.float64), axis=2)
    gy[:, :-1, :] = np.diff(x.astype(np.float64), axis=1)
    assert total_variation(x) == pytest.approx(float(np.hypot(gx, gy).sum()), rel=1e-12)
    tv = MetricTV(queue, x.shape, 1.0)
    xd = clarray.to_device(queue, x)
    for m in (np.ones((7, 9), bool), sup):
        E = clarray.to_device(queue, np.broadcast_to(m, x.shape).astype(np.float32).copy())
        assert total_variation(xd, support=m) == pytest.approx(tv.value(xd, E), rel=1e-5)
    tv.free()


def test_moved_names_warn():
    import diffractom
    from diffractom.operators.power import estimate_L_power
    from diffractom.utils.reinterpolation import interpolate_so3
    with pytest.warns(DeprecationWarning, match="moved to diffractom.operators.power"):
        assert diffractom.estimate_L_power is estimate_L_power
    with pytest.warns(DeprecationWarning, match="moved to diffractom.utils.reinterpolation"):
        assert diffractom.interpolate_so3 is interpolate_so3
    for n in ("estimate_L_power", "estimate_L_sum", "estimate_L_power_streamed", "interpolate_so3"):
        assert n not in diffractom.__all__


def test_renamed_degree_functions_name_the_new_one():
    from diffractom import odf_basis
    with pytest.raises(AttributeError, match="nearest_misorientation"):
        odf_basis.nearest_misorientation_deg
    with pytest.raises(AttributeError, match="chord_to_angle"):
        odf_basis.chord_to_deg


def test_wavelength_from_material_in_bulk_and_local_operators():
    """The cfg without wavelength also works where a cfg is resolved before the operator: the bulk operator of
    odf_basis (reconstruct_odf) and the local-basis operator."""
    from diffractom import OrientationSet
    from diffractom.experimental import LocalSinglePhaseForwardOperator, LocalSupport
    from diffractom.odf_basis import bulk_operator
    ctx, queue = _context()
    mat = _lattice_material(0.35)
    grid = OrientationSet.random_fundamental_zone(4, "cubic", np.deg2rad(6.0), seed=1)
    bop = bulk_operator(CFG, mat, grid.matrices, np.deg2rad(6.0), ctx=ctx, queue=queue)
    ref = bulk_operator({**CFG, "wavelength": 0.35}, mat, grid.matrices, np.deg2rad(6.0), ctx=ctx, queue=queue)
    x = np.random.default_rng(0).random(bop.coeff_shape).astype(np.float32)
    assert np.array_equal(bop.direct(x), ref.direct(x))
    K = len(grid)
    k, iy, ix = np.meshgrid(np.arange(K), np.arange(8), np.arange(8), indexing="ij")
    sup = LocalSupport(k.ravel(), iy.ravel(), ix.ravel(), K, (8, 8))
    lop = LocalSinglePhaseForwardOperator(CFG, mat, grid, support=sup, ctx=ctx, queue=queue)
    assert lop.wavelength == 0.35


def test_reconstruct_odf_weights_and_data_shapes():
    """reconstruct_odf with weights: 4D data with weights per segment, the flat data shape with flat weights, and
    per-ring weights broadcast over eta all give the same levels."""
    pytest.importorskip("orix")
    from diffractom.odf_basis import reconstruct_odf
    ctx, queue = _context()
    mat = _lattice_material(0.35)
    op = _op(mat)
    x = np.random.default_rng(3).random(op.coeff_shape).astype(np.float32)
    b = op.direct(x)                                   # (N_Omega, My, N_eta, N_rings)
    op.free_memory()
    n_om, my, n_eta, n_rings = b.shape
    w_ring = np.array([1.0, 0.5], np.float32)
    w_seg = np.ascontiguousarray(np.broadcast_to(w_ring, (n_eta, n_rings)))
    kw = dict(spacing=np.deg2rad(20.0), levels=2, niter=15, niter_first=10, normalized=True, verbose=0,
              ctx=ctx, queue=queue)
    runs = [reconstruct_odf(CFG, mat, b, weights=w_seg, **kw),
            reconstruct_odf(CFG, mat, b.reshape(n_om, my, -1), weights=w_seg.ravel(), **kw),
            reconstruct_odf(CFG, mat, b, weights=w_ring, **kw)]
    for other in runs[1:]:
        for a, c in zip(runs[0], other):
            np.testing.assert_array_equal(a.q, c.q)
            np.testing.assert_array_equal(a.w, c.w)


def test_reconstruct_odf_with_use_flat_data():
    """After use_flat_data() (operators give flat data), reconstruct_odf and reconstruct_odf_phases take flat data
    with flat weights and give the levels of the 4D data."""
    pytest.importorskip("orix")
    from diffractom.odf_basis import reconstruct_odf, reconstruct_odf_phases
    from diffractom.utils.arrays import use_flat_data
    ctx, queue = _context()
    mat = _lattice_material(0.35)
    op = _op(mat)
    x = np.random.default_rng(3).random(op.coeff_shape).astype(np.float32)
    b = op.direct(x)                                   # (N_Omega, My, N_eta, N_rings)
    op.free_memory()
    n_om, my, n_eta, n_rings = b.shape
    w_seg = np.ascontiguousarray(np.broadcast_to(np.array([1.0, 0.5], np.float32), (n_eta, n_rings)))
    kw = dict(spacing=np.deg2rad(20.0), levels=2, niter=15, niter_first=10, normalized=True, verbose=0,
              ctx=ctx, queue=queue)
    phase = [{"material": mat, "rings": None}]
    ref = reconstruct_odf(CFG, mat, b, weights=w_seg, **kw)
    ref_ph = reconstruct_odf_phases(CFG, phase, b, weights=w_seg, **kw)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        use_flat_data()
    try:
        flat = reconstruct_odf(CFG, mat, b.reshape(n_om, my, -1), weights=w_seg.ravel(), **kw)
        flat_ph = reconstruct_odf_phases(CFG, phase, b.reshape(n_om, my, -1), weights=w_seg.ravel(), **kw)[0]
    finally:
        use_flat_data(False)
    for a, c in list(zip(ref, flat)) + list(zip(ref_ph, flat_ph)):
        np.testing.assert_array_equal(a.q, c.q)
        np.testing.assert_allclose(a.w, c.w, rtol=1e-5, atol=1e-7 * float(np.abs(a.w).max()))
