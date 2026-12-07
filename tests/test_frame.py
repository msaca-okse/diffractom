"""The cfg keys beam_direction and rotation_axis: the eta directions and the orientations in the user's frame give
the same model as the default frame with everything rotated back."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

CFG = {"Nx": 8, "Ny": 8, "translations": np.arange(9), "rotation_angles": np.deg2rad((np.arange(12) + 0.5) * 15),
       "rotation_motion": "continuous", "eta_angles": np.deg2rad((np.arange(12) + 0.5) * 30),
       "eta_0_direction": [0, -1, 0], "eta_90_direction": [0, 0, -1], "wavelength": 0.35}
F = Rotation.from_rotvec([0.4, -1.1, 0.7]).as_matrix()          # a frame in general position


def _in_frame(cfg, F):
    """The same scan described in a frame whose axes are the columns of F (default frame -> user frame: F)."""
    return {**cfg, "beam_direction": F @ [1.0, 0, 0], "rotation_axis": F @ [0, 0, 1.0],
            "eta_0_direction": F @ np.asarray(cfg["eta_0_direction"], float),
            "eta_90_direction": F @ np.asarray(cfg["eta_90_direction"], float)}


def test_resolve_frame():
    from diffractom.operators._cfg import frame_of, resolve_cfg
    assert frame_of(CFG) is None and resolve_cfg(CFG).frame is None
    s, u = resolve_cfg(CFG), resolve_cfg(_in_frame(CFG, F))
    np.testing.assert_allclose(u.frame, F, atol=1e-12)
    np.testing.assert_allclose(u.eta_0_direction, s.eta_0_direction, atol=1e-12)
    np.testing.assert_allclose(u.eta_90_direction, s.eta_90_direction, atol=1e-12)
    # cSAXS: beam along z, y up (the rotation axis), x the door axis
    c = {**CFG, "beam_direction": [0, 0, 1], "rotation_axis": [0, 1, 0], "eta_0_direction": [1, 0, 0],
         "eta_90_direction": [0, 1, 0]}
    sc = resolve_cfg(c)
    np.testing.assert_allclose(sc.eta_0_direction, [0, 1, 0], atol=1e-12)    # the door axis = default y
    np.testing.assert_allclose(sc.eta_90_direction, [0, 0, 1], atol=1e-12)   # up = the rotation axis = default z


def test_frame_checks():
    from diffractom.operators._cfg import resolve_cfg
    with pytest.raises(ValueError, match="perpendicular to beam_direction"):
        resolve_cfg({**CFG, "beam_direction": [0, 0, 1]})                   # along the default rotation axis
    with pytest.raises(ValueError, match="perpendicular to the beam"):
        resolve_cfg({**CFG, "beam_direction": [0, -1, 0], "rotation_axis": [0, 0, 1]})   # eta_0 along the beam
    with pytest.raises(ValueError, match="unit vector"):
        resolve_cfg({**CFG, "rotation_axis": [0, 0, 2]})
    old = {"Nx": 8, "Ny": 8, "My": 9, "N_Omega": 12, "angle_range": [0, 180], "cor_offset": 0, "N_eta": 12,
           "eta_angle_range": [0, 360], "energy": 35.0, "detector_direction_origin": [0, -1, 0],
           "detector_direction_positive_90": [0, 0, -1], "rotation_axis": [0, 0, 1]}
    with pytest.raises(ValueError, match="mixes"):
        resolve_cfg(old)


def test_geometry_from_pyfai_frame():
    from diffractom import geometry_from_pyfai

    class AI:
        wavelength = 0.35e-10
    a = geometry_from_pyfai(AI(), "up")
    b = geometry_from_pyfai(AI(), "up", frame=_in_frame(CFG, F))
    for k in ("eta_0_direction", "eta_90_direction"):
        np.testing.assert_allclose(b[k], F @ np.asarray(a[k]), atol=1e-11)


def _material():
    from diffractom import Material
    return Material.from_lattice_parameters(a=4.05, crystal_system="cubic", wavelength_A=0.35,
                                            hkl_list=np.array([[1, 1, 1], [2, 0, 0], [2, 2, 0]]))


def test_operator_in_another_frame():
    """Same data, orientations out rotated, the bulk operator and the local-basis operator too."""
    from conftest import cl_context
    from diffractom import OrientationSet, SinglePhaseForwardOperator
    from diffractom.experimental import LocalSinglePhaseForwardOperator, LocalSupport
    from diffractom.odf_basis import bulk_operator
    ctx, queue = cl_context()
    mat = _material()
    grid = OrientationSet.random_fundamental_zone(6, "cubic", np.deg2rad(5.0), seed=2)
    grid_u = OrientationSet.from_matrices(np.matmul(F, grid.matrices), grid.sigmas)
    cfg_u = _in_frame(CFG, F)
    x = np.random.default_rng(0).random((6, 8, 8)).astype(np.float32)
    for kind in ("sparse", "dense"):
        op = SinglePhaseForwardOperator(CFG, mat, grid, pf_mode=kind, ctx=ctx, queue=queue)
        op_u = SinglePhaseForwardOperator(cfg_u, mat, grid_u, pf_mode=kind, ctx=ctx, queue=queue)
        a, b = op.direct(x), op_u.direct(x)
        np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-5 * float(a.max()))
        np.testing.assert_allclose(op_u.orientations, np.matmul(F, op.orientations), atol=1e-12)
        np.testing.assert_allclose(op_u.orientations, grid_u.matrices, atol=1e-12)
        np.testing.assert_array_equal(op.orientations, grid.matrices)
        y = np.random.default_rng(1).random(op.data_shape).astype(np.float32)
        np.testing.assert_allclose(op_u.adjoint(y), op.adjoint(y), rtol=1e-4, atol=1e-5 * float(op.adjoint(y).max()))
        op.free_memory(); op_u.free_memory()
    q = Rotation.from_matrix(grid.matrices).as_quat()
    qu = Rotation.from_matrix(grid_u.matrices).as_quat()
    bop = bulk_operator(CFG, mat, q, np.deg2rad(5.0), ctx=ctx, queue=queue)
    bop_u = bulk_operator(cfg_u, mat, qu, np.deg2rad(5.0), ctx=ctx, queue=queue)
    w = np.random.default_rng(2).random(bop.coeff_shape).astype(np.float32)
    a, b = bop.direct(w), bop_u.direct(w)
    np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-5 * float(a.max()))
    k, iy, ix = np.meshgrid(np.arange(6), np.arange(8), np.arange(8), indexing="ij")
    sup = LocalSupport(k.ravel(), iy.ravel(), ix.ravel(), 6, (8, 8))
    lop = LocalSinglePhaseForwardOperator(CFG, mat, grid, support=sup, ctx=ctx, queue=queue)
    lop_u = LocalSinglePhaseForwardOperator(cfg_u, mat, grid_u, support=sup, ctx=ctx, queue=queue)
    xl = np.random.default_rng(3).random(lop.coeff_shape).astype(np.float32)
    a, b = lop.direct(xl), lop_u.direct(xl)
    np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-5 * float(a.max()))


def test_refiner_in_another_frame():
    """OrientationRefiner: the refined orientations of the rotated problem are the rotated refined orientations."""
    from conftest import cl_context
    from diffractom import OrientationSet, Poisson, SinglePhaseForwardOperator
    from diffractom.differentiable import OrientationRefiner
    ctx, queue = cl_context()
    mat = _material()
    truth = OrientationSet.random_fundamental_zone(5, "cubic", np.deg2rad(1.0), seed=5)
    start = Rotation.from_rotvec(np.deg2rad(0.4) * np.random.default_rng(4).normal(size=(5, 3))).as_matrix() \
        @ truth.matrices
    x = np.zeros((5, 8, 8), np.float32)
    for k in range(5):
        x[k, k:k + 3, 1:7] = 1.0
    op_t = SinglePhaseForwardOperator(CFG, mat, truth, pf_mode="sparse", ctx=ctx, queue=queue)
    b = op_t.direct(x)
    op_t.free_memory()
    out = []
    for frame in (None, F):
        cfg = CFG if frame is None else _in_frame(CFG, frame)
        mats = start if frame is None else np.matmul(frame, start)
        op = SinglePhaseForwardOperator(cfg, mat, OrientationSet.from_matrices(mats, np.deg2rad(1.0)),
                                        pf_mode="sparse", ctx=ctx, queue=queue)
        ref = OrientationRefiner(op, Poisson(b))
        for _ in range(2):
            ref.step(x)
        out.append(op.orientations)
        op.free_memory()
    np.testing.assert_allclose(out[1], np.matmul(F, out[0]), atol=2e-5)
    assert np.abs(out[0] - start).max() > 1e-4          # the refinement moved them
