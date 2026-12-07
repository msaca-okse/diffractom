"""Data shaped (N_Omega, My, N_eta, N_rings): the operator's data_shape, the flat form (N_Omega, My, N_seg) accepted
with a DeprecationWarning (the same array), per-ring weights, and the uniform (cubochoric) orientation grid."""
import numpy as np
import pytest

CFG = {"Nx": 10, "Ny": 10, "translations": np.arange(11), "rotation_angles": np.deg2rad((np.arange(18) + 0.5) * 10),
       "rotation_motion": "continuous", "eta_angles": np.deg2rad((np.arange(24) + 0.5) * 15), "eta_0_direction": [0, -1, 0],
       "eta_90_direction": [0, 0, -1], "energy": 12.398 / 0.35}


def _operator(ctx, q):
    from diffractom import Material, OrientationSet, SinglePhaseForwardOperator
    mat = Material.from_lattice_parameters(a=4.05, b=4.05, c=4.05, alpha=90, beta=90, gamma=90, crystal_system="cubic",
                                           wavelength_A=0.35, hkl_list=np.array([[1, 1, 1], [2, 0, 0], [2, 2, 0]]))
    np.random.seed(3)
    grid = OrientationSet.random_fundamental_zone(6, "cubic", np.deg2rad(5.0), seed=3)
    return SinglePhaseForwardOperator(CFG, mat, grid, normalized=True, ctx=ctx, queue=q)


def test_data_shape_4d_and_flat():
    from conftest import cl_context
    ctx, q = cl_context()
    op = _operator(ctx, q)
    assert op.data_shape == (18, 11, 24, op.N_rings) and op.N_rings == 3
    x = np.random.default_rng(0).random(op.coeff_shape).astype(np.float32)
    y = op.direct(x)
    assert y.shape == op.data_shape
    r = np.random.default_rng(1).random(op.data_shape).astype(np.float32)
    g4 = op.adjoint(r)
    with pytest.warns(DeprecationWarning, match="N_eta, N_rings"):
        g3 = op.adjoint(r.reshape(18, 11, -1))
    assert np.array_equal(g3, g4)
    # flat device output buffer: written in place
    import pyopencl.array as clarray
    out = clarray.zeros(q, (18, 11, 24 * 3), np.float32)
    with pytest.warns(DeprecationWarning):
        op.direct_cl(clarray.to_device(q, x), out)
    assert np.array_equal(out.get().reshape(op.data_shape), y)


def test_per_ring_weights_in_solvers():
    """Weights per ring (N_rings,) = the same weights per segment (N_eta, N_rings), in the solvers and the loss."""
    from conftest import cl_context
    from diffractom import FISTA, Poisson
    ctx, q = cl_context()
    op = _operator(ctx, q)
    x_true = np.random.default_rng(2).random(op.coeff_shape).astype(np.float32)
    b = np.random.default_rng(3).poisson(op.direct(x_true) * 50).astype(np.float32) / 50
    w_ring = np.array([1.0, 0.5, 2.0], np.float32)
    w_seg = np.broadcast_to(w_ring, (24, 3)).copy()
    xa = FISTA(op, Poisson(b, gain=0.02, weights=w_ring)).run(5)
    xb = FISTA(op, Poisson(b, gain=np.full(3, 0.02, np.float32), weights=w_seg)).run(5)
    assert np.array_equal(xa, xb)
    mu = op.direct(xa)
    assert Poisson(b, weights=w_ring)(mu, rows="all") == pytest.approx(Poisson(b, weights=w_seg)(mu, rows="all"),
                                                                       rel=1e-12)


def test_uniform_grid():
    pytest.importorskip("orix")
    from scipy.spatial.transform import Rotation
    from diffractom import OrientationSet
    from diffractom.odf_basis import nearest_misorientation, symmetry_rotations
    g = OrientationSet.uniform(np.deg2rad(6.0), "cubic", np.deg2rad(3.0))
    assert g.symmetry == "cubic" and 2000 < len(g) < 6000 and np.allclose(g.sigmas, np.deg2rad(3.0))
    d = nearest_misorientation(Rotation.random(3000, random_state=0).as_quat(), g.rotations.as_quat(),
                               symmetry_rotations("cubic"))
    assert d.max() <= np.deg2rad(6.0) * 1.05                      # every orientation within about the resolution of a grid point


def test_use_flat_data_keeps_the_old_shapes():
    """use_flat_data(): data_shape and outputs flat as in diffractom <= 0.3 (same values), flat inputs without warning."""
    import warnings
    from conftest import cl_context
    from diffractom import FISTA, Poisson
    from diffractom.utils.arrays import use_flat_data
    ctx, q = cl_context()
    op = _operator(ctx, q)
    x = np.random.default_rng(0).random(op.coeff_shape).astype(np.float32)
    y4 = op.direct(x)
    b = np.random.default_rng(3).poisson(y4 * 50).astype(np.float32) / 50
    x4 = FISTA(op, Poisson(b, gain=0.02)).run(4)
    with pytest.warns(DeprecationWarning, match="transition aid"):
        use_flat_data()
    try:
        assert op.data_shape == (18, 11, 72)
        y3 = op.direct(x)
        assert y3.shape == (18, 11, 72) and np.array_equal(y3, y4.reshape(y3.shape))
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            g3 = op.adjoint(y3)
            x3 = FISTA(op, Poisson(b.reshape(y3.shape), gain=0.02)).run(4)
        assert np.array_equal(g3, op.adjoint(y4))          # 4D input still accepted
        assert np.array_equal(x3, x4)
    finally:
        use_flat_data(False)
    assert op.data_shape == (18, 11, 24, 3)
