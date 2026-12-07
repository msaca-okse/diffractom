"""SumOperator, FISTAHuber, MatrixTomographicOperator, the Bragg-edge matrix and operator, and SO(3) interpolation."""
import numpy as np
import pytest

from test_subsets import _context, _local_operator, _operator

CUBIC_SITES = np.array([[0, 0, 0, 8.1, 0.005], [0.5, 0.5, 0, 8.1, 0.005], [0.5, 0, 0.5, 8.1, 0.005],
                        [0, 0.5, 0.5, 8.1, 0.005]])


def test_sum_operator_local():
    """The sum of two local-basis operators: forward = sum of the phases' forwards, adjoint = the phases' adjoints
    one after the other, subsets as the phases', and SPDHG lowers the deviance on it."""
    import pyopencl.array as clarray
    from diffractom import SumOperator, SPDHG, Poisson
    ctx, queue = _context()
    a, b = _local_operator(ctx, queue, "sparse"), _local_operator(ctx, queue, "generated", split_patches=False)
    op = SumOperator([a, b])
    assert op.coeff_shape == (a.n_coef + b.n_coef,) and op.data_shape == a.data_shape
    rng = np.random.default_rng(0)
    xa, xb = rng.random(a.coeff_shape).astype(np.float32), rng.random(b.coeff_shape).astype(np.float32)
    x = op.join([xa, xb])
    np.testing.assert_allclose(op.direct(x), a.direct(xa) + b.direct(xb), rtol=1e-5, atol=1e-6)
    y = rng.random(op.data_shape).astype(np.float32)
    ya, yb = op.split(op.adjoint(y))
    assert np.array_equal(ya, a.adjoint(y)) and np.array_equal(yb, b.adjoint(y))
    subs = op.set_omega_subsets(3)
    d = clarray.to_device(queue, np.full(op.data_shape, -1.0, np.float32))
    op.direct_cl(clarray.to_device(queue, x), d, subset=1)
    d = d.get()
    full = op.direct(x)
    np.testing.assert_allclose(d[subs[1]], full[subs[1]], rtol=1e-5, atol=1e-6)
    assert np.all(d[np.setdiff1d(np.arange(op.data_shape[0]), subs[1])] == -1.0)
    op.release_omega_subsets()
    b_data = (rng.poisson(full / 0.05) * 0.05).astype(np.float32)
    sp = SPDHG(op, Poisson(b_data, gain=0.05), subsets=3)
    xs = sp.run(2, diagnostics_interval=2)
    f2 = sp.final_stats["final_f"]
    sp2 = SPDHG(op, Poisson(b_data, gain=0.05), subsets=3)
    sp2.run(20, x0=xs.copy(), diagnostics_interval=20, state=sp.state)
    assert sp2.final_stats["final_f"] < f2


def test_sum_operator_dense():
    """Dense operators in a SumOperator: flat joint coefficients, the field of view as coefficient mask."""
    from diffractom import SumOperator
    ctx, queue = _context()
    a, b = _operator(ctx, queue, "sparse"), _operator(ctx, queue, "generated")
    op = SumOperator([a, b])
    rng = np.random.default_rng(1)
    xa = (rng.random(a.coeff_shape) * a.support_mask()[None]).astype(np.float32)
    xb = (rng.random(b.coeff_shape) * b.support_mask()[None]).astype(np.float32)
    np.testing.assert_allclose(op.direct(op.join([xa, xb])), a.direct(xa) + b.direct(xb), rtol=1e-5, atol=1e-6)
    m = op.coefficient_mask()
    assert m.shape == op.coeff_shape and m.sum() == 2 * a.K * a.support_mask().sum()


def test_fista_huber_streamed_equals_gpu_and_fits():
    """FISTAHuber: the streamed run (NumPy x0) and the GPU run give the same iterates; the residual falls."""
    import pyopencl.array as clarray
    from diffractom import FISTA, Huber
    from diffractom.operators.power import estimate_L_power
    ctx, queue = _context()
    op = _operator(ctx, queue, "sparse", reserve_coefficient_arrays=0)
    rng = np.random.default_rng(2)
    xt = (rng.random(op.coeff_shape) * (rng.random(op.coeff_shape) < 0.3) * op.support_mask()[None]).astype(np.float32)
    b = op.direct(xt)
    L = 1.1 * estimate_L_power(op, niter=10)
    w = np.linspace(0.5, 1.5, op.N_seg).astype(np.float32).reshape(op.data_shape[2:])
    x_host = np.zeros(op.coeff_shape, np.float32)
    FISTA(op, Huber(b, 10.0, weights=w), L=L).run(30, x0=x_host)
    x_dev = clarray.zeros(queue, op.coeff_shape, np.float32)
    FISTA(op, Huber(b, 10.0, weights=w), L=L).run(30, x0=x_dev)
    np.testing.assert_array_equal(x_host, x_dev.get())
    assert np.linalg.norm(op.direct(x_host) - b) < 0.5 * np.linalg.norm(b)
    assert x_host.min() >= 0


def _matrix_operator(ctx, queue, K=5, N_Omega=24, N_seg=7, angle_range=np.pi, **kw):
    from diffractom import MatrixTomographicOperator
    rng = np.random.default_rng(3)
    B = rng.random((N_Omega, K, N_seg)).astype(np.float32)
    angles = np.linspace(0, angle_range, N_Omega, endpoint=False)
    return MatrixTomographicOperator(B=B, angles=angles, N_Omega=N_Omega, My=19, Nx=18, Ny=18, K=K, N_seg=N_seg,
                                     ctx=ctx, queue=queue, **kw)


@pytest.mark.parametrize("radon_kernel", ["trapezoid", "hat"])
def test_matrix_operator_adjoint(radon_kernel):
    """MatrixTomographicOperator: the adjoint is the transpose up to one constant (the angle weights);
    estimate_L_power bounds ||A x||^2 / ||x||^2."""
    from diffractom.operators.power import estimate_L_power
    ctx, queue = _context()
    op = _matrix_operator(ctx, queue, radon_kernel=radon_kernel)
    rng = np.random.default_rng(4)
    ratios = []
    for _ in range(2):
        x = rng.random(op.coeff_shape).astype(np.float32)
        y = rng.random(op.data_shape).astype(np.float32)
        lhs = float(np.dot(op.direct(x).ravel().astype(np.float64), y.ravel()))
        rhs = float(np.dot(x.ravel().astype(np.float64), op.adjoint(y).ravel()))
        ratios.append(lhs / rhs)
    print(radon_kernel, "<Ax, y> / <x, A^T y> =", ratios)
    assert abs(ratios[0] / ratios[1] - 1) < 1e-5          # the adjoint up to one constant (angle weights)
    L = estimate_L_power(op, niter=30)
    assert L == op.estimate_L_power(niter=30)
    AtAx = op.adjoint(op.direct(x))
    assert float(np.vdot(x, AtAx)) <= 1.001 * L * float(np.vdot(x, x))


def test_bragg_edge_matrix_and_operator():
    """bragg_edge_matrix: GPU and CPU builders agree; the "emg" profile differs from "legacy"; the operator equals a
    MatrixTomographicOperator of the same matrix (projector angles deg2rad(beam angles) + pi / 2)."""
    from diffractom import (BraggEdgeTomographicOperator, Material, MatrixTomographicOperator, OrientationSet,
                            bragg_edge_matrix)
    ctx, queue = _context()
    mat = Material.from_neutron_sites(CUBIC_SITES, a=3.59)
    grid = OrientationSet.random_fundamental_zone(6, "cubic", np.deg2rad(1.0), seed=3)
    ang = np.linspace(0, 180, 12, endpoint=False)
    lam = np.linspace(2.0, 4.4, 40)
    B = bragg_edge_matrix(mat, grid.rotations, ang, lam, np.deg2rad(1.0), ctx=ctx, queue=queue)
    Bc = bragg_edge_matrix(mat, grid.rotations, ang, lam, np.deg2rad(1.0), use_gpu=False)
    assert B.shape == (12, 6, 40) and B.max() > 0
    # the GPU builder also takes reflections with lambda_0 up to 0.3 A outside the window (their edges reach into it),
    # the CPU builder only those inside: compare away from the window's ends
    inner = (lam > lam.min() + 0.35) & (lam < lam.max() - 0.35)
    np.testing.assert_allclose(B[..., inner], Bc[..., inner], rtol=2e-4, atol=1e-5 * float(B.max()))
    Be = bragg_edge_matrix(mat, grid.rotations, ang, lam, np.deg2rad(1.0), ctx=ctx, queue=queue, profile="emg")
    assert not np.allclose(B, Be)
    op = BraggEdgeTomographicOperator(mat, grid, ang, lam, My=15, Nx=14, Ny=14, ctx=ctx, queue=queue)
    ref = MatrixTomographicOperator(B=B, angles=np.deg2rad(ang) + np.pi / 2, N_Omega=12, My=15, Nx=14, Ny=14, K=6,
                                    N_seg=40, ctx=ctx, queue=queue)
    x = np.random.default_rng(5).random(op.coeff_shape).astype(np.float32)
    np.testing.assert_array_equal(op.direct(x), ref.direct(x))


def test_so3_interpolation_symmetry():
    """SO(3) interpolation: linear, and the same at symmetry-equivalent evaluation orientations (U S)."""
    import pyopencl.array as clarray
    from diffractom import OrientationSet
    from diffractom.utils.reinterpolation import build_so3_interpolation_kernel, interpolate_so3
    from diffractom.crystallography import point_groups
    ctx, queue = _context()
    g = OrientationSet.random_fundamental_zone(400, "cubic", 0.05, seed=8).matrices
    e = OrientationSet.random_fundamental_zone(50, "cubic", 0.05, seed=9).matrices
    S = point_groups.matrices("cubic")
    e2 = np.einsum("mij,jk->mik", e, S[7])                       # the same orientations, other representatives
    c = np.random.default_rng(1).random((3, len(g))).astype(np.float32)
    out = []
    for ev in (e, e2):
        ker = build_so3_interpolation_kernel(queue, g.astype(np.float32), ev.astype(np.float32),
                                             S.astype(np.float32), 0.1)
        o = clarray.zeros(queue, (3, len(e)), np.float32)
        interpolate_so3(o, clarray.to_device(queue, c), ker, queue)
        o2 = clarray.zeros(queue, (3, len(e)), np.float32)
        interpolate_so3(o2, clarray.to_device(queue, 2 * c), ker, queue)
        np.testing.assert_allclose(o2.get(), 2 * o.get(), rtol=1e-6)
        out.append(o.get())
    assert out[0].max() > 0
    np.testing.assert_allclose(out[0], out[1], rtol=1e-4, atol=1e-6 * out[0].max())
