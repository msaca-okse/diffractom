"""pf_mode="spots" for LocalSinglePhaseForwardOperator: the strips scattered into a transposed sinogram for the spot
forward product, the spot adjoint written straight into the strips. Close to the sparse local operator (the spot model's
eta profile), the adjoint the transpose of the forward, omega subsets as in the sparse modes, the default unchanged,
and what it refuses."""
import numpy as np
import pytest


def _context():
    from conftest import cl_context
    return cl_context()


def _local(pf_mode, angle_deg=(0, 360), split_patches=True, max_gb=1e-4, eta_sign=1, **kw):
    """Every orientation in one or two discs of a 20 x 20 grid (two discs: split into two patches)."""
    from diffractom import Material, OrientationSet
    from diffractom.experimental import LocalSinglePhaseForwardOperator, LocalSupport
    ctx, queue = _context()
    mat = Material.from_lattice_parameters(a=4.05, b=4.05, c=4.05, alpha=90, beta=90, gamma=90, crystal_system="cubic",
                                           wavelength_A=0.35, hkl_list=np.array([[1, 1, 1], [2, 0, 0], [2, 2, 0]]))
    a0, a1 = angle_deg
    cfg = {"Nx": 20, "Ny": 20, "translations": np.arange(21), "rotation_axis_position": (21 - 1) / 2 - 0.5,
           "rotation_angles": np.deg2rad(a0 + (np.arange(30) + 0.5) * (a1 - a0) / 30), "rotation_motion": "continuous",
           "eta_angles": eta_sign * np.deg2rad((np.arange(36) + 0.5) * 10), "energy": 12.398 / 0.35, "eta_0_direction": [0, -1, 0]}
    np.random.seed(5)
    grid = OrientationSet.random_fundamental_zone(30, "cubic", np.deg2rad(4.0))
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[:20, :20]
    mask = np.zeros((30, 20, 20), bool)
    for k in range(30):
        for _ in range(1 + k % 2):
            cy, cx, r = rng.uniform(3, 17), rng.uniform(3, 17), rng.uniform(1.5, 4)
            mask[k] |= (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    kw.setdefault("sparse_batch_max", 8)
    return LocalSinglePhaseForwardOperator(cfg, mat, grid, max_gb, support=LocalSupport.from_mask(mask),
                                           normalized=True, pf_mode=pf_mode, split_patches=split_patches, ctx=ctx,
                                           queue=queue, **kw)


def _x(op, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random(op.coeff_shape) * op.coefficient_mask()).astype(np.float32)


@pytest.mark.parametrize("angle_deg, eta_sign", [((0, 360), 1), ((360, 0), 1), ((10, 190), 1), ((180.5, 0.5), -1)])
def test_local_spots_close_to_sparse(angle_deg, eta_sign):
    """Same model up to the spots' eta profile (fine quadrature for the sparse one); several batches, split patches;
    decreasing rotation and eta angles too (NWA 7034 slice 36: both)."""
    a = _local("sparse", angle_deg, eta_sign=eta_sign, quadrature_tol=1e-3)
    b = _local("spots", angle_deg, eta_sign=eta_sign, quadrature_tol=1e-3)
    assert b.pf_mode == "spots" and len(b.batches) > 1 and b.n_patches > b.K
    x = _x(a)
    da, db = a.direct(x), b.direct(x)
    assert np.linalg.norm(db - da) / np.linalg.norm(da) < 5e-3
    y = np.random.default_rng(1).random(a.data_shape).astype(np.float32)
    ga, gb = a.adjoint(y), b.adjoint(y)
    assert np.linalg.norm(gb - ga) / np.linalg.norm(ga) < 5e-3
    assert np.all(gb[np.asarray(b.coefficient_mask()) == 0] == 0)


@pytest.mark.parametrize("split", [True, False])
def test_local_spots_adjoint_is_transpose(split):
    op = _local("spots", split_patches=split)
    x = _x(op, 2)
    y = np.random.default_rng(4).random(op.data_shape).astype(np.float32)
    lhs = float(np.dot(op.direct(x).ravel().astype(np.float64), y.ravel()))
    rhs = float(np.dot(x.astype(np.float64), op.adjoint(y).astype(np.float64)))
    assert abs(lhs / rhs - 1) < 1e-5


def test_local_spots_batches_do_not_matter():
    """One batch or many: the same products (up to float summation order)."""
    a = _local("spots", sparse_batch_max=4)
    b = _local("spots", sparse_batch_max=64, max_gb=1.0)
    assert len(a.batches) > 1 and len(b.batches) == 1
    x = _x(a, 3)
    np.testing.assert_allclose(b.direct(x), a.direct(x), rtol=1e-4, atol=1e-6 * np.abs(a.direct(x)).max())
    y = np.random.default_rng(5).random(a.data_shape).astype(np.float32)
    np.testing.assert_allclose(b.adjoint(y), a.adjoint(y), rtol=1e-4, atol=1e-6 * np.abs(a.adjoint(y)).max())


def test_local_spots_subsets():
    """Subset rows = full rows, compact subset data bitwise the same, subset adjoints transpose and sum to the full."""
    import pyopencl.array as clarray
    ctx, queue = _context()
    op = _local("spots")
    R = op.N_Omega
    subs = op.set_omega_subsets(4)
    x = _x(op, 6)
    y = np.random.default_rng(6).random(op.data_shape).astype(np.float32)
    xd, yd = clarray.to_device(queue, x), clarray.to_device(queue, y)
    full, adj = op.direct(x), op.adjoint(y)
    adj_sum = np.zeros_like(adj)
    for m, s in enumerate(subs):
        d = clarray.to_device(queue, np.full(op.data_shape, -7.0, np.float32))
        op.direct_cl(xd, d, subset=m)
        d = d.get()
        np.testing.assert_allclose(d[s], full[s], rtol=1e-5, atol=1e-6 * np.abs(full).max())
        assert np.all(d[np.setdiff1d(np.arange(R), s)] == -7.0)
        a_m = clarray.empty(queue, op.coeff_shape, np.float32)
        op.adjoint_cl(yd, a_m, subset=m)
        a_m = a_m.get()
        adj_sum += a_m
        comp = clarray.to_device(queue, np.full(op.subset_data_shape(m), -7.0, np.float32))
        op.direct_cl(xd, comp, subset=m)
        assert np.array_equal(comp.get(), d[s])
        a_c = clarray.empty(queue, op.coeff_shape, np.float32)
        op.adjoint_cl(clarray.to_device(queue, np.ascontiguousarray(y[s])), a_c, subset=m)
        assert np.array_equal(a_c.get(), a_m)
        lhs = float(np.dot(d[s].ravel().astype(np.float64), y[s].ravel()))
        rhs = float(np.dot(x.astype(np.float64), a_m.astype(np.float64)))
        assert abs(lhs / rhs - 1) < 1e-5
    np.testing.assert_allclose(adj_sum, adj, rtol=1e-4, atol=1e-5 * np.abs(adj).max())


def test_local_default_is_not_spots():
    """pf_mode "auto" of the local operator never picks spots (opt-in only)."""
    op = _local("auto", max_gb=1e-6)
    assert op.pf_mode in ("sparse", "generated") and op.pf_spots is None


def test_local_spots_refuses():
    with pytest.raises(ValueError):
        _local("dense")


def test_local_spots_window_parallax_close_to_sparse():
    """window_parallax (default positions: the support's centroids and spreads) with spots: close to the sparse local
    operator, the fractions matter, the adjoint is the transpose."""
    c = np.array([8.58, 9.93, 14.04])
    wp = dict(windows=np.deg2rad(np.stack([c - 0.25, c + 0.25], 1)), sigma=np.deg2rad(0.2), distance=300.0)
    a = _local("sparse", quadrature_tol=1e-3, window_parallax=wp)
    b = _local("spots", quadrature_tol=1e-3, window_parallax=wp)
    p = _local("spots", quadrature_tol=1e-3)
    x = _x(a)
    da, db, dp = a.direct(x), b.direct(x), p.direct(x)
    assert np.linalg.norm(db - da) / np.linalg.norm(da) < 5e-3
    assert np.linalg.norm(dp - db) / np.linalg.norm(db) > 0.05
    y = np.random.default_rng(1).random(a.data_shape).astype(np.float32)
    ga, gb = a.adjoint(y), b.adjoint(y)
    assert np.linalg.norm(gb - ga) / np.linalg.norm(ga) < 5e-3
    lhs = float(np.dot(db.ravel().astype(np.float64), y.ravel()))
    rhs = float(np.dot(x.astype(np.float64), gb.astype(np.float64)))
    assert abs(lhs / rhs - 1) < 1e-5
