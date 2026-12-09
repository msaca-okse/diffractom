"""pf_mode="spots": the PF matrix computed from spot lists in the products (operators/pf_spots.py). Its entries against
a NumPy evaluation of the same model, close to the sparse (quadrature) operator, the adjoint the transpose of the
forward, omega subsets as in the sparse modes, and the options it refuses."""
import numpy as np
import pytest
from scipy.special import erf


def _context():
    from conftest import cl_context
    return cl_context()


def _setup(angle_range=(0, 360), n_omega=30, eta_sign=1):
    from diffractom import Material, OrientationSet
    mat = Material.from_lattice_parameters(a=4.05, b=4.05, c=4.05, alpha=90, beta=90, gamma=90, crystal_system="cubic",
                                           wavelength_A=0.35, hkl_list=np.array([[1, 1, 1], [2, 0, 0], [2, 2, 0]]))
    cfg = {"Nx": 20, "Ny": 20, "translations": np.arange(21), "rotation_axis_position": (21 - 1) / 2 - 0.5,
           "rotation_angles": np.deg2rad(angle_range[0] + (np.arange(n_omega) + 0.5) * (angle_range[1] - angle_range[0])
                                         / n_omega),
           "rotation_motion": "continuous", "eta_angles": eta_sign * np.deg2rad((np.arange(36) + 0.5) * 10), "energy": 12.398 / 0.35,
           "eta_0_direction": [0, -1, 0]}
    np.random.seed(5)
    mats = OrientationSet.random_fundamental_zone(30, "cubic", np.deg2rad(4.0)).matrices
    return cfg, mat, mats


def _operator(pf_mode, sigma_deg=4.0, angle_range=(0, 360), n_omega=30, eta_sign=1, **kw):
    from diffractom import OrientationSet, SinglePhaseForwardOperator
    ctx, queue = _context()
    cfg, mat, mats = _setup(angle_range, n_omega, eta_sign)
    grid = OrientationSet.from_matrices(mats, np.deg2rad(sigma_deg))
    kw.setdefault("max_gb", 1e-4)
    return SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, normalized=True, pf_mode=pf_mode,
                                      sparse_batch_max=8, ctx=ctx, queue=queue, **kw)


def _reference_rows(op, ks):
    """The spot model in float64 (pf_spots.cl): PF[r, k, c, p] for the orientations ks, (R, len(ks), C, P)."""
    R, C, P, S = op.N_Omega, op.N_eta, op.N_peaks, op.N_Omega_subdivisions
    from scipy.spatial.transform import Rotation
    kd = np.asarray(op.rotation_axis, float)
    nodes = np.asarray(op.angles_subdivided, float)
    Rm = Rotation.from_rotvec(nodes[:, None] * kd).as_matrix()
    fr = [np.einsum("oij,i->oj", Rm, np.asarray(v, float)) for v in (op.eta_0_direction, op.eta_90_direction,
                                                                      op.beam_direction)]
    w = (np.full(S, 1.0 / S) if op.quad_weights_cpu is None
         else op.quad_weights_cpu.reshape(S, op.N_eta_subdivisions).sum(1).astype(float))
    st = op.axis_start_cpu
    ring = np.repeat(np.arange(P), np.diff(st))
    theta = np.asarray(op.two_theta_peaks, float)[ring] / 2
    cut = float(op.pf_cutoff_sigma) ** 2 / 2
    e_lo, de = float(op.eta_angle_range[0]), float(op.eta_angle_range[1] - op.eta_angle_range[0]) / C
    centers = e_lo + (np.arange(C) + 0.5) * de
    poles = op.poles_gpu.get().astype(float)
    out = np.zeros((R, len(ks), C, P))
    for i, k in enumerate(ks):
        sig = float(op.sigma_cpu[k])
        for a in range(op.N_axes):
            for sgn in (1.0, -1.0):
                n = sgn * poles[k, a]
                x, y, z = (f @ n for f in fr)                      # (R S,)
                psi = theta[a] + np.arcsin(np.clip(z, -1, 1))
                e = 2 * np.sin(psi / 2) ** 2 / sig ** 2
                act = e < cut
                sd = sig / np.sqrt(np.cos(theta[a]) * np.hypot(x, y))
                half = np.where(act, sd * np.sqrt(2 * np.maximum(cut - e, 0)), 0)
                d = centers[None, :] - np.arctan2(y, x)[:, None]
                d -= 2 * np.pi * np.rint(d / (2 * np.pi))
                lo = np.maximum(d - de / 2, -half[:, None])
                hi = np.minimum(d + de / 2, half[:, None])
                q = 1 / (np.sqrt(2) * sd[:, None])
                fr_ = np.where(hi > lo, erf(hi * q) - erf(lo * q), 0.0)
                v = (np.where(act, np.exp(-e), 0) * np.tile(w, R))[:, None] * sd[:, None] * fr_ * np.sqrt(np.pi / 2) / de
                out[:, i, :, ring[a]] += v.reshape(R, S, C).sum(1) * op.axis_count_cpu[a] / (8 * np.pi * sig ** 2)
    return out


def _rows(op, ks):
    """PF[:, ks] of a one-pixel operator from its forward of unit coefficients, (R, len(ks), C, P), up to the
    projection's constant factor."""
    out = []
    for k in ks:
        x = np.zeros(op.coeff_shape, np.float32)
        x[k] = 1
        out.append(op.direct(x)[:, 0])
    return np.stack(out, axis=1)


@pytest.mark.parametrize("sigma_deg", [1.0, 4.0])
def test_spot_entries_match_numpy_model(sigma_deg):
    """The kernels' entries (forward of unit coefficients on one pixel) equal the model in float64; the support window
    (chunks of NR bins, LC eta bins) loses nothing."""
    from diffractom.odf_basis import bulk_operator
    ctx, queue = _context()
    cfg, mat, mats = _setup()
    sp = bulk_operator(cfg, mat, mats, np.deg2rad(sigma_deg), pf_mode="spots", normalized=True, ctx=ctx, queue=queue)
    ks = [0, 7, 19]
    got = _rows(sp, ks)
    ref = _reference_rows(sp, ks)
    g = got.sum() / ref.sum()                                     # the one-pixel projection's factor
    assert abs(g - 1) < 0.5
    np.testing.assert_allclose(got / g, ref, rtol=0, atol=2e-5 * ref.max())


def test_spots_close_to_sparse_quadrature():
    """With a fine quadrature both are close to the same kernel: the spots differ from the sparse PF only by the
    Gaussian approximation of the eta profile."""
    rng = np.random.default_rng(3)
    a = _operator("sparse", quadrature_tol=1e-3)
    b = _operator("spots", quadrature_tol=1e-3)
    assert b.pf_mode == "spots" and len(b.batches) > 1
    x = (rng.random(a.coeff_shape) * a.support_mask()[None]).astype(np.float32)
    da, db = a.direct(x), b.direct(x)
    assert np.linalg.norm(db - da) / np.linalg.norm(da) < 5e-3


@pytest.mark.parametrize("angle_range", [(0, 360), (10, 190)])
def test_spots_adjoint_is_transpose(angle_range):
    rng = np.random.default_rng(4)
    op = _operator("spots", angle_range=angle_range)
    x = (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
    y = rng.random(op.data_shape).astype(np.float32)
    lhs = float(np.dot(op.direct(x).ravel().astype(np.float64), y.ravel()))
    rhs = float(np.dot(x.ravel().astype(np.float64), op.adjoint(y).ravel()))
    assert abs(lhs / rhs - 1) < 1e-5


def test_spots_subsets():
    """Subset forward = full forward on the subset's rows, subset adjoints transpose and sum to the full adjoint."""
    import pyopencl.array as clarray
    ctx, queue = _context()
    op = _operator("spots")
    R = op.N_Omega
    subs = op.set_omega_subsets(4)
    rng = np.random.default_rng(6)
    x = (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
    y = rng.random(op.data_shape).astype(np.float32)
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
        op.direct_cl(xd, comp, subset=m)                         # compact subset data: same values bitwise
        assert np.array_equal(comp.get(), d[s])
        a_c = clarray.empty(queue, op.coeff_shape, np.float32)
        op.adjoint_cl(clarray.to_device(queue, np.ascontiguousarray(y[s])), a_c, subset=m)
        assert np.array_equal(a_c.get(), a_m)
        lhs = float(np.dot(d[s].ravel().astype(np.float64), y[s].ravel()))
        rhs = float(np.dot(x.ravel().astype(np.float64), a_m.ravel()))
        assert abs(lhs / rhs - 1) < 1e-5
    np.testing.assert_allclose(adj_sum, adj, rtol=1e-4, atol=1e-5 * np.abs(adj).max())


@pytest.mark.parametrize("angle_range, eta_sign", [((360, 0), 1), ((0, 360), -1), ((180, 0), -1)])
def test_spots_decreasing_angles(angle_range, eta_sign):
    """A scan in the negative sense (the same rotations as increasing angles about the reversed axis) and decreasing
    eta angles (eta' = -eta about -eta_90_direction)."""
    rng = np.random.default_rng(3)
    a = _operator("sparse", angle_range=angle_range, eta_sign=eta_sign, quadrature_tol=1e-3)
    b = _operator("spots", angle_range=angle_range, eta_sign=eta_sign, quadrature_tol=1e-3)
    assert b.pf_mode == "spots"
    assert b.pf_spots.flipped == (angle_range[1] < angle_range[0]) and b.pf_spots.eta_flipped == (eta_sign < 0)
    x = (rng.random(a.coeff_shape) * a.support_mask()[None]).astype(np.float32)
    da, db = a.direct(x), b.direct(x)
    assert np.linalg.norm(db - da) / np.linalg.norm(da) < 5e-3


def _wp(K=30, seed=8):
    """window_parallax options that move the fractions: windows +-0.25 deg about the rings (8.58, 9.93, 14.04 deg),
    profile sigma 0.2 deg, positions and covariances spread over the image."""
    rng = np.random.default_rng(seed)
    c = np.array([8.58, 9.93, 14.04])
    cov = np.stack([rng.uniform(0, 4, K), rng.uniform(-1, 1, K), rng.uniform(0, 4, K)], 1)
    return dict(windows=np.deg2rad(np.stack([c - 0.25, c + 0.25], 1)), sigma=np.deg2rad(0.2), distance=300.0,
                positions=rng.uniform(0, 19, (K, 2)), covariances=cov)


@pytest.mark.parametrize("lorentz", [0.0, 0.4])
def test_spots_window_parallax_close_to_sparse(lorentz):
    """window_parallax with spots: the same window fractions as the sparse PF (one factor per orientation, bin and
    axis), so spots and sparse differ by the spot model only; the fractions change the result by far more."""
    rng = np.random.default_rng(6)
    wp = dict(_wp(), lorentz=lorentz, gamma=np.deg2rad(0.15) if lorentz else None)
    a = _operator("sparse", quadrature_tol=1e-3, window_parallax=wp)
    b = _operator("spots", quadrature_tol=1e-3, window_parallax=wp)
    c = _operator("spots", quadrature_tol=1e-3)
    assert b.pf_mode == "spots"
    x = (rng.random(a.coeff_shape) * a.support_mask()[None]).astype(np.float32)
    da, db, dc = a.direct(x), b.direct(x), c.direct(x)
    assert np.linalg.norm(db - da) / np.linalg.norm(da) < 5e-3
    assert np.linalg.norm(dc - db) / np.linalg.norm(db) > 0.05
    y = rng.random(a.data_shape).astype(np.float32)
    ga, gb = a.adjoint(y), b.adjoint(y)
    assert np.linalg.norm(gb - ga) / np.linalg.norm(ga) < 5e-3


@pytest.mark.parametrize("angle_range", [(0, 360), (10, 190)])
def test_spots_window_parallax_adjoint_is_transpose(angle_range):
    rng = np.random.default_rng(4)
    op = _operator("spots", angle_range=angle_range, window_parallax=_wp())
    x = (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
    y = rng.random(op.data_shape).astype(np.float32)
    lhs = float(np.dot(op.direct(x).ravel().astype(np.float64), y.ravel()))
    rhs = float(np.dot(x.ravel().astype(np.float64), op.adjoint(y).ravel()))
    assert abs(lhs / rhs - 1) < 1e-5


def test_spots_set_window_parallax_after_build():
    """set_window_parallax on a built spots operator recompiles the products (no stale kernels)."""
    rng = np.random.default_rng(2)
    a = _operator("spots", window_parallax=_wp())
    b = _operator("spots")
    b.set_window_parallax(**_wp())
    x = (rng.random(a.coeff_shape) * a.support_mask()[None]).astype(np.float32)
    assert np.array_equal(a.direct(x), b.direct(x))


@pytest.mark.parametrize("angle_range", [(0, 360), (10, 190)])
def test_spots_kernel_variants_agree(angle_range):
    """Every forward kernel (per bin, tiled, entry lists, entries by candidate) and adjoint kernel (per orientation,
    entry lists; window or trimmed eta loops) gives the same products, and each pair is a transpose."""
    rng = np.random.default_rng(9)
    op = _operator("spots", sigma_deg=2.0, angle_range=angle_range)
    sp = op.pf_spots
    x = (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
    y = rng.random(op.data_shape).astype(np.float32)
    ref_f = ref_a = None
    sp.edge = False
    for trim in (False, True):
        sp.trim = trim
        sp._build_kernels()
        for fv, av, scr, lsg in (("simple", "simple", 0, 64), ("tiled", "local", 0, 64), ("local", "simple", 0, 64),
                                 ("v", "local", 0, 64), ("vt", "t", 2**28, 64), ("vt", "t", 50000, 64),
                                 ("vt", "g", 2**28, 64), ("vt", "g", 50000, 4)):
            sp.fwd_variant, sp.adj_variant, sp.ls_g = fv, av, lsg   # "g" with 4 lanes: 2 y blocks, chunk blocks
            sp.scratch_bytes = scr or 2**28          # 50000 bytes: transposed rows in several blocks
            f, a = op.direct(x), op.adjoint(y)
            if ref_f is None:
                ref_f, ref_a = f, a
            np.testing.assert_allclose(f, ref_f, rtol=1e-5, atol=1e-6 * np.abs(ref_f).max())
            np.testing.assert_allclose(a, ref_a, rtol=1e-5, atol=1e-6 * np.abs(ref_a).max())
            lhs, rhs = float(np.vdot(f.astype(np.float64), y)), float(np.vdot(x.astype(np.float64), a))
            assert abs(lhs / rhs - 1) < 1e-5, (trim, fv, av)
    # one erf per bin edge (SPOTS_EDGE): the same model up to rounding, still a transpose pair
    sp.edge = True
    sp._build_kernels()
    for fv, av, scr, ty, lsg in (("vt", "t", 2**28, 40, 64), ("vt", "g", 50000, 40, 64), ("vt", "g", 2**28, 40, 4),
                                 ("vt2", "t", 2**28, 8, 64), ("vt2", "g", 50000, 8, 64)):
        if ty != sp.ty:
            sp.ty = ty                               # vt2 with 3 y tiles per work-group (My 21)
            sp._build_kernels()
            assert fv != "vt2" or sp.nyt == 3
        sp.fwd_variant, sp.adj_variant, sp.scratch_bytes, sp.ls_g = fv, av, scr, lsg
        f, a = op.direct(x), op.adjoint(y)
        np.testing.assert_allclose(f, ref_f, rtol=1e-4, atol=1e-5 * np.abs(ref_f).max())
        np.testing.assert_allclose(a, ref_a, rtol=1e-4, atol=1e-5 * np.abs(ref_a).max())
        lhs, rhs = float(np.vdot(f.astype(np.float64), y)), float(np.vdot(x.astype(np.float64), a))
        assert abs(lhs / rhs - 1) < 1e-6


def test_auto_uses_spots_when_sparse_does_not_fit():
    """pf_mode "auto": spots when not every adjoint CSR fits (before: partly generated) and when the fill fraction
    sends it to the dense path (before: dense, without omega subsets), with window_parallax too (before: partly
    generated); the old paths with the switches off. What needs the sparse PF names pf_mode='generated'."""
    import diffractom.operators.single_phase.pf_matrix as pm
    rng = np.random.default_rng(3)
    ref = _operator("spots")
    x = (rng.random(ref.coeff_shape) * ref.support_mask()[None]).astype(np.float32)
    d_ref = ref.direct(x)
    partial = {"sparse_max_gb": 1e-6, "sparse_max_fill_partial": 1.0}       # the partial store, not the dense path
    for kw in (partial, {"sparse_max_fill": 1e-9}):
        op = _operator("auto", **kw)
        assert op.pf_mode == "spots", kw
        np.testing.assert_allclose(op.direct(x), d_ref, rtol=1e-5, atol=1e-6 * np.abs(d_ref).max())
    assert _operator("auto").pf_mode == "sparse"
    wp = dict(windows=np.deg2rad([[8.0, 9.0], [9.3, 10.3], [13.5, 14.5]]), sigma=np.deg2rad(0.05), distance=1000.0)
    op = _operator("auto", window_parallax=wp, **partial)
    assert op.pf_mode == "spots"
    d_wp = _operator("spots", window_parallax=wp).direct(x)
    np.testing.assert_allclose(op.direct(x), d_wp, rtol=1e-5, atol=1e-6 * np.abs(d_wp).max())
    with pytest.raises(NotImplementedError, match="pf_mode='generated'"):
        op.adjoint_multi_cl([None], lambda *a: None)          # raises before it reads the data
    from diffractom.differentiable.absorption import AbsorptionOperator
    with pytest.raises(NotImplementedError, match="pf_mode='generated'"):
        AbsorptionOperator(op)
    pm.AUTO_SPOTS = pm.AUTO_SPOTS_DENSE = False
    try:
        assert _operator("auto", **partial).pf_mode == "generated"
        assert _operator("auto", window_parallax=wp, **partial).pf_mode == "generated"
        assert _operator("auto", sparse_max_fill=1e-9).pf_mode == "dense"
    finally:
        pm.AUTO_SPOTS = pm.AUTO_SPOTS_DENSE = True


def test_auto_spots_and_pf_rebuild():
    """set_pf_parameters on an operator that pf_mode "auto" made sparse stays sparse with a budget that would give
    spots (PFGradient needs it); one that auto made spots rebuilds spots for the new widths."""
    from diffractom.differentiable.update import set_pf_parameters
    op = _operator("auto")
    assert op.pf_mode == "sparse"
    op._pf_build.update(max_gb=1e-6, max_fill_partial=1.0)
    op._pf_budget_auto = False
    set_pf_parameters(op, sigma=op.sigma_cpu * 1.5)
    assert op.pf_mode in ("sparse", "generated")
    op = _operator("auto", sparse_max_gb=1e-6, sparse_max_fill_partial=1.0)
    assert op.pf_mode == "spots"
    s0 = op.pf_spots.n_chunks
    set_pf_parameters(op, sigma=op.sigma_cpu * 1.5)
    assert op.pf_mode == "spots" and op.pf_spots.n_chunks >= s0


def test_auto_uses_spots_for_wide_kernels():
    """pf_mode "auto" with a sparse PF that fits: spots when the median kernel is at least AUTO_SPOTS_ETA_BINS eta bins
    wide (here 4 deg kernels on 10 deg bins: 0.4 bins; the threshold lowered for the test), sparse below it or with
    AUTO_SPOTS_WIDE off; a rebuild keeps spots."""
    import diffractom.operators.single_phase.pf_matrix as pm
    from diffractom.differentiable.update import set_pf_parameters
    op = _operator("auto")
    assert op.pf_mode == "sparse" and abs(op.kernel_eta_bins() - 0.4) < 1e-6
    t0 = pm.AUTO_SPOTS_ETA_BINS
    pm.AUTO_SPOTS_ETA_BINS = 0.39
    try:
        op = _operator("auto")
        assert op.pf_mode == "spots"
        set_pf_parameters(op, sigma=op.sigma_cpu * 0.5)       # narrower than the threshold: stays spots in a fit
        assert op.pf_mode == "spots"
        pm.AUTO_SPOTS_WIDE = False
        assert _operator("auto").pf_mode == "sparse"
    finally:
        pm.AUTO_SPOTS_ETA_BINS, pm.AUTO_SPOTS_WIDE = t0, True
