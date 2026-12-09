"""The pieces of the rock-fit pipeline: OSEMPoisson, em_scales, PoissonTerm / evaluation.poisson_deviance,
LocalSupport.from_coefficients and OrientationRefiner (small problems of test_subsets)."""
import numpy as np
import pytest

from test_subsets import _context, _local_operator, _operator


def _data(op, rng, density=0.1, gain=0.05):
    x_true = (rng.random(op.coeff_shape) * (rng.random(op.coeff_shape) < density)).astype(np.float32)
    if getattr(op, "coefficient_layout", "dense") == "dense":
        x_true *= op.support_mask()[None]
    b = (rng.poisson(op.direct(x_true) / gain) * gain).astype(np.float32)
    return x_true, b


def test_local_support_from_coefficients():
    from diffractom.experimental import LocalSupport
    c = np.zeros((4, 5, 6), np.float32)
    c[0, 1, 1], c[1, 1, 1], c[2, 1, 1], c[3, 1, 1] = 1.0, 0.5, 0.05, 0.2
    c[2, 3, 4] = 2.0
    s = LocalSupport.from_coefficients(c, top=2, rel=0.0, dilate=0)
    assert sorted(zip(s.k.tolist(), s.iy.tolist(), s.ix.tolist())) == [(0, 1, 1), (1, 1, 1), (2, 3, 4)]
    s = LocalSupport.from_coefficients(c, top=4, rel=0.15, dilate=0, chunk_elems=8)   # chunks of 2 voxels
    assert sorted(zip(s.k.tolist(), s.iy.tolist(), s.ix.tolist())) == [(0, 1, 1), (1, 1, 1), (2, 3, 4), (3, 1, 1)]
    s = LocalSupport.from_coefficients(c, top=1, dilate=1)
    assert s.n_pairs == 10   # two discs of radius 1 (5 voxels each)
    s = LocalSupport.from_coefficients(c, top=4, dilate=0, min_voxel=0.6)   # voxel (1, 1): largest 1.0 < 0.6 x 2.0
    assert sorted(zip(s.k.tolist(), s.iy.tolist(), s.ix.tolist())) == [(2, 3, 4)]


def test_poisson_term_matches_host_deviance():
    import pyopencl.array as clarray
    from diffractom.evaluation import block_split, poisson_deviance
    from diffractom.optimization import PoissonTerm
    ctx, queue = _context()
    rng = np.random.default_rng(1)
    shape = (10, 7, 12)
    mu = rng.uniform(0.0, 3.0, shape).astype(np.float32)
    mu[0, 0, :3] = -0.5
    b = rng.poisson(np.maximum(mu, 0) + 0.2).astype(np.float32)
    w = (rng.random(12) > 0.2).astype(np.float32)
    g = rng.uniform(0.5, 2.0, (7, 12)).astype(np.float32)
    bg = np.full(12, 0.2, np.float32)
    fit = block_split(10, block=2, period=5, held=1)
    pt = PoissonTerm(queue, shape, b, w, g, bg, fit)
    f_gpu = pt.deviance(clarray.to_device(queue, mu))
    f_host = poisson_deviance(b, mu, gain=g, weights=w, background=bg, rows=fit)
    assert f_gpu == pytest.approx(f_host, rel=1e-5)
    n = pt.n_points()
    assert poisson_deviance(b, mu, gain=g, weights=w, background=bg, rows=fit, per_point=True) == \
        pytest.approx(f_host / n, rel=1e-12)


def test_osem_reaches_the_minimiser():
    """OSEM (4 subsets) and MLEM lower the deviance to near the FISTAPoisson minimum; final_f agrees with
    evaluation.poisson_deviance."""
    import pyopencl.array as clarray
    from diffractom import FISTA, OSEM, Poisson
    from diffractom.evaluation import poisson_deviance
    ctx, queue = _context()
    op = _operator(ctx, queue, "sparse")
    rng = np.random.default_rng(7)
    _, b = _data(op, rng)
    gain = 0.05
    ref = FISTA(op, Poisson(b, gain=gain))
    ref.run(3000, x0=clarray.zeros(queue, op.coeff_shape, np.float32))
    f_ref = ref.final_stats["final_f"]
    em = OSEM(op, Poisson(b, gain=gain), subsets=4)
    x = em.run(200, diagnostics_interval=50)
    f = [s["f"] for s in em.iter_stats if "f" in s]
    print("f_ref", f_ref, "OSEM", f)
    assert all(np.diff(f) <= 1e-6 * f[0])
    assert em.final_f <= f_ref * 1.03   # OSEM cycles near the minimum (2 % above it here)
    assert x.min() >= 0
    assert (x * ~op.support_mask()[None]).max() == 0
    assert em.final_f == pytest.approx(poisson_deviance(b, op.direct(x), gain=gain), rel=1e-4)
    ml = OSEM(op, Poisson(b, gain=gain), subsets=None)
    ml.run(50, x0=x.copy(), start_floor=0, diagnostics_interval=50)
    print("MLEM from OSEM", ml.final_f)
    assert ml.final_f <= em.final_f * (1 + 1e-4)


def test_osem_ignores_held_out_angles():
    """Angles in no subset (held out) do not change the fit, and the deviance counts the fitted angles only."""
    from diffractom import OSEM, Poisson
    from diffractom.evaluation import block_split, interleaved_subsets, poisson_deviance
    ctx, queue = _context()
    op = _operator(ctx, queue, "sparse")
    rng = np.random.default_rng(2)
    _, b = _data(op, rng)
    fit = block_split(op.data_shape[0], block=3, period=5, held=2)
    subs = interleaved_subsets(fit, 3)
    b2 = b.copy()
    b2[~fit] = rng.uniform(0, 10, b2[~fit].shape)
    xs = []
    for bb in (b, b2):
        em = OSEM(op, Poisson(bb, gain=0.05), subsets=subs, seed=4)
        xs.append(em.run(20, diagnostics_interval=0))
    np.testing.assert_array_equal(xs[0], xs[1])
    assert em.final_f == pytest.approx(poisson_deviance(b2, op.direct(xs[1]), gain=0.05, rows=fit), rel=1e-4)


def test_osem_local_basis():
    from diffractom import OSEM, Poisson
    ctx, queue = _context()
    op = _local_operator(ctx, queue, "sparse")
    rng = np.random.default_rng(7)
    _, b = _data(op, rng, density=0.3)
    em = OSEM(op, Poisson(b, gain=0.05), subsets=4)
    x = em.run(60, diagnostics_interval=20)
    f = [s["f"] for s in em.iter_stats if "f" in s]
    print("local OSEM", f)
    assert f[-1] < f[0]
    allowed = op.coefficient_mask() > 0
    assert x[~allowed].max(initial=0) == 0 and x[allowed].max() > 0


def test_em_scales_recovers_scales():
    """Two components with one scale per (component, channel), and with tied channel scales."""
    from diffractom import em_scales
    ctx, queue = _context()
    op = _operator(ctx, queue, "sparse")
    rng = np.random.default_rng(3)
    x1 = (rng.random(op.coeff_shape) * (rng.random(op.coeff_shape) < 0.1) * op.support_mask()[None]).astype(np.float32)
    x2 = (rng.random(op.coeff_shape) * (rng.random(op.coeff_shape) < 0.1) * op.support_mask()[None]).astype(np.float32)
    P1, P2 = op.direct(x1), op.direct(x2)
    n_seg = op.N_seg
    ch = (np.arange(n_seg) % 3).reshape(op.data_shape[2:])   # 3 channels (e.g. the rings), per (eta, ring)
    a_true = np.array([[1.5, 0.7, 1.0], [0.4, 2.0, 1.2]])
    gain = 0.002
    mu = a_true[0, ch] * P1 + a_true[1, ch] * P2 + 0.01
    b = (rng.poisson(mu / gain) * gain).astype(np.float32)
    a = em_scales(queue, [P1, P2], b, channels=ch, gain=gain, background=np.full(n_seg, 0.01, np.float32),
                  niter=300, tol=1e-7)
    print("scales", a)
    np.testing.assert_allclose(a, a_true, rtol=0.03)
    # tied: one factor per channel for both components (their ratio fixed at a0)
    t_true = np.array([1.3, 0.8, 1.0])
    mu = t_true[ch] * (P1 + 2 * P2)
    b = (rng.poisson(mu / gain) * gain).astype(np.float32)
    import pyopencl.array as clarray
    a = em_scales(queue, [clarray.to_device(queue, P1), P2], clarray.to_device(queue, b), channels=ch, ties=[0, 0],
                  a0=np.array([[1.0] * 3, [2.0] * 3]), gain=gain, niter=300, tol=1e-7)
    np.testing.assert_allclose(a[1] / a[0], 2.0, rtol=1e-6)
    np.testing.assert_allclose(a[0], t_true, rtol=0.03)


def test_orientation_refiner_recovers_orientations():
    """Orientations perturbed by 0.3 deg move back towards the truth and the deviance falls."""
    from scipy.spatial.transform import Rotation
    from diffractom import OSEM, Poisson
    from diffractom.differentiable import OrientationRefiner, set_pf_parameters
    ctx, queue = _context()
    op = _operator(ctx, queue, "sparse")
    rng = np.random.default_rng(11)
    x_true, b = _data(op, rng, density=0.15, gain=0.01)
    U_true = np.asarray(op.grid_rot_cpu, np.float64).copy()
    d = rng.normal(size=(op.K, 3))
    d *= np.radians(0.3) / np.linalg.norm(d, axis=1, keepdims=True)
    set_pf_parameters(op, rotations=Rotation.from_rotvec(d).as_matrix() @ U_true)

    def mis_deg():
        R = np.asarray(op.grid_rot_cpu) @ U_true.transpose(0, 2, 1)
        return np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec(), axis=1))

    def solve(x):
        return OSEM(op, Poisson(b, gain=0.01), subsets=4).run(20, x0=x, diagnostics_interval=0)

    x = solve(np.zeros(op.coeff_shape, np.float32))
    m0 = mis_deg()
    ref = OrientationRefiner(op, b, gain=0.01, sigma_min=np.deg2rad(0.5))
    f0 = ref.loss(x)
    x = ref.run(x, solve, 4, verbose=True)
    m1 = mis_deg()
    used = x_true.reshape(op.K, -1).sum(axis=1) > 0
    print("misorientation median", np.median(m0[used]), "->", np.median(m1[used]), "f", f0, "->", ref.history[-1]["f_fit"])
    assert ref.history[-1]["f_fit"] < f0
    assert np.median(m1[used]) < 0.5 * np.median(m0[used])


def test_orientation_refiner_takes_the_loss():
    """OrientationRefiner(op, Poisson loss) steps exactly as with the data, gain, weights and fitted rows given one by
    one; sigma_min "auto" is the smallest width the operator's quadrature integrates within its tolerance."""
    from diffractom import Poisson
    from diffractom.differentiable import OrientationRefiner, set_pf_parameters
    from diffractom.differentiable.refine import quadrature_sigma_min
    from diffractom.operators.quadrature import cut_share
    ctx, queue = _context()
    op = _operator(ctx, queue, "sparse")
    rng = np.random.default_rng(5)
    x_true, b = _data(op, rng, density=0.15, gain=0.01)
    rows = np.arange(op.data_shape[0]) % 3 != 0
    U0, s0 = np.asarray(op.grid_rot_cpu).copy(), np.asarray(op.sigma_cpu).copy()
    steps = []
    for make in (lambda: OrientationRefiner(op, Poisson(b, gain=0.01, rows=rows), sigma_min=np.deg2rad(0.5)),
                 lambda: OrientationRefiner(op, b, gain=0.01, fit_rows=rows, sigma_min=np.deg2rad(0.5))):
        set_pf_parameters(op, rotations=U0, sigma=s0)
        info = make().step(x_true)
        steps.append((info["f0"], info["f"], np.asarray(op.grid_rot_cpu).copy()))
    assert steps[0][0] == steps[1][0] and steps[0][1] == steps[1][1] and np.array_equal(steps[0][2], steps[1][2])
    with pytest.raises(ValueError):
        OrientationRefiner(op, Poisson(b), gain=0.01)


def test_orientation_refiner_sets_the_quadrature():
    """sigma_min "auto": the floor is a quarter of the smaller bin width; an operator whose rule does not
    integrate kernels that narrow gets one that does (set_quadrature), and then computes exactly what an operator
    built with that rule computes, also after a step."""
    from diffractom import Poisson
    from diffractom.differentiable import OrientationRefiner, set_pf_parameters
    from diffractom.differentiable.refine import quadrature_sigma_min, width_floor
    ctx, queue = _context()
    op = _operator(ctx, queue, "sparse", quadrature="midpoint")
    rng = np.random.default_rng(6)
    x_true, b = _data(op, rng, density=0.15, gain=0.01)
    floor = width_floor(op)
    assert np.isclose(floor, np.radians(2.5))            # bins 12 deg (rotation) x 10 deg (azimuth)
    assert quadrature_sigma_min(op) > floor
    ref = OrientationRefiner(op, Poisson(b, gain=0.01))
    assert not op.quadrature.is_midpoint and quadrature_sigma_min(op) <= floor
    assert np.isclose(ref.sigma_min, floor)
    fresh = _operator(ctx, queue, "sparse", quadrature=op.quadrature)
    np.testing.assert_allclose(op.direct(x_true), fresh.direct(x_true), rtol=1e-5, atol=1e-6)
    ref.step(x_true)
    set_pf_parameters(fresh, rotations=np.asarray(op.grid_rot_cpu).reshape(-1, 3, 3), sigma=np.asarray(op.sigma_cpu))
    np.testing.assert_allclose(op.direct(x_true), fresh.direct(x_true), rtol=1e-5, atol=1e-6)
    y = rng.random(op.data_shape).astype(np.float32)
    np.testing.assert_allclose(op.adjoint(y), fresh.adjoint(y), rtol=1e-5, atol=1e-5)


def test_rebuild_of_a_sparse_operator_stays_sparse():
    """set_pf_parameters on an operator whose "auto" PF mode resolved to sparse: kernels widened until the fill
    exceeds the dense threshold keep the sparse path (stored or generated) and compute what a sparse operator built
    with those kernels computes (the dense path has no batch buffer there, and PFGradient needs the sparse one)."""
    import diffractom.operators.single_phase.pf_matrix as pm
    from diffractom.differentiable import set_pf_parameters
    ctx, queue = _context()
    narrow = np.full(30, np.radians(1.0))
    wide = np.full(30, np.radians(12.0))
    # with spots on, auto resolves this operator to spots (its fill is above 10 %) and a rebuild keeps spots
    op = _operator(ctx, queue, "auto", sparse_max_fill=0.1, sparse_max_fill_partial=0.05)
    assert op.pf_mode == "spots"
    set_pf_parameters(op, sigma=narrow)
    assert op.pf_mode == "spots"
    set_pf_parameters(op, sigma=wide)
    assert op.pf_mode == "spots"
    flags = pm.AUTO_SPOTS, pm.AUTO_SPOTS_DENSE
    pm.AUTO_SPOTS = pm.AUTO_SPOTS_DENSE = False               # the sparse path (spots off): as before
    try:
        op = _operator(ctx, queue, "auto", sparse_max_fill=0.1, sparse_max_fill_partial=0.05)
        set_pf_parameters(op, sigma=narrow)                   # the auto decision at a low fill: sparse
        assert op.pf_mode != "dense"
        set_pf_parameters(op, sigma=wide)                     # a fill far above 10 %: still sparse
        assert op.pf_mode not in ("dense", "spots")
    finally:
        pm.AUTO_SPOTS, pm.AUTO_SPOTS_DENSE = flags
    ref = _operator(ctx, queue, "generated")
    set_pf_parameters(ref, sigma=wide)
    rng = np.random.default_rng(8)
    x = (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
    np.testing.assert_allclose(op.direct(x), ref.direct(x), rtol=1e-5, atol=1e-6)


def test_em_scales_matches_host_update():
    """One EM step of em_scales (GPU block sums) equals the update computed on the host in float64."""
    from diffractom import em_scales
    ctx, queue = _context()
    rng = np.random.default_rng(11)
    shape = (13, 9, 24)
    P = [rng.random(shape).astype(np.float32) for _ in range(3)]
    b = rng.poisson(5 * (P[0] + 0.5 * P[1] + 2 * P[2])).astype(np.float32)
    ch = np.arange(shape[2]) % 4
    w = rng.random(shape[2]).astype(np.float32)
    rows = np.arange(shape[0]) % 3 != 1
    a0 = rng.uniform(0.5, 1.5, (3, 4))
    a = em_scales(queue, P, b, channels=ch, a0=a0, weights=w, rows=rows, niter=1, eps_counts=1e-3)
    Pd = np.stack(P).astype(np.float64)[:, rows]
    mu = np.maximum(np.einsum("js,jrys->rys", a0[:, ch], Pd), 0) + 1e-3
    ratio = (w * b[rows] / mu)
    ref = np.empty_like(a0)
    for j in range(3):
        nu = np.bincount(ch, weights=(Pd[j] * ratio).sum(axis=(0, 1)), minlength=4)
        de = np.bincount(ch, weights=(Pd[j] * w).sum(axis=(0, 1)), minlength=4)
        ref[j] = a0[j] * nu / de
    np.testing.assert_allclose(a, ref, rtol=2e-5)


def test_operator_memory_defaults():
    """max_gb None: 2 GB (a quarter of the device memory below 8 GB); reserve_coefficient_arrays "auto": 3 for
    coefficients this small; explicit values are kept."""
    from diffractom import SinglePhaseForwardOperator
    from diffractom.operators.single_phase_forward_operator import default_batch_gb
    ctx, queue = _context()
    ref = _operator(ctx, queue, "sparse")
    op = SinglePhaseForwardOperator(cfg=dict(ref.cfg), material=ref.material, grid=ref.grid, normalized=True,
                                    pf_mode="sparse", ctx=ctx, queue=queue)
    assert op.pf_batch_max_gb == default_batch_gb(queue.device) == min(2.0, 0.25 * queue.device.global_mem_size / 1024**3)
    assert op.reserve_coefficient_arrays == 3
    op2 = SinglePhaseForwardOperator(cfg=dict(ref.cfg), material=ref.material, grid=ref.grid, max_gb=0.5,
                                     normalized=True, pf_mode="sparse", reserve_coefficient_arrays=0, ctx=ctx, queue=queue)
    assert op2.pf_batch_max_gb == 0.5 and op2.reserve_coefficient_arrays == 0
    with pytest.raises(ValueError):
        SinglePhaseForwardOperator(cfg=dict(ref.cfg), material=ref.material, grid=ref.grid, normalized=True,
                                   pf_mode="sparse", reserve_coefficient_arrays="many", ctx=ctx, queue=queue)
    x = np.random.default_rng(0).random(op.coeff_shape).astype(np.float32)
    assert np.allclose(op.direct(x), ref.direct(x), rtol=1e-5, atol=1e-6)   # other batches, the same operator


def test_orientation_refiner_run_defaults():
    """run(x) without solve and n_steps: SPDHG epochs of the refiner's loss between the steps, until the fitted
    deviance falls by less than tol twice in a row; n_steps fixes the count; the callback sees every step."""
    from scipy.spatial.transform import Rotation
    from diffractom import SPDHG, Poisson
    from diffractom.differentiable import OrientationRefiner, set_pf_parameters
    ctx, queue = _context()
    op = _operator(ctx, queue, "sparse")
    rng = np.random.default_rng(12)
    x_true, b = _data(op, rng, density=0.15, gain=0.01)
    U0, s0 = np.asarray(op.grid_rot_cpu, np.float64).copy(), np.asarray(op.sigma_cpu).copy()
    d = rng.normal(size=(op.K, 3))
    d *= np.radians(0.3) / np.linalg.norm(d, axis=1, keepdims=True)
    U1 = Rotation.from_rotvec(d).as_matrix() @ U0
    loss = Poisson(b, gain=0.01)
    set_pf_parameters(op, rotations=U1)
    x0 = SPDHG(op, loss).run(20)
    ref = OrientationRefiner(op, loss, sigma_min=np.deg2rad(0.5))
    seen, f_start = [], ref.loss(x0)
    ref.run(x0, tol=1e-3, max_steps=12, callback=lambda step, x: seen.append(step))
    h = ref.history
    assert seen == [i["step"] for i in h] == list(range(1, len(h) + 1))
    assert h[-1]["f_fit"] < f_start
    small = [i["decrease"] < 1e-3 for i in h]
    if len(h) < 12:                                       # stopped by the rule: the last two decreases are small
        assert small[-1] and small[-2]
    assert not any(a and b for a, b in zip(small[:-2], small[1:-1]))   # and it did not stop earlier
    set_pf_parameters(op, rotations=U1, sigma=s0)
    ref2 = OrientationRefiner(op, loss, sigma_min=np.deg2rad(0.5))
    ref2.run(x0, n_steps=3, tol=1.0)                      # a fixed count ignores the rule
    assert len(ref2.history) == 3
    with pytest.raises(ValueError):
        OrientationRefiner(op, b, gain=0.01, sigma_min=np.deg2rad(0.5)).run(x0)   # no Poisson loss: solve= needed
