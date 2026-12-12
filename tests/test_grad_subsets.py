"""PFGradient(subset=m) (2026-12-11): the gradient over one angle subset from compact residual and curvature arrays;
over a partition of the angles the subsets sum to the full gradient (pf_mode "sparse" and "spots")."""
import numpy as np
import pytest

from test_subsets import _context, _operator


@pytest.mark.parametrize("mode", ["sparse", "spots"])
def test_subset_gradients_sum_to_the_full_one(mode):
    from diffractom.differentiable import PFGradient
    ctx, queue = _context()
    op = _operator(ctx, queue, mode)
    rng = np.random.default_rng(5)
    c = (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
    r = rng.normal(size=op.data_shape).astype(np.float32)
    cu = rng.random(op.data_shape).astype(np.float32)
    g = PFGradient(op, hessian=True)
    groups = ("rot", "sigma", "eta_offset", "axis_tilt")
    full = g(c, r, groups=groups, curv=cu)
    subs = op.set_omega_subsets(4)
    acc = None
    for m, s in enumerate(subs):
        gm = g(c, np.ascontiguousarray(r[s]), groups=groups, curv=np.ascontiguousarray(cu[s]), subset=m)
        acc = gm if acc is None else {k: acc[k] + gm[k] for k in acc}
    for k in ("rot", "sigma", "hess", "eta_offset", "axis_tilt"):
        a, b = np.asarray(full[k], np.float64), np.asarray(acc[k], np.float64)
        assert np.allclose(a, b, rtol=1e-4, atol=1e-4 * np.abs(a).max()), k


def test_refiner_subsets_steps_as_the_full_refiner():
    """OrientationRefiner(subsets=4): the same Gauss-Newton step (deviances and moves to float rounding) with compact
    buffers; with SparseCounts data its default refit runs SparseSPDHG."""
    from diffractom import SPDHG, Poisson
    from diffractom.differentiable import OrientationRefiner, set_pf_parameters
    from diffractom.evaluation import block_split
    from diffractom.optimization.sparse_counts import SparseCounts
    from test_rock_pipeline import _data
    from test_refine_memory import _rotated
    ctx, queue = _context()
    op = _operator(ctx, queue, "sparse")
    rng = np.random.default_rng(12)
    _, b = _data(op, rng, density=0.15, gain=0.01)
    U0, s0 = np.asarray(op.grid_rot_cpu, np.float64).copy(), np.asarray(op.sigma_cpu).copy()
    U1 = _rotated(op, rng)
    loss = Poisson(b, gain=0.01, rows=block_split(op.N_Omega))
    infos, xs = [], []
    for subsets in (None, 4):
        set_pf_parameters(op, rotations=U1, sigma=s0)
        x0 = SPDHG(op, loss).run(10)
        ref = OrientationRefiner(op, loss, sigma_min=np.deg2rad(0.5), subsets=subsets)
        infos.append(ref.step(x0))
        xs.append((np.asarray(op.grid_rot_cpu).copy(), np.asarray(op.sigma_cpu).copy()))
    a, c = infos
    assert abs(a["f0"] - c["f0"]) <= 1e-5 * a["f0"] and abs(a["f"] - c["f"]) <= 1e-5 * a["f"]
    assert a["alpha"] == c["alpha"]
    assert np.allclose(xs[0][0], xs[1][0], atol=1e-5) and np.allclose(xs[0][1], xs[1][1], rtol=1e-4)
    set_pf_parameters(op, rotations=U1, sigma=s0)
    sl = Poisson(SparseCounts.from_dense(b), gain=0.01, rows=block_split(op.N_Omega))
    x0 = SPDHG(op, sl).run(10)
    ref = OrientationRefiner(op, sl, sigma_min=np.deg2rad(0.5), subsets=4)
    f_before = ref.loss(x0)
    x1 = ref.run(x0, n_steps=2, epochs=5)
    assert ref.loss(x1) < f_before
    set_pf_parameters(op, rotations=U0, sigma=s0)


def test_refiner_osem_refit():
    """OrientationRefiner.run(refit="osem"): OSEM refits between the Gauss-Newton steps (dense and SparseCounts
    data); the deviance falls; refit= with solve= raises."""
    from diffractom import OSEM, Poisson
    from diffractom.differentiable import OrientationRefiner, set_pf_parameters
    from diffractom.evaluation import block_split
    from diffractom.optimization.sparse_counts import SparseCounts
    from test_rock_pipeline import _data
    from test_refine_memory import _rotated
    ctx, queue = _context()
    op = _operator(ctx, queue, "sparse")
    rng = np.random.default_rng(13)
    _, b = _data(op, rng, density=0.15, gain=0.01)
    U0, s0 = np.asarray(op.grid_rot_cpu, np.float64).copy(), np.asarray(op.sigma_cpu).copy()
    U1 = _rotated(op, rng)
    for data, subsets in ((b, None), (SparseCounts.from_dense(b), 4)):
        set_pf_parameters(op, rotations=U1, sigma=s0)
        loss = Poisson(data, gain=0.01, rows=block_split(op.N_Omega))
        x0 = OSEM(op, loss, subsets=4).run(10)
        ref = OrientationRefiner(op, loss, sigma_min=np.deg2rad(0.5), subsets=subsets)
        f_before = ref.loss(x0)
        x1 = ref.run(x0, n_steps=2, epochs=3, refit="osem", refit_options={"subsets": 4})
        assert np.isfinite(x1).all() and ref.loss(x1) < f_before
        with pytest.raises(ValueError):
            ref.run(x1, n_steps=1, solve=lambda x: x, refit="osem")
    set_pf_parameters(op, rotations=U0, sigma=s0)


@pytest.mark.parametrize("mode", ["sparse", "spots"])
def test_local_subset_gradients_sum_to_the_full_one(mode):
    """PFGradient(subset=m) on the local-basis operator (2026-12-12): the subsets sum to the full gradient, and the
    full gradient equals the global operator's at the support's orientations."""
    from diffractom import OrientationSet, SinglePhaseForwardOperator
    from diffractom.experimental import LocalSinglePhaseForwardOperator, LocalSupport
    from diffractom.differentiable import PFGradient
    ctx, queue = _context()
    g = _operator(ctx, queue, mode, max_gb=1e-4)
    rng = np.random.default_rng(7)
    mask = np.zeros((g.K, g.Ny, g.Nx), bool)
    for k in range(g.K):
        cy, cx = rng.integers(3, g.Ny - 3), rng.integers(3, g.Nx - 3)
        mask[k, cy - 2:cy + 3, cx - 2:cx + 2] = True
    lop = LocalSinglePhaseForwardOperator(g.cfg, g.material,
                                          OrientationSet(g.grid_rot_cpu.astype(np.float64), g.sigma_cpu.astype(np.float64)),
                                          1e-4, support=LocalSupport.from_mask(mask), normalized=True, pf_mode=mode,
                                          sparse_batch_max=8, ctx=ctx, queue=queue)
    x = rng.random(lop.coeff_shape).astype(np.float32)
    r = rng.normal(size=lop.data_shape).astype(np.float32)
    cu = rng.random(lop.data_shape).astype(np.float32)
    groups = ("rot", "sigma", "eta_offset")
    pg = PFGradient(lop, hessian=True)
    full = pg(x, r, groups=groups, curv=cu)
    gg = PFGradient(g, hessian=True)(lop.to_dense(x).astype(np.float32), r, groups=groups, curv=cu)
    oi = lop.orientation_index
    for k in ("rot", "sigma", "hess"):
        a, b = np.asarray(full[k], np.float64), np.asarray(gg[k], np.float64)[oi]
        assert np.allclose(a, b, rtol=1e-4, atol=1e-4 * np.abs(b).max()), ("global", k)
    subs = lop.set_omega_subsets(4)
    acc = None
    for m, s in enumerate(subs):
        gm = pg(x, np.ascontiguousarray(r[s]), groups=groups, curv=np.ascontiguousarray(cu[s]), subset=m)
        acc = gm if acc is None else {k: acc[k] + gm[k] for k in acc}
    for k in ("rot", "sigma", "hess", "eta_offset"):
        a, b = np.asarray(full[k], np.float64), np.asarray(acc[k], np.float64)
        assert np.allclose(a, b, rtol=1e-4, atol=1e-4 * np.abs(a).max()), ("subsets", k)
    # the refiner over angle subsets runs on the local basis with SparseCounts data (OSEM refit) and lowers the loss
    from diffractom import Poisson
    from diffractom.differentiable import OrientationRefiner
    from diffractom.evaluation import block_split
    from diffractom.optimization.sparse_counts import SparseCounts
    b = rng.poisson(np.maximum(lop.direct(x), 0) * 50).astype(np.float32)
    loss = Poisson(SparseCounts.from_dense(b), gain=50.0, rows=block_split(lop.N_Omega))
    ref = OrientationRefiner(lop, loss, subsets=4)
    x0 = 0.5 * x
    f0 = ref.loss(x0)
    assert ref.loss(ref.run(x0, n_steps=1)) < f0
