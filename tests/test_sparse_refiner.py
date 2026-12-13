"""OrientationRefiner on SparseCounts data without a dense copy (SparsePoissonTerm, 2026-12-11): the same deviance,
gradient, curvature and Gauss-Newton step as with the dense data (to float rounding)."""
import numpy as np

from test_subsets import _context, _operator


def test_sparse_poisson_term_matches_dense():
    import pyopencl.array as clarray
    from diffractom.optimization.poisson_term import PoissonTerm, SparsePoissonTerm
    from diffractom.optimization.sparse_counts import SparseCounts
    ctx, queue = _context()
    rng = np.random.default_rng(3)
    shape = (12, 5, 16, 3)
    b = rng.poisson(0.3, shape).astype(np.float32)
    w = (rng.random((16, 3)) > 0.1).astype(np.float32)
    g = rng.uniform(0.5, 2, (16, 3)).astype(np.float32)
    bg = rng.uniform(0, 0.1, (5, 48)).astype(np.float32)
    fit = np.arange(12) % 5 != 0
    dense = PoissonTerm(queue, shape, b, w, g, bg, fit)
    sp = SparsePoissonTerm(queue, shape, SparseCounts.from_dense(b), w, g, bg, fit)
    row = 5 * 16 * 3
    for rows in (np.flatnonzero(fit)[::2], np.flatnonzero(fit)[1::2], np.array([7, 1, 11])):
        rd = clarray.to_device(queue, rows.astype(np.int32))
        pred = clarray.to_device(queue, rng.uniform(0, 1, len(rows) * row).astype(np.float32))
        fd, fs = dense.deviance(pred, rd), sp.deviance(pred, rd)
        assert abs(fd - fs) <= 1e-5 * abs(fd)
        out = []
        for t in (dense, sp):
            r = clarray.empty(queue, pred.shape, np.float32)
            c = clarray.empty(queue, pred.shape, np.float32)
            t.grad_curv(pred, r, c, 0.25, rows=rd)
            out.append((r.get(), c.get()))
        assert np.allclose(out[0][0], out[1][0], rtol=1e-5, atol=1e-6)
        assert np.array_equal(out[0][1], out[1][1])


def test_refiner_sparse_data_steps_as_dense():
    from diffractom import OSEM, Poisson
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
    rows = block_split(op.N_Omega)
    infos, xs = [], []
    for data in (b, SparseCounts.from_dense(b)):
        set_pf_parameters(op, rotations=U1, sigma=s0)
        x0 = OSEM(op, Poisson(b, gain=0.01, rows=rows)).run(10)
        ref = OrientationRefiner(op, Poisson(data, gain=0.01, rows=rows), sigma_min=np.deg2rad(0.5), subsets=4)
        infos.append(ref.step(x0))
        xs.append((np.asarray(op.grid_rot_cpu).copy(), np.asarray(op.sigma_cpu).copy()))
    a, c = infos
    assert abs(a["f0"] - c["f0"]) <= 1e-5 * a["f0"] and abs(a["f"] - c["f"]) <= 1e-5 * a["f"]
    assert a["alpha"] == c["alpha"]
    assert np.allclose(xs[0][0], xs[1][0], atol=1e-5) and np.allclose(xs[0][1], xs[1][1], rtol=1e-4)
    # subsets=None with SparseCounts: one compact subset, and a full run with the default (OSEM) refit
    set_pf_parameters(op, rotations=U1, sigma=s0)
    sl = Poisson(SparseCounts.from_dense(b), gain=0.01, rows=rows)
    x0 = OSEM(op, sl).run(10)
    ref = OrientationRefiner(op, sl, sigma_min=np.deg2rad(0.5))
    f_before = ref.loss(x0)
    x1 = ref.run(x0, n_steps=2, epochs=3)
    assert ref.loss(x1) < f_before
    set_pf_parameters(op, rotations=U0, sigma=s0)
