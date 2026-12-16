"""Cell lists: the local-basis operator evaluated at the cells with counts only, and its adjoint from them, against the
dense operator (gathered / scattered)."""
import numpy as np
import pytest

from test_subsets import _context, _local_operator


def _cells(op, fill=0.3, seed=1):
    from diffractom.optimization.sparse_counts import SparseCounts
    from diffractom.operators.cells import cell_list
    rng = np.random.default_rng(seed)
    d = (rng.random(tuple(op.data_shape)) < fill) * rng.uniform(0.5, 3.0, tuple(op.data_shape))
    b = SparseCounts.from_dense(d.astype(np.float32))
    return b, cell_list(b, op)


def _gather(b, dense, omegas=None):
    flat = dense.reshape(dense.shape[0], -1)
    om = range(b.shape[0]) if omegas is None else omegas
    return np.concatenate([flat[a, b.indices[b.indptr[a]:b.indptr[a + 1]]] for a in om])


def _scatter(b, v, omegas=None):
    out = np.zeros((b.shape[0], b.row), np.float32)
    om = range(b.shape[0]) if omegas is None else omegas
    p = 0
    for a in om:
        i = b.indices[b.indptr[a]:b.indptr[a + 1]]
        out[a, i] = v[p:p + i.size]
        p += i.size
    return out.reshape(b.shape)


@pytest.mark.parametrize("pf_mode", ["sparse", "generated", "spots"])
def test_cells_forward_adjoint_match_dense(pf_mode):
    import pyopencl.array as clarray
    ctx, queue = _context()
    op = _local_operator(ctx, queue, pf_mode)
    b, cells = _cells(op)
    rng = np.random.default_rng(2)
    x = rng.random(op.coeff_shape).astype(np.float32)
    xd = clarray.to_device(queue, x)
    dense = op.direct(x)
    out = clarray.empty(queue, b.nnz, np.float32)
    op.direct_cells_cl(xd, cells, out)
    ref = _gather(b, dense)
    assert np.allclose(out.get(), ref, rtol=1e-5, atol=1e-6 * np.abs(ref).max())
    v = rng.standard_normal(b.nnz).astype(np.float32)
    back = clarray.zeros(queue, op.coeff_shape, np.float32)
    op.adjoint_cells_cl(clarray.to_device(queue, v), cells, back)
    ref = op.adjoint(_scatter(b, v))
    assert np.allclose(back.get(), ref, rtol=1e-4, atol=1e-5 * np.abs(ref).max())
    # periodic pattern on every line
    pat = rng.random(int(op.N_seg)).astype(np.float32)
    op.adjoint_cells_cl(clarray.to_device(queue, pat), cells, back, periodic=True)
    full = np.broadcast_to(pat.reshape(1, 1, -1), (op.N_Omega, op.My, op.N_seg)).reshape(tuple(op.data_shape))
    ref = op.adjoint(np.ascontiguousarray(full, np.float32))
    assert np.allclose(back.get(), ref, rtol=1e-4, atol=1e-5 * np.abs(ref).max())


@pytest.mark.parametrize("pf_mode", ["sparse", "generated", "spots"])
def test_cells_subsets(pf_mode):
    import pyopencl.array as clarray
    from diffractom.evaluation import interleaved_subsets
    ctx, queue = _context()
    op = _local_operator(ctx, queue, pf_mode)
    b, cells = _cells(op, fill=0.2, seed=3)
    subs = op.set_omega_subsets(interleaved_subsets(np.ones(op.N_Omega, bool), 3))
    rng = np.random.default_rng(4)
    x = rng.random(op.coeff_shape).astype(np.float32)
    xd = clarray.to_device(queue, x)
    dense = op.direct(x)
    v_all = rng.standard_normal(b.nnz).astype(np.float32)
    tot = np.zeros(op.coeff_shape, np.float64)
    pat = rng.random(int(op.N_seg)).astype(np.float32)
    ptot = np.zeros(op.coeff_shape, np.float64)
    back = clarray.zeros(queue, op.coeff_shape, np.float32)
    for m, om in enumerate(subs):
        n = cells.n_cells(om)
        out = clarray.empty(queue, max(n, 1), np.float32)
        op.direct_cells_cl(xd, cells, out, subset=m)
        ref = _gather(b, dense, om)
        assert np.allclose(out.get()[:n], ref, rtol=1e-5, atol=1e-6 * np.abs(ref).max())
        vm = _gather(b, _scatter(b, v_all), om)
        op.adjoint_cells_cl(clarray.to_device(queue, vm), cells, back, subset=m)
        tot += back.get()
        op.adjoint_cells_cl(clarray.to_device(queue, pat), cells, back, subset=m, periodic=True)
        ptot += back.get()
    ref = op.adjoint(_scatter(b, v_all))
    assert np.allclose(tot, ref, rtol=1e-4, atol=1e-5 * np.abs(ref).max())
    full = np.broadcast_to(pat.reshape(1, 1, -1), (op.N_Omega, op.My, op.N_seg)).reshape(tuple(op.data_shape))
    ref = op.adjoint(np.ascontiguousarray(full, np.float32))
    assert np.allclose(ptot, ref, rtol=1e-4, atol=1e-5 * np.abs(ref).max())


def test_sparse_osem_cells_match_compact_rows():
    """SparseOSEM on the local operator: cell lists (no data-sized array) and compact rows give the same iterates and
    final deviance up to float rounding."""
    from diffractom.optimization.spdhg_sparse import SparseOSEM
    from diffractom.optimization.sparse_counts import SparseCounts
    from diffractom.evaluation import block_split
    ctx, queue = _context()
    op = _local_operator(ctx, queue, "sparse")
    rng = np.random.default_rng(7)
    xt = rng.random(op.coeff_shape).astype(np.float32) * (rng.random(op.coeff_shape) < 0.3)
    mu = op.direct(xt * 50) + 0.05
    b = SparseCounts.from_dense(rng.poisson(mu).astype(np.float32))
    fit = block_split(op.N_Omega, block=3)
    gain = rng.uniform(0.8, 1.2, (op.N_eta, op.data_shape[3])).astype(np.float32)
    w = (rng.random((op.N_eta, op.data_shape[3])) > 0.1).astype(np.float32)
    res = {}
    for mode in ("auto", False):
        s = SparseOSEM(op, subsets=[np.flatnonzero(fit)[i::3] for i in range(3)], support=None, cells=mode)
        x = s.run(np.zeros(op.coeff_shape, np.float32), b, 5, weights=w, gain=gain, background=0.05)
        res[mode] = (x, s.final_f, s.used_cells)
    assert res["auto"][2] and not res[False][2]
    xa, xb = res["auto"][0], res[False][0]
    assert np.allclose(xa, xb, rtol=1e-3, atol=1e-5 * np.abs(xb).max())
    assert abs(res["auto"][1] - res[False][1]) <= 1e-5 * abs(res[False][1])


def _refine_problem(seed=11, pf_mode="sparse"):
    from diffractom.optimization.sparse_counts import SparseCounts
    from diffractom.optimization.losses import Poisson
    from diffractom.evaluation import block_split
    ctx, queue = _context()
    op = _local_operator(ctx, queue, pf_mode)
    rng = np.random.default_rng(seed)
    xt = (rng.random(op.coeff_shape) * (rng.random(op.coeff_shape) < 0.4)).astype(np.float32)
    mu = op.direct(xt * 40) + 0.05
    b = SparseCounts.from_dense(rng.poisson(mu).astype(np.float32))
    fit = block_split(op.N_Omega, block=3)
    gain = rng.uniform(0.8, 1.2, (op.N_eta, op.data_shape[3])).astype(np.float32)
    w = (rng.random((op.N_eta, op.data_shape[3])) > 0.1).astype(np.float32)
    loss = Poisson(b, gain=gain, weights=w, background=0.05, rows=fit)
    return op, loss, xt, rng


@pytest.mark.parametrize("pf_mode", ["sparse", "spots"])
def test_pf_gradient_cells_match_dense(pf_mode):
    """PFGradient with cells (cell residual + periodic pattern, cell curvature) equals the dense gradient of the same
    residual and curvature arrays."""
    import pyopencl.array as clarray
    from diffractom.differentiable.gradients import PFGradient
    from diffractom.operators.cells import cell_list
    from diffractom.evaluation import interleaved_subsets
    op, loss, xt, rng = _refine_problem(pf_mode=pf_mode)
    b = loss.b
    cells = cell_list(b, op)
    subs = op.set_omega_subsets(interleaved_subsets(np.ones(op.N_Omega, bool), 2))
    grad = PFGradient(op, hessian=True)
    xd = clarray.to_device(op.queue, xt)
    pat = rng.random(int(op.N_seg)).astype(np.float32)
    for m, om in enumerate(subs):
        n = cells.n_cells(om)
        rc = rng.standard_normal(n).astype(np.float32)
        cc = rng.random(n).astype(np.float32)
        pcv = rng.random(int(op.My) * int(op.N_seg)).astype(np.float32)
        gcell = grad(xd, clarray.to_device(op.queue, rc), curv=clarray.to_device(op.queue, cc), subset=m,
                     cells=cells, periodic=clarray.to_device(op.queue, pat), periodic_curv=clarray.to_device(op.queue, pcv))
        sh = op.subset_data_shape(m)
        # dense compact arrays of the subset rows: the cell values at their cells, + the pattern on every line
        full_r = _scatter(b, _gather_back(b, rc, om), None)[om].reshape(len(om), -1)
        full_c = _scatter(b, _gather_back(b, cc, om), None)[om].reshape(len(om), -1)
        full_r = full_r + np.tile(pat, op.My)[None]
        full_c = full_c + pcv[None]
        gd = grad(xd, full_r.reshape(sh).astype(np.float32), curv=full_c.reshape(sh).astype(np.float32), subset=m)
        for k in ("rot", "sigma", "hess"):
            assert np.allclose(gcell[k], gd[k], rtol=2e-3, atol=1e-4 * np.abs(gd[k]).max()), k


def _gather_back(b, v_sub, om):
    """Cell values of subset om (compact layout) -> a vector over all cells (zeros at the other angles)."""
    out = np.zeros(b.nnz, np.float32)
    p = 0
    for a in om:
        lo, hi = b.indptr[a], b.indptr[a + 1]
        out[lo:hi] = v_sub[p:p + hi - lo]
        p += hi - lo
    return out


@pytest.mark.parametrize("pf_mode", ["sparse", "spots"])
def test_refiner_cells_loss_and_steps(pf_mode):
    """OrientationRefiner on SparseCounts with cells: the same deviance as with compact rows; a refinement step lowers
    it."""
    from diffractom.differentiable import OrientationRefiner
    op, loss, xt, rng = _refine_problem(pf_mode=pf_mode)
    x = xt * 40
    ra = OrientationRefiner(op, loss, subsets=2, cells="auto")
    assert ra._cells is not None
    fa = ra.loss(x)
    rb = OrientationRefiner(op, loss, subsets=2, cells=False)
    fb = rb.loss(x)
    # two float32 sums in a different order: 2e-6 to 1.3e-5 from run to run
    assert abs(fa - fb) <= 5e-5 * abs(fb)
    # perturb the orientations a little, then a GN step must lower the deviance
    from diffractom.differentiable.update import set_pf_parameters
    from diffractom.differentiable.refine import rotate_orientations
    U0 = np.asarray(op.grid_rot_cpu, np.float64).copy()
    set_pf_parameters(op, rotations=rotate_orientations(U0, rng.normal(0, np.deg2rad(0.5), (len(U0), 3))))
    f0 = ra.loss(x)
    info = ra.step(x)
    assert info["alpha"] > 0 and info["f"] < f0


def test_sparse_spdhg_cells_match_compact_rows():
    """SparseSPDHG on the local operator: cell lists and compact rows give the same iterates up to float rounding."""
    from diffractom.optimization.spdhg_sparse import SparseSPDHG
    op, loss, xt, rng = _refine_problem(seed=13)
    fit = np.asarray(loss.rows)
    subs = [np.flatnonzero(fit)[i::3] for i in range(3)]
    res = {}
    for mode in ("auto", False):
        s = SparseSPDHG(op, subsets=subs, support=None, cells=mode, seed=1)
        x = s.run(np.zeros(op.coeff_shape, np.float32), loss.b, 8, weights=loss.weights, gain=loss.gain,
                  background=0.05)
        res[mode] = (x, s.final_f, s.used_cells)
    assert res["auto"][2] and not res[False][2]
    xa, xb = res["auto"][0], res[False][0]
    assert np.allclose(xa, xb, rtol=2e-3, atol=1e-4 * np.abs(xb).max())
    assert abs(res["auto"][1] - res[False][1]) <= 1e-4 * abs(res[False][1])


def _column_counts(op, share=0.3, seed=21, empty_angles=(0, 1, 2)):
    """Counts only in a share of the (angle, segment) columns (spot-like data); some angles without counts."""
    from diffractom.optimization.sparse_counts import SparseCounts
    rng = np.random.default_rng(seed)
    R, My, S = int(op.N_Omega), int(op.My), int(op.N_seg)
    col = rng.random((R, 1, S)) < share
    d = col * (rng.random((R, My, S)) < 0.5) * rng.uniform(0.5, 3.0, (R, My, S))
    d[list(empty_angles)] = 0
    return SparseCounts.from_dense(d.reshape(tuple(op.data_shape)).astype(np.float32))


def _stored_bytes(op):
    return sum(a.nbytes for sb in op.sparse_batches if sb for a in sb.values())


def test_pruned_pf_matches_full():
    """set_pf_pruning: the cell products, the periodic adjoint and the full products give the same values as the
    unpruned matrix; less is stored; held-out angles (no counts) keep their columns."""
    import pyopencl.array as clarray
    from diffractom.operators.cells import cell_list, pf_keep_mask
    ctx, queue = _context()
    op = _local_operator(ctx, queue, "sparse")
    b = _column_counts(op)
    rng = np.random.default_rng(22)
    x = rng.random(op.coeff_shape).astype(np.float32)
    xd = clarray.to_device(queue, x)
    v = rng.standard_normal(b.nnz).astype(np.float32)
    pat = rng.random(int(op.N_seg)).astype(np.float32)

    def products():
        cells = cell_list(b, op)
        out = clarray.empty(queue, b.nnz, np.float32)
        op.direct_cells_cl(xd, cells, out)
        back = clarray.zeros(queue, op.coeff_shape, np.float32)
        op.adjoint_cells_cl(clarray.to_device(queue, v), cells, back)
        pb = clarray.zeros(queue, op.coeff_shape, np.float32)
        op.adjoint_cells_cl(clarray.to_device(queue, pat), cells, pb, periodic=True)
        return out.get(), back.get(), pb.get(), op.direct(x)

    ref = products()
    n_full = _stored_bytes(op)
    keep = pf_keep_mask(b, op.N_seg)
    assert keep.reshape(op.N_Omega, -1)[:3].all() and keep.mean() < 0.5
    op.set_pf_pruning(keep)
    assert op.pf_pruned and op.pf_prune_ratio < 0.6
    assert _stored_bytes(op) < 0.7 * n_full
    got = products()
    for g, r in zip(got, ref):
        assert np.allclose(g, r, rtol=1e-5, atol=1e-6 * np.abs(r).max())


def test_pruned_pf_osem_and_refiner_match_full():
    """SparseOSEM (cells) and the refiner's deviance and GN step: the same with the pruned matrix."""
    from diffractom.optimization.spdhg_sparse import SparseOSEM
    from diffractom.optimization.sparse_counts import SparseCounts
    from diffractom.optimization.losses import Poisson
    from diffractom.operators.cells import pf_keep_mask
    from diffractom.differentiable import OrientationRefiner
    from diffractom.differentiable.update import set_pf_parameters
    from diffractom.differentiable.refine import rotate_orientations
    from diffractom.evaluation import block_split
    res = []
    for prune in (False, True):
        ctx, queue = _context()
        op = _local_operator(ctx, queue, "sparse")
        rng = np.random.default_rng(31)
        xt = (rng.random(op.coeff_shape) * (rng.random(op.coeff_shape) < 0.3)).astype(np.float32)
        mu = op.direct(xt * 40) + 0.02
        cnt = rng.poisson(mu).astype(np.float32)
        cnt[cnt < 2] = 0                          # thresholded counts: many columns without counts
        fit = block_split(op.N_Omega, block=3)
        cnt[~fit] = 0                             # held-out angles: not in the fitted counts
        b = SparseCounts.from_dense(cnt)
        if prune:
            op.set_pf_pruning(pf_keep_mask(b, op.N_seg))
            assert op.pf_pruned
        s = SparseOSEM(op, subsets=[np.flatnonzero(fit)[i::2] for i in range(2)], support=None, cells="auto")
        x = s.run(np.zeros(op.coeff_shape, np.float32), b, 4, background=0.02)
        loss = Poisson(b, background=0.02, rows=fit)
        rf = OrientationRefiner(op, loss, subsets=2, cells="auto")
        f_a = rf.loss(x)
        U0 = np.asarray(op.grid_rot_cpu, np.float64).copy()
        set_pf_parameters(op, rotations=rotate_orientations(U0, np.random.default_rng(5).normal(0, np.deg2rad(0.5), (len(U0), 3))))
        assert op.pf_pruned == prune
        info = rf.step(x)
        res.append((x, f_a, info["f"], s.used_cells))
    (xa, fa, ga, ua), (xb, fb, gb, ub) = res
    assert ua and ub
    assert np.allclose(xa, xb, rtol=1e-4, atol=1e-6 * np.abs(xa).max())
    assert abs(fa - fb) <= 1e-5 * abs(fa) and abs(ga - gb) <= 1e-4 * abs(ga)


@pytest.mark.parametrize("pf_mode", ["sparse", "generated", "spots"])
def test_global_cells_match_dense(pf_mode):
    """The (K, Ny, Nx) operator's cell products (all angles and subsets) against its dense forward / adjoint."""
    import pyopencl.array as clarray
    from diffractom.evaluation import interleaved_subsets
    from test_subsets import _operator
    ctx, queue = _context()
    op = _operator(ctx, queue, pf_mode)
    b, cells = _cells(op, fill=0.25, seed=8)
    rng = np.random.default_rng(9)
    x = rng.random(op.coeff_shape).astype(np.float32)
    xd = clarray.to_device(queue, x)
    dense = op.direct(x)
    out = clarray.empty(queue, b.nnz, np.float32)
    op.direct_cells_cl(xd, cells, out)
    ref = _gather(b, dense)
    assert np.allclose(out.get(), ref, rtol=1e-5, atol=1e-6 * np.abs(ref).max())
    v = rng.standard_normal(b.nnz).astype(np.float32)
    back = clarray.zeros(queue, op.coeff_shape, np.float32)
    op.adjoint_cells_cl(clarray.to_device(queue, v), cells, back)
    ref = op.adjoint(_scatter(b, v))
    assert np.allclose(back.get(), ref, rtol=1e-4, atol=1e-5 * np.abs(ref).max())
    pat = rng.random(int(op.N_seg)).astype(np.float32)
    op.adjoint_cells_cl(clarray.to_device(queue, pat), cells, back, periodic=True)
    full = np.broadcast_to(pat.reshape(1, 1, -1), (op.N_Omega, op.My, op.N_seg)).reshape(tuple(op.data_shape))
    ref = op.adjoint(np.ascontiguousarray(full, np.float32))
    assert np.allclose(back.get(), ref, rtol=1e-4, atol=1e-5 * np.abs(ref).max())
    subs = op.set_omega_subsets(interleaved_subsets(np.ones(op.N_Omega, bool), 3))
    tot = np.zeros(op.coeff_shape, np.float64)
    for m, om in enumerate(subs):
        n = cells.n_cells(om)
        o = clarray.empty(queue, max(n, 1), np.float32)
        op.direct_cells_cl(xd, cells, o, subset=m)
        ref = _gather(b, dense, om)
        assert np.allclose(o.get()[:n], ref, rtol=1e-5, atol=1e-6 * np.abs(ref).max())
        op.adjoint_cells_cl(clarray.to_device(queue, _gather(b, _scatter(b, v), om)), cells, back, subset=m)
        tot += back.get()
    ref = op.adjoint(_scatter(b, v))
    assert np.allclose(tot, ref, rtol=1e-4, atol=1e-5 * np.abs(ref).max())


def test_global_cells_osem_and_refiner():
    """SparseOSEM and the refiner use cells with the (K, Ny, Nx) operator: the same iterates / deviance as compact rows."""
    from diffractom.optimization.spdhg_sparse import SparseOSEM
    from diffractom.optimization.sparse_counts import SparseCounts
    from diffractom.optimization.losses import Poisson
    from diffractom.differentiable import OrientationRefiner
    from diffractom.evaluation import block_split
    from test_subsets import _operator
    ctx, queue = _context()
    op = _operator(ctx, queue, "sparse")
    rng = np.random.default_rng(17)
    xt = (rng.random(op.coeff_shape) * (rng.random(op.coeff_shape) < 0.3)).astype(np.float32)
    b = SparseCounts.from_dense(rng.poisson(op.direct(xt * 40) + 0.05).astype(np.float32))
    fit = block_split(op.N_Omega, block=3)
    res = {}
    for mode in ("auto", False):
        s = SparseOSEM(op, subsets=[np.flatnonzero(fit)[i::3] for i in range(3)], support=None, cells=mode)
        res[mode] = (s.run(np.zeros(op.coeff_shape, np.float32), b, 4, background=0.05), s.used_cells)
    assert res["auto"][1] and not res[False][1]
    assert np.allclose(res["auto"][0], res[False][0], rtol=1e-3, atol=1e-5 * np.abs(res[False][0]).max())
    loss = Poisson(b, background=0.05, rows=fit)
    x = res["auto"][0]
    ra = OrientationRefiner(op, loss, subsets=2, cells="auto")
    rb = OrientationRefiner(op, loss, subsets=2, cells=False)
    assert ra._cells is not None
    fa, fb = ra.loss(x), rb.loss(x)
    assert abs(fa - fb) <= 1e-5 * abs(fb)
    info = ra.step(x)
    assert info["f"] <= info["f0"]
