"""SparseCounts and SparseSPDHG (2026-12-11): counts stored by their nonzero cells only, the Poisson fit on them
(the empty cells as one linear term). Same objective and same optimum as the dense SPDHGPoisson."""
import numpy as np

from test_rock_pipeline import _data
from test_subsets import _context, _operator


def _problem(gain=1.0, seed=4):
    from diffractom.evaluation import block_split
    ctx, queue = _context()
    op = _operator(ctx, queue, "sparse")
    rng = np.random.default_rng(seed)
    _, b = _data(op, rng, density=0.1, gain=gain)
    fitted = np.flatnonzero(block_split(op.N_Omega))
    subsets = [fitted[m::4] for m in range(4)]
    return op, b, subsets, fitted


def test_sparse_counts_roundtrip():
    from diffractom.optimization.sparse_counts import SparseCounts
    rng = np.random.default_rng(0)
    b = (rng.poisson(0.2, size=(7, 3, 5, 2)) * 1.5).astype(np.float32)
    s = SparseCounts.from_dense(b)
    assert np.array_equal(s.to_dense(), b)
    assert s.nnz == np.count_nonzero(b)
    t, v = s.subset_entries([4, 1])
    comp = np.zeros(2 * s.row, np.float32)
    comp[t] = v
    assert np.array_equal(comp.reshape(2, -1), b[[4, 1]].reshape(2, -1))


def test_sparse_objective_is_the_dense_deviance():
    """final_f of a 0-epoch run is poisson_deviance on the fitted angles (periodic gain and background)."""
    from diffractom.evaluation import poisson_deviance
    from diffractom.optimization.spdhg_sparse import SparseSPDHG
    op, b, subsets, fitted = _problem()
    rng = np.random.default_rng(1)
    x = (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
    row = int(np.prod(op.data_shape[1:]))
    seg = int(np.prod(op.data_shape[2:]))
    gain = np.float32(0.8) + 0.4 * rng.random(seg).astype(np.float32)         # per (eta, ring)
    bg = 0.05 * rng.random(seg).astype(np.float32)
    sp = SparseSPDHG(op, subsets=subsets)
    sp.run(x, b, 0, gain=gain, background=bg)
    rows = np.zeros(op.N_Omega, bool)
    rows[fitted] = True
    ref = poisson_deviance(b, op.direct(x), gain=gain.reshape(op.data_shape[2:]),
                           background=bg.reshape(op.data_shape[2:]), rows=rows)
    assert row % seg == 0
    assert abs(sp.final_f - ref) <= 1e-5 * abs(ref)


def test_sparse_spdhg_reaches_the_dense_optimum():
    """About 1 photon per cell (93 % empty cells): the sparse and the dense SPDHG reach the same deviance on the
    fitted angles and nearly the same x (measured: 2e-6 / 5e-4 apart after 400 epochs at rho 0.1)."""
    from diffractom.evaluation import poisson_deviance
    from diffractom.optimization.spdhg_poisson import SPDHGPoisson
    from diffractom.optimization.spdhg_sparse import SparseSPDHG
    G = 300.0
    op, b, subsets, fitted = _problem(gain=G)
    assert (b == 0).mean() > 0.9
    rows = np.zeros(op.N_Omega, bool)
    rows[fitted] = True
    x0 = np.ones(op.coeff_shape, np.float32) * op.support_mask()[None]
    xd = SPDHGPoisson(op, subsets=subsets, rho=0.1).run(x0.copy(), b, 400, gain=G)
    sp = SparseSPDHG(op, subsets=subsets, rho=0.1)
    xs = sp.run(x0.copy(), b, 400, gain=G)
    fd = poisson_deviance(b, op.direct(xd), gain=G, rows=rows)
    fs = poisson_deviance(b, op.direct(xs), gain=G, rows=rows)
    assert abs(sp.final_f - fs) <= 1e-6 * fs
    assert abs(fs - fd) <= 1e-4 * fd, (fs, fd)
    assert np.linalg.norm(xs - xd) <= 0.01 * np.linalg.norm(xd)
