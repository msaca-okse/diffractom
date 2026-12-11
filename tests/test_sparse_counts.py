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


def test_spdhg_api_takes_sparse_counts():
    """SPDHG(op, Poisson(SparseCounts)) runs SparseSPDHG (the same iterates as calling it directly); resolved()."""
    from diffractom import SPDHG, Poisson
    from diffractom.optimization.sparse_counts import SparseCounts
    from diffractom.optimization.spdhg_sparse import SparseSPDHG
    from diffractom.evaluation import block_split
    G = 300.0
    op, b, _, _ = _problem(gain=G)
    sb = SparseCounts.from_dense(b)
    rows = block_split(op.N_Omega)
    seg = op.data_shape[2:]
    w = np.ones(seg, np.float32)
    w[0] = 0.0                                            # an eta bin left out
    bg = np.full(op.data_shape[1:], 0.5, np.float32)      # per (translation, eta, ring)
    s = SPDHG(op, Poisson(sb, gain=G, weights=w, background=bg, rows=rows), subsets=4)
    x1 = s.run(20)
    assert type(s.engine).__name__ == "SparseSPDHG"
    s.resolved()
    from diffractom.evaluation import interleaved_subsets
    e = SparseSPDHG(op, subsets=interleaved_subsets(np.flatnonzero(rows), 4))
    x2 = e.run(np.zeros(op.coeff_shape, np.float32), sb, 20, gain=G, weights=w, background=bg)
    assert np.array_equal(x1, x2)
    import pytest
    with pytest.raises(ValueError):
        e.run(np.zeros(op.coeff_shape, np.float32), sb, 1, gain=np.ones(op.N_Omega, np.float32))   # per angle


def test_sparse_osem_matches_osem():
    """SparseOSEM (EM on the cells with counts only) follows the dense OSEM: one subset (MLEM, no order), periodic
    gain and background, flat start from x = 0; final_f is the deviance on the fitted angles."""
    from diffractom.evaluation import poisson_deviance
    from diffractom.optimization.osem_poisson import OSEMPoisson
    from diffractom.optimization.spdhg_sparse import SparseOSEM
    from diffractom.optimization.sparse_counts import SparseCounts
    op, b, subsets, fitted = _problem(gain=300.0)
    rng = np.random.default_rng(2)
    seg = int(np.prod(op.data_shape[2:]))
    gain = (300.0 * (0.8 + 0.4 * rng.random(seg))).astype(np.float32)
    bg = (0.05 * rng.random(seg)).astype(np.float32)
    x0 = np.zeros(op.coeff_shape, np.float32)
    ref = OSEMPoisson(op, subsets=[fitted]).run(x0, b, 15, gain=gain, background=bg)
    sp = SparseOSEM(op, subsets=[fitted])
    x = sp.run(x0, SparseCounts.from_dense(b), 15, gain=gain, background=bg)
    assert sp.flat_start is not None
    assert np.allclose(x, ref, rtol=2e-3, atol=2e-3 * float(np.abs(ref).max()))
    rows = np.zeros(op.N_Omega, bool)
    rows[fitted] = True
    f = poisson_deviance(b, op.direct(x), gain=gain.reshape(op.data_shape[2:]),
                         background=bg.reshape(op.data_shape[2:]), rows=rows)
    assert abs(sp.final_f - f) <= 1e-4 * abs(f)


def test_osem_api_with_sparse_counts():
    """OSEM(op, Poisson(SparseCounts)) runs SparseOSEM; MLEM over the loss's fitted rows follows the dense MLEM."""
    from diffractom import OSEM, Poisson
    from diffractom.optimization.sparse_counts import SparseCounts
    op, b, subsets, fitted = _problem(gain=300.0)
    rows = np.zeros(op.N_Omega, bool)
    rows[fitted] = True
    so = OSEM(op, Poisson(SparseCounts.from_dense(b), gain=300.0, rows=rows), subsets=None)
    assert type(so.engine).__name__ == "SparseOSEM"
    x = so.run(10)
    ref = OSEM(op, Poisson(b, gain=300.0, rows=rows), subsets=None).run(10)
    assert np.allclose(x, ref, rtol=2e-3, atol=2e-3 * float(np.abs(ref).max()))
    x4 = OSEM(op, Poisson(SparseCounts.from_dense(b), gain=300.0, rows=rows), subsets=4).run(3)
    assert np.isfinite(x4).all() and x4.sum() > 0
