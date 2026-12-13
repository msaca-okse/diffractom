"""TV on sparse counts (SparseOSEM, SparseSPDHG) and TV with the local basis (MetricTV on a neighbour graph; OSEM,
FISTA, PDHG, SPDHG)."""
import numpy as np
import pytest

from test_subsets import _context, _operator, _local_operator


def _counts(op, seed=3, scale=40.0, density=0.4):
    rng = np.random.default_rng(seed)
    xt = (rng.random(op.coeff_shape) * (rng.random(op.coeff_shape) < density)).astype(np.float32)
    mu = op.direct(xt * scale) + 0.05
    return rng.poisson(mu).astype(np.float32), rng


def test_metric_tv_graph_matches_grid():
    """MetricTV with neighbour arrays of the image grid gives the grid version's prox and value."""
    import pyopencl.array as clarray
    from diffractom.optimization.tv_metric import MetricTV
    ctx, q = _context()
    K, Ny, Nx = 3, 7, 9
    n = K * Ny * Nx
    i = np.arange(n)
    ix, iy = i % Nx, (i // Nx) % Ny
    right = np.where(ix + 1 < Nx, i + 1, -1)
    down = np.where(iy + 1 < Ny, i + Nx, -1)
    left = np.where(ix > 0, i - 1, -1)
    up = np.where(iy > 0, i - Nx, -1)
    rng = np.random.default_rng(1)
    y = rng.random((K, Ny, Nx)).astype(np.float32)
    E = (rng.random((K, Ny, Nx)) > 0.1).astype(np.float32) * rng.uniform(0.5, 2, (K, Ny, Nx)).astype(np.float32)
    out = []
    for nb in (None, (right, down, left, up)):
        shape = (K, Ny, Nx) if nb is None else (n,)
        t = MetricTV(q, shape, 0.3, 30, neighbours=nb)
        x = clarray.zeros(q, shape, np.float32)
        t.prox(x, clarray.to_device(q, y.reshape(shape)), None, clarray.to_device(q, E.reshape(shape)))
        out.append((x.get().ravel(), t.value(x, clarray.to_device(q, E.reshape(shape)))))
    assert np.allclose(out[0][0], out[1][0], atol=1e-6)
    assert abs(out[0][1] - out[1][1]) <= 1e-5 * abs(out[0][1])


def test_sparse_osem_tv_matches_dense_osem_tv():
    """OSEM with TV on SparseCounts (EM-TV on the counted cells) gives the dense OSEM's EM-TV iterates (one subset)."""
    from diffractom import OSEM, Poisson, TV
    from diffractom.optimization.sparse_counts import SparseCounts
    ctx, q = _context()
    op = _operator(ctx, q, "sparse")
    b, rng = _counts(op)
    res = []
    for bb in (b, SparseCounts.from_dense(b)):
        s = OSEM(op, Poisson(bb, background=0.05), TV(0.5), subsets=1, support=None)
        res.append(np.asarray(s.run(6)))
    assert np.allclose(res[0], res[1], rtol=2e-3, atol=1e-4 * np.abs(res[0]).max())


def test_sparse_spdhg_tv_lowers_tv_and_objective():
    """SPDHG with TV on SparseCounts: lower TV than without, and a lower regularized objective than the TV-free
    solution has."""
    from diffractom import SPDHG, Poisson, TV
    from diffractom.evaluation import total_variation
    from diffractom.optimization.sparse_counts import SparseCounts
    ctx, q = _context()
    op = _operator(ctx, q, "sparse")
    b, rng = _counts(op)
    loss = Poisson(SparseCounts.from_dense(b), background=0.05)
    dense_loss = Poisson(b, background=0.05)
    tvw = 2.0
    obj = lambda x: float(dense_loss(op.direct(x))) + tvw * float(total_variation(x))
    x0 = np.asarray(SPDHG(op, loss, subsets=3, support=None, seed=1).run(60))
    x1 = np.asarray(SPDHG(op, loss, TV(tvw), subsets=3, support=None, seed=1).run(60))
    assert total_variation(x1) < 0.9 * total_variation(x0)
    assert obj(x1) < obj(x0)


@pytest.mark.parametrize("algorithm", ["OSEM", "FISTA", "PDHG", "SPDHG"])
def test_local_basis_tv(algorithm):
    """TV with the local basis in every solver: lower TV (of the dense images) than without, and a lower regularized
    objective (deviance + tv * TV over the neighbour graph) than the TV-free result."""
    import pyopencl.array as clarray
    import diffractom
    from diffractom import Poisson, TV
    from diffractom.optimization.tv_metric import local_metric_tv
    ctx, q = _context()
    op = _local_operator(ctx, q, "sparse")
    b, rng = _counts(op, density=0.8)
    loss = Poisson(b, background=0.05)
    cls = getattr(diffractom, algorithm)
    tvw = 30.0
    kw = dict(subsets=3, seed=1) if algorithm == "SPDHG" else dict(subsets=2) if algorithm == "OSEM" else {}
    n = {"OSEM": 15, "FISTA": 40, "PDHG": 80, "SPDHG": 40}[algorithm]
    tvm = local_metric_tv(op, 1.0)
    ones = clarray.zeros(q, (int(op.n_coef),), np.float32) + 1
    tvv = lambda x: tvm.value(clarray.to_device(q, np.asarray(x, np.float32)), ones)
    obj = lambda x: float(loss(op.direct(np.asarray(x, np.float32)))) + tvw * tvv(x)
    x0 = np.asarray(cls(op, loss, support=None, **kw).run(n))
    x1 = np.asarray(cls(op, loss, TV(tvw), support=None, **kw).run(n))
    assert tvv(x1) < 0.95 * tvv(x0)
    assert obj(x1) < obj(x0)


def test_pdhg_sparse_counts_matches_spdhg_one_subset_and_fista_warns():
    """PDHG with SparseCounts runs SparseSPDHG with one subset (the same iterates as SPDHG(subsets=[all])); FISTA
    warns that it expands the counts."""
    import warnings
    from diffractom import PDHG, SPDHG, FISTA, Poisson, TV
    from diffractom.optimization.sparse_counts import SparseCounts
    ctx, q = _context()
    op = _operator(ctx, q, "sparse")
    b, rng = _counts(op)
    loss = Poisson(SparseCounts.from_dense(b), background=0.05)
    p = PDHG(op, loss, TV(0.5), support=None)
    assert type(p.engine).__name__ == "SparseSPDHG"
    xa = np.asarray(p.run(20))
    xb = np.asarray(SPDHG(op, loss, TV(0.5), subsets=[np.arange(op.N_Omega)], support=None).run(20))
    assert np.allclose(xa, xb, rtol=1e-5, atol=1e-6 * np.abs(xb).max())
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        FISTA(op, loss, support=None)
    assert any("no sparse path" in str(r.message) for r in rec)
