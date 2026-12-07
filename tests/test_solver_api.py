"""The solver API (losses, regularizers, FISTA / PDHG / SPDHG / OSEM): loss values, dispatch, deprecation of the old
names (CPU), and the same iterates as the engines called the old way (GPU)."""
import warnings

import numpy as np
import pytest

from diffractom import FISTA, L1, OSEM, PDHG, SPDHG, TV, Huber, LeastSquares, Poisson
from diffractom.evaluation import poisson_deviance


# ---------------------------------------------------------------- CPU

def _data(shape=(6, 3, 5), seed=0):
    rng = np.random.default_rng(seed)
    b = rng.poisson(20.0, shape).astype(np.float32)
    mu = (b + rng.normal(0, 3, shape)).astype(np.float32)
    w = rng.uniform(0.5, 1.0, shape[2]).astype(np.float32)
    return b, mu, w


def test_loss_values():
    b, mu, w = _data()
    rows = np.array([True, False, True, True, False, True])
    r = (mu - b).astype(np.float64)
    ls = LeastSquares(b, weights=w, rows=rows)
    assert np.isclose(ls(mu), 0.5 * np.sum(w * r[rows] ** 2), rtol=1e-6)
    assert np.isclose(ls(mu, rows=~rows), 0.5 * np.sum(w * r[~rows] ** 2), rtol=1e-6)
    assert np.isclose(ls(mu, rows="all"), 0.5 * np.sum(w * r ** 2), rtol=1e-6)
    d = 2.0
    a = np.abs(r)
    h = np.where(a <= d, 0.5 * a * a, d * (a - 0.5 * d))
    assert np.isclose(Huber(b, d, weights=w)(mu, rows="all"), np.sum(w * h), rtol=1e-6)
    p = Poisson(b, gain=2.0, weights=w, rows=rows)
    assert p(mu) == poisson_deviance(b, mu, gain=2.0, weights=w, rows=np.flatnonzero(rows))
    assert np.isclose(p(mu, per_point=True), poisson_deviance(b, mu, gain=2.0, weights=w, rows=rows, per_point=True))


def test_least_squares_is_huber_without_delta():
    b, mu, w = _data()
    assert isinstance(LeastSquares(b), Huber) and Huber(b).huber_delta == np.inf
    assert np.isclose(LeastSquares(b, weights=w)(mu), Huber(b, weights=w)(mu), rtol=1e-12)
    with pytest.raises(ValueError):
        Huber(b, 0.0)


def test_solver_weights_mask_held_out_rows():
    b, _, w = _data()
    rows = np.array([True, False, True, True, False, True])
    sw = Poisson(b, weights=w, rows=rows).solver_weights()
    assert sw.shape == b.shape and np.all(sw[~rows] == 0) and np.allclose(sw[rows], np.broadcast_to(w, b[rows].shape))
    assert Poisson(b, weights=w).solver_weights() is w          # all rows: the weights as given (bitwise the old call)


def test_unsupported_combinations_raise():
    """Every solver takes every loss with L1 and TV; TreeTV (experimental, local basis) is SPDHG's only."""
    from diffractom import TreeTV
    b, _, _ = _data()
    op = object()
    for solver in (FISTA, PDHG, OSEM):
        with pytest.raises(NotImplementedError, match="TreeTV"):
            solver(op, Poisson(b), TreeTV(object(), 0.1))
    with pytest.raises(TypeError):
        FISTA(op, b)
    with pytest.raises(TypeError):
        FISTA(op, Poisson(b), regularizer=0.1)


def test_old_names_warn():
    import diffractom
    for name in ("FISTAHuber", "FISTAPoisson", "PDHGPoisson", "SPDHGPoisson", "OSEMPoisson"):
        with pytest.warns(DeprecationWarning, match=name):
            with pytest.raises(Exception):
                getattr(diffractom, name)(object())


# ---------------------------------------------------------------- GPU: new API == engines called the old way

def _problem():
    from conftest import cl_context
    from diffractom import Material, OrientationSet, SinglePhaseForwardOperator
    ctx, queue = cl_context()
    cfg = {"Nx": 8, "Ny": 8, "translations": np.arange(9), "rotation_angles": np.deg2rad((np.arange(8) + 0.5) * 22.5),
           "rotation_motion": "continuous", "eta_angles": np.deg2rad((np.arange(12) + 0.5) * 30), "energy": 12.398 / 0.35,
           "eta_0_direction": [0, -1, 0], "eta_90_direction": [0, 0, -1]}
    mat = Material.from_lattice_parameters(a=4.05, crystal_system="cubic", wavelength_A=0.35,
                                           hkl_list=np.array([[1, 1, 1], [2, 0, 0], [2, 2, 0]]))
    np.random.seed(5)
    grid = OrientationSet.random_fundamental_zone(6, "cubic", np.deg2rad(6.0))
    op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, max_gb=0.2, normalized=True, pf_mode="sparse",
                                    ctx=ctx, queue=queue)
    rng = np.random.default_rng(3)
    x_true = rng.uniform(0.5, 1.5, op.coeff_shape).astype(np.float32) * op.support_mask()[None]
    gain = 0.02
    b = (rng.poisson(op.direct(x_true) / gain) * gain).astype(np.float32)
    w = np.ones(op.data_shape[2:], np.float32)     # per segment (N_eta, N_rings)
    w.flat[:3] = 0
    return op, b, gain, w


def _old(cls):
    """The engine class, as the old public name constructs it (without the warning)."""
    return cls.__mro__[1]


def test_new_api_equals_old_calls():
    import diffractom as d
    from diffractom.evaluation import block_split, interleaved_subsets
    from diffractom.optimization.streaming import estimate_L_power_streamed
    op, b, gain, w = _problem()
    x0 = lambda: np.zeros(op.coeff_shape, np.float32)
    fitted = block_split(op.data_shape[0], block=2, period=4, held=1)
    # FISTA least squares: L auto = 1.1 x the streamed power estimate (weights <= 1)
    L = 1.1 * estimate_L_power_streamed(op, niter=6, seed=0, verbose=0)
    old = _old(d.FISTAHuber)(op, prox_kind="nonneg", L=L, huber_delta=np.inf).run(x0(), b, 15, weights=w)
    new = FISTA(op, LeastSquares(b, weights=w)).run(15)
    assert np.array_equal(old, new)
    # FISTA Poisson with L1
    old = _old(d.FISTAPoisson)(op, prox_kind="nonneg_l1", lam=0.1).run(x0(), b, 10, weights=w, gain=gain)
    new = FISTA(op, Poisson(b, gain=gain, weights=w), L1(0.1)).run(10)
    assert np.array_equal(old, new)
    # PDHG Poisson
    old = _old(d.PDHGPoisson)(op).run(x0(), b, 10, weights=w, gain=gain)
    new = PDHG(op, Poisson(b, gain=gain, weights=w)).run(10)
    assert np.array_equal(old, new)
    # SPDHG with held-out angles: rows in the loss == subsets of the fitted angles
    old = _old(d.SPDHGPoisson)(op, subsets=interleaved_subsets(fitted, 2)).run(x0(), b, 5, weights=w, gain=gain)
    new = SPDHG(op, Poisson(b, gain=gain, weights=w, rows=fitted), subsets=2).run(5)
    assert np.array_equal(old, new)
    # OSEM
    old = _old(d.OSEMPoisson)(op, subsets=2).run(x0(), b, 5, weights=w, gain=gain)
    new = OSEM(op, Poisson(b, gain=gain, weights=w), subsets=2).run(5)
    assert np.array_equal(old, new)


def test_describe_and_held_out_score():
    op, b, gain, w = _problem()
    from diffractom.evaluation import block_split
    fitted = block_split(op.data_shape[0], block=2, period=4, held=1)
    loss = Poisson(b, gain=gain, weights=w, rows=fitted)
    solver = SPDHG(op, loss, subsets=2)
    x = solver.run(5)
    assert "SPDHG: Poisson loss" in solver.describe() and "rho = " in solver.describe()
    held = loss(op.direct(x), rows=~fitted, per_point=True)
    assert np.isfinite(held) and held > 0
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)   # the new API never warns
        FISTA(op, Poisson(b, gain=gain, weights=w)).run(2)


def test_fista_tv_numpy_in_and_out():
    """FISTA + TV cannot stream the coefficients: NumPy x0 (or None) runs on the GPU and returns NumPy, the same
    iterates as a pyopencl x0."""
    import pyopencl.array as clarray
    op, b, gain, w = _problem()
    solver = lambda: FISTA(op, LeastSquares(b, weights=w), TV(0.05))
    x_none = solver().run(5)
    x0 = np.zeros(op.coeff_shape, np.float32)
    x_np = solver().run(5, x0=x0)
    x_gpu = solver().run(5, x0=clarray.zeros(op.queue, op.coeff_shape, np.float32)).get()
    assert isinstance(x_none, np.ndarray) and isinstance(x_np, np.ndarray)
    assert not x0.any()                                  # x0 is left unchanged
    assert np.array_equal(x_none, x_gpu) and np.array_equal(x_np, x_gpu)
    assert x_gpu.any()


def test_pdhg_least_squares_reaches_the_fista_minimum():
    """PDHG with the least-squares loss (dual step in closed form, automatic rho) converges to the minimum FISTA finds."""
    op, b, gain, w = _problem()
    loss = LeastSquares(b, weights=w)
    x_f = FISTA(op, loss).run(1500)
    solver = PDHG(op, loss)
    x_p = solver.run(1500)
    f_f, f_p = loss(op.direct(x_f)), loss(op.direct(x_p))
    assert "PDHG: LeastSquares loss" in solver.describe()
    assert abs(f_p - f_f) <= 1e-3 * f_f, (f_p, f_f)
    assert np.isclose(solver.iter_stats[-1]["f"], f_p, rtol=1e-3)   # the reported objective is the least-squares value


def test_operators_share_the_default_context():
    """Operators built without ctx/queue share one context and queue per process (exclusive-process GPUs allow a
    single context per device), and that is the context the tests use; a queue alone brings its context."""
    from diffractom import SinglePhaseForwardOperator
    op, b, gain, w = _problem()
    ctx, queue = op.ctx, op.queue
    kw = dict(cfg=op.cfg, material=op.material, grid=op.grid, max_gb=0.2, normalized=True, pf_mode="sparse")
    a = SinglePhaseForwardOperator(**kw)
    c = SinglePhaseForwardOperator(**kw)
    assert a.ctx is c.ctx is ctx and a.queue is c.queue is queue
    assert SinglePhaseForwardOperator(queue=queue, **kw).ctx.int_ptr == ctx.int_ptr   # the same context, a new wrapper
    np.testing.assert_array_equal(a.direct(np.ones(op.coeff_shape, np.float32)),
                                  op.direct(np.ones(op.coeff_shape, np.float32)))
