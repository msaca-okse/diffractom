"""Probed directions formed in the kernels as R(omega node) d(eta node, ring) (coords_storage "factored", automatic
above COORDS_STORED_MAX_GB): the same operator, gradient and adjoint as with the stored table, to float32 rounding."""
import numpy as np
import pytest

from test_subsets import _context, _operator


def _pair(monkeypatch, mode, **kw):
    import diffractom.operators.single_phase.geometry as geo
    ctx, queue = _context()
    a = _operator(ctx, queue, mode, **kw)
    monkeypatch.setattr(geo, "COORDS_STORED_MAX_GB", 0.0)
    b = _operator(ctx, queue, mode, **kw)
    assert not a.coords_factored and b.coords_factored
    assert b.coords_gpu.nbytes < a.coords_gpu.nbytes
    return a, b


@pytest.mark.parametrize("mode", ["sparse", "generated", "dense", "spots"])
def test_factored_coords_forward_adjoint(monkeypatch, mode):
    a, b = _pair(monkeypatch, mode)
    rng = np.random.default_rng(1)
    x = (rng.random(a.coeff_shape) * a.support_mask()[None]).astype(np.float32)
    y = rng.random(a.data_shape).astype(np.float32)
    fa, fb = a.direct(x), b.direct(x)
    assert np.allclose(fa, fb, rtol=1e-4, atol=1e-5 * np.abs(fa).max())
    ga, gb = a.adjoint(y), b.adjoint(y)
    assert np.allclose(ga, gb, rtol=1e-4, atol=1e-5 * np.abs(ga).max())


def test_factored_coords_two_theta_per_reflection(monkeypatch):
    a, b = _pair(monkeypatch, "sparse", reflection_two_theta=True)
    x = (np.random.default_rng(2).random(a.coeff_shape) * a.support_mask()[None]).astype(np.float32)
    fa, fb = a.direct(x), b.direct(x)
    assert np.allclose(fa, fb, rtol=1e-4, atol=1e-5 * np.abs(fa).max())


def test_factored_coords_gradient(monkeypatch):
    from diffractom.differentiable import PFGradient
    a, b = _pair(monkeypatch, "sparse")
    rng = np.random.default_rng(3)
    c = (rng.random(a.coeff_shape) * a.support_mask()[None]).astype(np.float32)
    r = rng.normal(size=a.data_shape).astype(np.float32)
    cu = rng.random(a.data_shape).astype(np.float32)
    out = [PFGradient(o, hessian=True)(c, r, groups=("rot", "sigma"), curv=cu) for o in (a, b)]
    for k in ("rot", "sigma", "hess"):
        u, v = np.asarray(out[0][k], np.float64), np.asarray(out[1][k], np.float64)
        assert np.allclose(u, v, rtol=1e-3, atol=1e-4 * np.abs(u).max()), k
