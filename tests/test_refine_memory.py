"""Memory of the refinement and the SPDHG fit (2026-12-11): SPDHGPoisson.run's workspace, the refiner's default refit
that shares its data and lends its buffers, the memory plans that raise MemoryError before anything is allocated, and
evaluation.poisson_best_scale / Poisson.best_scale (the final global scale)."""
import numpy as np
import pytest

from test_rock_pipeline import _data
from test_subsets import _context, _operator


def _rotated(op, rng, deg=0.3):
    from scipy.spatial.transform import Rotation
    U0 = np.asarray(op.grid_rot_cpu, np.float64).copy()
    d = rng.normal(size=(op.K, 3))
    d *= np.radians(deg) / np.linalg.norm(d, axis=1, keepdims=True)
    return Rotation.from_rotvec(d).as_matrix() @ U0


def test_spdhg_workspace_is_bitwise_the_same():
    """A lent workspace (three data-shaped arrays) gives bitwise the same iterates and leaves the arrays allocated."""
    import pyopencl.array as clarray
    from diffractom import SPDHG, Poisson
    from diffractom.evaluation import block_split
    ctx, queue = _context()
    op = _operator(ctx, queue, "sparse")
    rng = np.random.default_rng(3)
    _, b = _data(op, rng, density=0.15, gain=0.01)
    loss = Poisson(b, gain=0.01, rows=block_split(op.N_Omega))
    x1 = SPDHG(op, loss).run(6)
    ws = tuple(clarray.empty(queue, tuple(op.data_shape), np.float32) for _ in range(3))
    for a in ws:
        a.fill(np.float32(7.0))                       # garbage: the run must not depend on the contents
    x2 = SPDHG(op, loss).run(6, workspace=ws)
    assert np.array_equal(x1, x2)
    assert all(a.get().shape == tuple(op.data_shape) for a in ws)   # still usable (not released)
    with pytest.raises(ValueError):
        SPDHG(op, loss).run(1, workspace=ws[:2])
    with pytest.raises(ValueError):
        SPDHG(op, loss).run(1, workspace=(ws[0], ws[1], clarray.empty(queue, (5,), np.float32)))


def test_refiner_spdhg_refit_is_bitwise_the_old_one():
    """refit="spdhg" (shared data, lent buffers) steps exactly as a new SPDHG with its own arrays; refit_options
    reach the default (OSEM) refit's solver (here the support)."""
    from diffractom import SPDHG, Poisson
    from diffractom.differentiable import OrientationRefiner, set_pf_parameters
    from diffractom.evaluation import block_split
    ctx, queue = _context()
    op = _operator(ctx, queue, "sparse")
    rng = np.random.default_rng(12)
    _, b = _data(op, rng, density=0.15, gain=0.01)
    U0, s0 = np.asarray(op.grid_rot_cpu, np.float64).copy(), np.asarray(op.sigma_cpu).copy()
    U1 = _rotated(op, rng)
    bg = np.full(op.data_shape[1:], 0.02, np.float32).reshape(op.data_shape[1], -1)   # per (translation, segment)
    loss = Poisson(b, gain=0.01, background=bg, rows=block_split(op.N_Omega))
    out = []
    for new in (False, True):
        set_pf_parameters(op, rotations=U1, sigma=s0)
        x0 = SPDHG(op, loss).run(10)
        ref = OrientationRefiner(op, loss, sigma_min=np.deg2rad(0.5))
        solve = None if new else (lambda x: SPDHG(op, loss).run(5, x0=x))
        kw = {} if solve is not None else {"refit": "spdhg"}
        out.append((ref.run(x0, solve=solve, n_steps=3, **kw), [h["f_fit"] for h in ref.history]))
    assert np.array_equal(out[0][0], out[1][0])
    assert out[0][1] == out[1][1]
    supp = np.zeros(op.coeff_shape[1:], bool)
    supp[1:-1, 1:-1] = True
    set_pf_parameters(op, rotations=U1, sigma=s0)
    x0 = SPDHG(op, loss).run(10)
    xs = OrientationRefiner(op, loss, sigma_min=np.deg2rad(0.5)).run(x0, n_steps=1, refit_options={"support": supp})
    assert not np.asarray(xs)[:, ~supp].any()
    with pytest.raises(ValueError):
        OrientationRefiner(op, loss, sigma_min=np.deg2rad(0.5)).run(x0, solve=lambda x: x, refit_options={"rho": 1.0})
    set_pf_parameters(op, rotations=U0, sigma=s0)


def test_memory_plans_raise_before_the_run(monkeypatch):
    """With (pretended) too little free GPU memory, SPDHG and the refiner raise MemoryError up front; a lent
    workspace and data on the GPU shrink SPDHG's plan."""
    import pyopencl.array as clarray
    from diffractom import SPDHG, Poisson
    from diffractom.differentiable import OrientationRefiner
    import diffractom.optimization.spdhg_poisson as sp
    import diffractom.utils.device_memory as dm
    ctx, queue = _context()
    op = _operator(ctx, queue, "sparse")
    _, b = _data(op, np.random.default_rng(1), density=0.15, gain=0.01)
    loss = Poisson(b, gain=0.01)
    s = SPDHG(op, loss)
    s.run(1)
    full = s.engine.memory_plan["data_gb"]
    n = int(np.prod(op.data_shape))
    assert abs(full - (4 * 4 * n + 4) / 1024 ** 3) < 1e-12    # b, y, sig, D and the scalar gain
    ws = tuple(clarray.empty(queue, tuple(op.data_shape), np.float32) for _ in range(3))
    s2 = SPDHG(op, Poisson(clarray.to_device(queue, b), gain=0.01))
    s2.run(1, workspace=ws)
    assert s2.engine.memory_plan["data_gb"] == 4 / 1024 ** 3     # only the scalar gain
    tiny = lambda dev: int(sp.MARGIN_GB * 1024 ** 3) + 1024         # 1 kB free after the margin
    monkeypatch.setattr(sp, "free_device_bytes", tiny)
    monkeypatch.setattr(dm, "free_device_bytes", tiny)
    with pytest.raises(MemoryError):
        SPDHG(op, loss).run(1)
    with pytest.raises(MemoryError):
        OrientationRefiner(op, loss, sigma_min=np.deg2rad(0.5))


def test_poisson_best_scale():
    """The scale minimizes the deviance (a grid around it is never lower); Poisson.best_scale = the function on the
    fitted rows; a scaled prediction gives the inverse scale."""
    from diffractom import Poisson
    from diffractom.evaluation import poisson_best_scale, poisson_deviance
    rng = np.random.default_rng(5)
    shape = (20, 6, 8, 3)
    mu = (rng.random(shape) * 5).astype(np.float32)
    bg = np.full(shape[1:], 0.3, np.float32).reshape(shape[1], -1)
    gain = rng.uniform(0.5, 1.5, shape[2] * shape[3]).astype(np.float32)
    w = (rng.random(shape[2] * shape[3]) > 0.1).astype(np.float32)
    b = rng.poisson(1.3 * mu + bg.reshape(1, shape[1], shape[2], shape[3])).astype(np.float32)
    rows = np.arange(20) % 3 != 0
    kw = dict(gain=gain, weights=w, background=bg, rows=rows)
    s = poisson_best_scale(b, mu, **kw)
    f = poisson_deviance(b, s * mu, **kw)
    for t in (0.98, 0.995, 1.005, 1.02):
        assert poisson_deviance(b, t * s * mu, **kw) > f
    assert abs(s - 1.3) < 0.1
    assert abs(poisson_best_scale(b, 2.0 * mu, **kw) - s / 2) < 1e-6 * s
    loss = Poisson(b, gain=gain, weights=w, background=bg, rows=rows)
    assert loss.best_scale(mu) == s
    assert poisson_best_scale(b, np.zeros_like(mu)) == 1.0
