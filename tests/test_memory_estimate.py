"""estimate_memory: the operator parts measured on a sample of the orientations match the full operator's
device_bytes; the coefficient count of a local basis is exact; the solver part IS the solver's own plan_memory, so it
matches the plan of the real solver buffer by buffer."""
import numpy as np
import pytest

GB = 1024 ** 3


def _problem(K=40):
    from diffractom import OrientationSet, Material
    mat = Material.from_lattice_parameters(a=4.05, b=4.05, c=4.05, alpha=90, beta=90, gamma=90, crystal_system="cubic",
                                           wavelength_A=0.35, hkl_list=np.array([[1, 1, 1], [2, 0, 0], [2, 2, 0]]))
    cfg = {"Nx": 20, "Ny": 20, "translations": np.arange(21), "rotation_axis_position": (21 - 1) / 2 - 0.5,
           "rotation_angles": np.deg2rad((np.arange(30) + 0.5) * 12), "rotation_motion": "continuous",
           "eta_angles": np.deg2rad((np.arange(36) + 0.5) * 10), "energy": 12.398 / 0.35,
           "eta_0_direction": [0, -1, 0]}
    np.random.seed(5)
    grid = OrientationSet.random_fundamental_zone(K, "cubic", np.deg2rad(4.0))
    return cfg, mat, grid


def _ctx():
    from conftest import cl_context
    return cl_context()


def _buffers(plan):
    return [(b.name, b.nbytes, b.count) for b in plan.buffers]


@pytest.mark.parametrize("mode", ["sparse", "spots"])
def test_operator_parts_match_device_bytes(mode):
    from diffractom import SinglePhaseForwardOperator, estimate_memory
    ctx, queue = _ctx()
    cfg, mat, grid = _problem()
    est = estimate_memory(cfg, mat, grid, pf_mode=mode, n_sample=12, ctx=ctx, queue=queue, max_gb=0.05,
                          normalized=True)
    op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, pf_mode=mode, ctx=ctx, queue=queue, max_gb=0.05,
                                    normalized=True)
    real = op.device_bytes() / GB
    assert est.pf_mode == mode
    assert est.info["n_coef"] == int(np.prod(op.coeff_shape))
    assert tuple(est.info["data_shape"]) == tuple(op.data_shape)
    assert abs(est.operator_gb - real) <= 0.25 * real, (est.operator_gb, real, str(est))
    op.free_memory()


def test_auto_and_devices():
    from diffractom import estimate_memory
    from diffractom.memory import Device
    ctx, queue = _ctx()
    cfg, mat, grid = _problem()
    est = estimate_memory(cfg, mat, grid, n_sample=12, ctx=ctx, queue=queue, normalized=True, device="A100-80")
    assert set(est.pf_modes) == {"sparse", "spots"}
    assert est.pf_mode == "sparse" and est.fits          # tiny problem: the stored matrix fits
    tiny = Device(total=GB, max_alloc=GB // 4, free=0, name="tiny")
    small = estimate_memory(cfg, mat, grid, n_sample=12, ctx=ctx, queue=queue, normalized=True, device=tiny)
    assert small.pf_mode == "spots" and not small.fits and small.problems()
    assert "PF matrix" in str(est) and "does NOT fit" in str(small)


def test_local_basis_exact_coefficients():
    from diffractom import estimate_memory
    from diffractom.experimental import LocalSinglePhaseForwardOperator, LocalSupport
    ctx, queue = _ctx()
    cfg, mat, grid = _problem()
    rng = np.random.default_rng(1)
    k, iy, ix = [], [], []
    for kk in range(len(grid)):            # each orientation in a random 5 x 5 block
        y0, x0 = rng.integers(0, 15, 2)
        yy, xx = np.mgrid[y0:y0 + 5, x0:x0 + 5]
        k.append(np.full(25, kk)); iy.append(yy.ravel()); ix.append(xx.ravel())
    sup = LocalSupport(np.concatenate(k), np.concatenate(iy), np.concatenate(ix), len(grid), (20, 20))
    est = estimate_memory(cfg, mat, grid, support=sup, pf_mode="sparse", n_sample=12, ctx=ctx, queue=queue,
                          normalized=True)
    op = LocalSinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, support=sup, pf_mode="sparse", ctx=ctx,
                                         queue=queue, normalized=True)
    assert est.info["n_coef"] == op.n_coef and est.info["pairs"] == op.support.n_pairs
    real = op.device_bytes() / GB
    assert abs(est.operator_gb - real) <= 0.3 * real, (est.operator_gb, real, str(est))
    op.free_memory()


@pytest.mark.parametrize("solver,sparse", [("osem", True), ("osem", False), ("spdhg", True), ("spdhg", False)])
def test_solver_part_is_the_solvers_plan(solver, sparse):
    from diffractom import SinglePhaseForwardOperator, OSEM, SPDHG, Poisson, estimate_memory
    from diffractom.optimization.sparse_counts import SparseCounts
    ctx, queue = _ctx()
    cfg, mat, grid = _problem()
    op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, pf_mode="sparse", ctx=ctx, queue=queue,
                                    normalized=True)
    rng = np.random.default_rng(3)
    x = (rng.random(op.coeff_shape) * (rng.random(op.coeff_shape) < 0.2)).astype(np.float32)
    b = rng.poisson(op.direct(x) * 5).astype(np.float32)
    if sparse:
        b = SparseCounts.from_dense(b)
    S = {"osem": OSEM, "spdhg": SPDHG}[solver]
    real = S(op, Poisson(b), subsets=2).plan_memory()
    est = estimate_memory(cfg, mat, grid, data=b if sparse else None, solver=solver, subsets=2, pf_mode="sparse",
                          n_sample=12, ctx=ctx, queue=queue, normalized=True)
    assert _buffers(est.plan) == _buffers(real), (str(est.plan), str(real))
    assert {k: v for k, v in est.plan.items() if not k.endswith("_gb")} == \
        {k: v for k, v in real.items() if not k.endswith("_gb")}
    op.free_memory()


def test_counted_cells_as_a_number():
    from diffractom import estimate_memory
    ctx, queue = _ctx()
    cfg, mat, grid = _problem()
    est = estimate_memory(cfg, mat, grid, data=5000, solver="osem", subsets=2, pf_mode="sparse", n_sample=12,
                          ctx=ctx, queue=queue, normalized=True)
    assert est.plan["nnz"] == 5000 and est.host_gb > 0


def test_unknown_solver():
    from diffractom import estimate_memory
    cfg, mat, grid = _problem()
    with pytest.raises(ValueError, match="solver"):
        estimate_memory(cfg, mat, grid, solver="fista")
