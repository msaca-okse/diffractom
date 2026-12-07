"""Every solver with every loss and regularizer: on one small problem all minimize the same objective (loss + L1 +
TV over x >= 0), so they reach the same value. FISTA, PDHG, SPDHG and MLEM converge to it; OSEM with subsets ends
near it. The objective is computed on the host the same way for all."""
import numpy as np
import pytest

CFG = {"Nx": 12, "Ny": 12, "translations": np.arange(13), "rotation_angles": np.deg2rad((np.arange(24) + 0.5) * 7.5),
       "rotation_motion": "continuous", "eta_angles": np.deg2rad((np.arange(24) + 0.5) * 15), "eta_0_direction": [0, -1, 0],
       "eta_90_direction": [0, 0, -1], "energy": 12.398 / 0.35}


def _tv(x):
    gx = np.zeros(x.shape)
    gy = np.zeros(x.shape)
    gx[:, :, :-1] = np.diff(x, axis=2)
    gy[:, :-1, :] = np.diff(x, axis=1)
    return float(np.sqrt(gx ** 2 + gy ** 2).sum())


@pytest.fixture(scope="module")
def problem():
    from conftest import cl_context
    from diffractom import Material, OrientationSet, SinglePhaseForwardOperator
    ctx, q = cl_context()
    mat = Material.from_lattice_parameters(a=4.05, b=4.05, c=4.05, alpha=90, beta=90, gamma=90, crystal_system="cubic",
                                           wavelength_A=0.35, hkl_list=np.array([[1, 1, 1], [2, 0, 0], [2, 2, 0]]))
    grid = OrientationSet.random_fundamental_zone(8, "cubic", np.deg2rad(6.0), seed=3)
    op = SinglePhaseForwardOperator(CFG, mat, grid, normalized=True, pf_mode="sparse", ctx=ctx, queue=q)
    rng = np.random.default_rng(0)
    K, Ny, Nx = op.coeff_shape
    yy, xx = np.mgrid[:Ny, :Nx]
    x_true = np.zeros(op.coeff_shape, np.float32)
    for k in range(K):
        x_true[k] = ((np.hypot(yy - rng.uniform(2, Ny - 2), xx - rng.uniform(2, Nx - 2)) < rng.uniform(2, 4))
                     * rng.uniform(0.5, 1.5))
    mu = op.direct(x_true)
    scale = 30.0 / float(mu[mu > 0].mean())
    b = (rng.poisson(mu * scale) / scale).astype(np.float32)
    b_out = b.copy()
    b_out[rng.random(b.shape) < 0.002] += 20 * float(b.max())
    w = np.ones(op.data_shape[2:], np.float32)
    w[3, 1] = 0.0
    return op, x_true, mu, b, b_out, np.float32(1 / scale), w


@pytest.mark.parametrize("loss_name", ["LeastSquares", "Huber", "Poisson"])
@pytest.mark.parametrize("reg_name", ["L1", "TV", "L1+TV"])
def test_all_solvers_reach_the_same_objective(problem, loss_name, reg_name):
    from diffractom import FISTA, L1, OSEM, PDHG, SPDHG, TV, Huber, LeastSquares, Poisson
    op, x_true, mu, b, b_out, gain, w = problem
    loss = {"LeastSquares": lambda: LeastSquares(b, weights=w),
            "Huber": lambda: Huber(b_out, delta=0.5 * float(b.std()), weights=w),
            "Poisson": lambda: Poisson(b, gain=gain, weights=w)}[loss_name]()
    f0 = loss(mu)
    l1w = 0.02 * f0 / float(x_true.sum()) if "L1" in reg_name else 0.0
    tvw = 0.02 * f0 / _tv(x_true) if "TV" in reg_name else 0.0
    regs = ([L1(l1w)] if l1w else []) + ([TV(tvw)] if tvw else [])

    def objective(x):
        return loss(op.direct(x), rows="all") + l1w * float(x.sum(dtype=np.float64)) + tvw * _tv(x)

    obj = {"FISTA": objective(FISTA(op, loss, regs, support=None).run(400)),
           "PDHG": objective(PDHG(op, loss, regs, support=None).run(600)),
           "SPDHG": objective(SPDHG(op, loss, regs, subsets=4, support=None).run(200)),
           "MLEM": objective(OSEM(op, loss, regs, subsets=None, support=None).run(600)),
           "OSEM": objective(OSEM(op, loss, regs, subsets=4, support=None).run(60))}
    best = min(obj.values())
    gaps = {k: (v - best) / abs(best) for k, v in obj.items()}
    assert all(np.isfinite(v) for v in obj.values()), obj
    assert max(gaps[k] for k in ("FISTA", "PDHG", "SPDHG")) < 5e-3, gaps
    assert gaps["MLEM"] < 1e-2 and gaps["OSEM"] < 2e-2, gaps


def test_least_squares_and_huber_without_delta_are_the_same_run(problem):
    """LeastSquares and Huber(delta=inf) run the same kernels: the same iterates."""
    from diffractom import PDHG, SPDHG, TV, Huber, LeastSquares
    op, _, _, b, _, _, w = problem
    for solver in (lambda l: PDHG(op, l, TV(0.1)).run(20), lambda l: SPDHG(op, l, subsets=4).run(5)):
        assert np.array_equal(solver(LeastSquares(b, weights=w)), solver(Huber(b, weights=w)))
