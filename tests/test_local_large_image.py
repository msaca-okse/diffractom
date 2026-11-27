"""The local-basis operator has no (Nx, Ny, K_batch) image buffers, so a large image with large orientation batches must
not hit the 2^31-element check of SinglePhaseForwardOperator's image batch (2026-11-27: 1616 x 1616 steel images with
4-ring phases failed at set-up)."""
import numpy as np


def test_large_image_large_batch():
    from conftest import cl_context
    from diffractom import LocalSinglePhaseForwardOperator, LocalSupport, Material, OrientationSet
    ctx, q = cl_context()
    mat = Material.from_lattice_parameters(a=2.87, alpha=90, beta=90, gamma=90, crystal_system="cubic", wavelength_A=0.18,
                                           hkl_list=np.array([[1, 1, 0], [2, 0, 0]]))
    n, K = 2100, 520                                     # n * n * K = 2.3e9 > 2^31
    cfg = {"Nx": n, "Ny": n, "My": 48, "N_Omega": 12, "angle_range": [0, 180], "cor_offset": 0.0, "N_eta": 36,
           "eta_angle_range": [-180, 180], "energy": 12.398 / 0.18, "k_direction_0": [0, 0, 1], "p_direction_0": [1, 0, 0],
           "detector_direction_origin": [0, 0, 1], "detector_direction_positive_90": [0, -1, 0]}
    np.random.seed(3)
    grid = OrientationSet.random_fundamental_zone(K, "cubic", np.deg2rad(2.0))
    rng = np.random.default_rng(0)
    k = np.arange(K); iy = n // 2 - 20 + rng.integers(0, 40, K); ix = n // 2 - 20 + rng.integers(0, 40, K)
    op = LocalSinglePhaseForwardOperator(cfg, mat, grid, 2.0, support=LocalSupport(k, iy, ix, K, (n, n)), normalized=True,
                                         restrict_to_fov=False, ctx=ctx, queue=q)
    assert n * n * op.K_batch_max >= 2**31
    x = rng.random(op.coeff_shape).astype(np.float32)
    y = rng.random(op.data_shape).astype(np.float32)
    ax = op.direct(x)
    assert np.isfinite(ax).all() and ax.sum() > 0
    lhs, rhs = float(np.vdot(ax, y)), float(np.vdot(x, op.adjoint(y)))
    assert abs(lhs - rhs) <= 1e-3 * abs(lhs)
