"""eta_angles running downward (negated, as upgrade_cfg writes them for data whose eta ran the other way): the
generated sparse PF matrix must find the same entries as the dense PF (it used to find none: the candidate search
assumed an increasing eta)."""
import numpy as np
import pytest

from test_subsets import _context


def _op(ctx, queue, pf_mode, sign, rule=None):
    from diffractom import OrientationSet, Material, SinglePhaseForwardOperator
    mat = Material.from_lattice_parameters(a=4.05, b=4.05, c=4.05, alpha=90, beta=90, gamma=90, crystal_system="cubic",
                                           wavelength_A=0.35, hkl_list=np.array([[1, 1, 1], [2, 0, 0], [2, 2, 0]]))
    cfg = {"Nx": 16, "Ny": 16, "translations": np.arange(17), "rotation_axis_position": 7.5,
           "rotation_angles": np.deg2rad((np.arange(24) + 0.5) * 7.5), "rotation_motion": "continuous",
           "eta_angles": sign * np.deg2rad((np.arange(36) + 0.5) * 10), "energy": 12.398 / 0.35,
           "eta_0_direction": [0, -1, 0]}
    np.random.seed(5)
    grid = OrientationSet.random_fundamental_zone(20, "cubic", np.deg2rad(4.0))
    kw = {} if rule is None else {"quadrature": rule}
    return SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, max_gb=0.2, normalized=True, pf_mode=pf_mode,
                                      ctx=ctx, queue=queue, **kw)


@pytest.mark.parametrize("rule", [None, "midpoint"])
@pytest.mark.parametrize("sign", [1, -1])
def test_generated_matches_dense(sign, rule):
    from diffractom import QuadratureRule
    ctx, queue = _context()
    r = None if rule is None else QuadratureRule(1, 1, 1, 2)
    dense = _op(ctx, queue, "dense", sign, r)
    gen = _op(ctx, queue, "generated", sign, r)
    x = (np.random.default_rng(1).random(dense.coeff_shape) * dense.support_mask()[None]).astype(np.float32)
    a, b = np.asarray(dense.direct(x)), np.asarray(gen.direct(x))
    assert np.abs(b).max() > 0
    np.testing.assert_allclose(b, a, rtol=2e-4, atol=2e-5 * np.abs(a).max())
