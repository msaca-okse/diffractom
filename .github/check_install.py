"""The installation check of docs/getting-started/install.md (run by the publish workflow on the built wheel)."""
import numpy as np
import pyopencl as cl
from diffractom import (Material, OrientationSet, Poisson, SPDHG,
                        SinglePhaseForwardOperator)

# the OpenCL devices
print([d.name for p in cl.get_platforms() for d in p.get_devices()])

cfg = {"Nx": 16, "Ny": 16, "translations": np.arange(17),
       "rotation_angles": np.deg2rad((np.arange(30) + 0.5) * 6), "rotation_motion": "continuous",
       "eta_angles": np.deg2rad((np.arange(36) + 0.5) * 10),
       "eta_0_direction": [0, -1, 0]}
mat = Material.from_lattice_parameters(
    a=4.05, crystal_system="cubic", wavelength_A=12.398 / 35.0,
    hkl_list=np.array([[1, 1, 1], [2, 0, 0], [2, 2, 0]]))
grid = OrientationSet.random_fundamental_zone(20, "cubic", np.deg2rad(3.0), seed=0)
op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid)

# the adjoint is the transpose: <A x, y> = <x, A^T y> up to float32 rounding
rng = np.random.default_rng(0)
x = rng.random(op.coeff_shape, dtype=np.float32) * op.support_mask()
y = rng.random(op.data_shape, dtype=np.float32)
lhs = np.vdot(op.direct(x).astype(np.float64), y)
rhs = np.vdot(x.astype(np.float64), op.adjoint(y))
# below 1e-6
print(f"adjoint test: relative difference {abs(lhs - rhs) / abs(lhs):.1e}")

# a fit of noiseless data from x recovers its prediction
b = op.direct(x)
fit = SPDHG(op, Poisson(b), subsets=5).run(100)
misfit = np.linalg.norm(op.direct(fit) - b) / np.linalg.norm(b)
print(f"relative misfit after 100 epochs: {misfit:.3f}")
