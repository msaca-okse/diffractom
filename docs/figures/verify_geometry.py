"""Runs the real operator on one voxel and one orientation for several cfg variants and writes what it computes
(where the voxel lands on the detector at every omega, and the pole-figure map), so that the figures' JavaScript
geometry (docs/_static/widgets/dt_geom.js) can be compared with it: verify_geometry.test.js. Needs a GPU.

    python docs/figures/verify_geometry.py OUT.json
"""
import json
import sys

import numpy as np
import pyopencl as cl
from scipy.spatial.transform import Rotation

from diffractom import OrientationSet, Material, SinglePhaseForwardOperator

ctx = cl.create_some_context(interactive=False)
queue = cl.CommandQueue(ctx)
WL = 0.35
BASE = dict(Nx=31, Ny=31, My=41, N_Omega=180, angle_range=[0, 180], cor_offset=0, N_eta=360, eta_angle_range=[0, 360],
            energy=12.398 / WL, k_direction_0=[0, 0, 1], p_direction_0=[1, 0, 0],
            detector_direction_origin=[0, -1, 0], detector_direction_positive_90=[0, 0, -1])
VARIANTS = {
    "readme": {},
    "full_turn": dict(angle_range=[0, 360]),
    "decreasing": dict(angle_range=[180, 0]),
    "cor": dict(cor_offset=3.5),
    "det_flip": dict(detector_direction_origin=[0, 1, 0], detector_direction_positive_90=[0, 0, 1]),
    "det_turned": dict(detector_direction_origin=[0, 0, 1], detector_direction_positive_90=[0, -1, 0]),
}
HKL = [(1, 1, 1), (2, 0, 0)]
U = Rotation.from_euler("zxz", [33, 57, 12], degrees=True).as_matrix()
SIGMA = np.deg2rad(4.0)
IY, IX = 21, 8
out = {"cases": [], "U": U.ravel().tolist(), "sigma": SIGMA, "iy": IY, "ix": IX, "wavelength": WL}
mat = Material.from_lattice_parameters(a=4.05, space_group_number=225, wavelength_A=WL, hkl_list=HKL)
grid = OrientationSet.from_matrices(U[None], SIGMA)
for name, v in VARIANTS.items():
    cfg = {**BASE, **v}
    op = SinglePhaseForwardOperator(cfg, mat, grid, max_gb=1.0, normalized=True, ctx=ctx, queue=queue,
                                    quadrature="midpoint", projector="native", reserve_coefficient_arrays=0)
    x = np.zeros(op.coeff_shape, np.float32)
    x[0, IY, IX] = 1.0
    d = np.asarray(op.direct(x))                       # (N_Omega, My, N_eta * N_rings)
    d = d.reshape(cfg["N_Omega"], cfg["My"], cfg["N_eta"], len(HKL))
    # where the voxel is on the detector at each omega: centroid over the bins, from the projection summed over segments
    prof = d.sum(axis=(2, 3))
    keep = prof.sum(axis=1) > 0
    bins = np.arange(cfg["My"])
    centroid = np.where(keep, (prof * bins).sum(axis=1) / np.maximum(prof.sum(axis=1), 1e-30), np.nan)
    # the PF map of each ring: sum over the detector bins removes the (unit-mass) projection
    pf = d.sum(axis=1)                                  # (N_Omega, N_eta, N_rings)
    # keep the file small: the top 400 entries of each ring and a coarse check of the zeros
    entry = {"name": name, "cfg": cfg, "centroid": [None if np.isnan(c) else float(c) for c in centroid],
             "two_theta": np.asarray(op.two_theta_peaks, float).tolist(), "n_axes": np.asarray(op.axis_count_cpu).tolist(),
             "axes": np.asarray(op.pole_axes_cpu, float).tolist(), "pf": []}
    for r in range(len(HKL)):
        m = pf[..., r]
        idx = np.argsort(m.ravel())[::-1][:400]
        io, ie = np.unravel_index(idx, m.shape)
        entry["pf"].append(dict(o=io.tolist(), e=ie.tolist(), v=m[io, ie].astype(float).tolist(), total=float(m.sum())))
    out["cases"].append(entry)
    op.free_memory()
    print(name, "ok", flush=True)
json.dump(out, open(sys.argv[1], "w"))
