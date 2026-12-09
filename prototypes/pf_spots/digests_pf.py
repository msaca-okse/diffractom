"""sha256 digests of the operator's PF paths on the README example (pf_mode auto / sparse / generated / dense, a small
memory budget, omega subsets) and SPDHG 5 epochs, with the diffractom on PYTHONPATH (bitwise-check skill).
usage (cwd: a tree with examples/): digests_pf.py OUT.json"""
import hashlib
import json
import sys

import h5py
import numpy as np
import pyopencl as cl
import pyopencl.array as cla

import diffractom
from diffractom import SPDHG, Material, OrientationSet, Poisson, SinglePhaseForwardOperator
from diffractom.evaluation import interleaved_subsets

h = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:20]  # noqa: E731
ctx = cl.create_some_context(interactive=False)
q = cl.CommandQueue(ctx)
out = {"file": diffractom.__file__}
with h5py.File("examples/simulated/example_data.h5", "r") as f:
    data = f["data_array"][...].squeeze()
    lattice, hkl_list, wavelength = f["lattice"][...], f["hkl_list"][...], float(f["wavelength"][...])
N_Omega, My, N_eta, N_rings = data.shape
cfg = {"Nx": 99, "Ny": 99, "translations": np.arange(My),
       "rotation_angles": np.deg2rad((np.arange(N_Omega) + 0.5) * 180 / N_Omega), "rotation_motion": "continuous",
       "eta_angles": np.deg2rad((np.arange(N_eta) + 0.5) * 360 / N_eta), "eta_0_direction": [0, -1, 0]}
mat = Material.from_lattice_parameters(lattice_matrix=lattice, crystal_system="cubic", wavelength_A=wavelength,
                                       hkl_list=hkl_list)
mats = np.load("examples/simulated/apriori_grid.npy")
subs = interleaved_subsets(np.arange(N_Omega), 8)
cases = {"auto": {}, "sparse": {"pf_mode": "sparse"}, "generated": {"pf_mode": "generated"},
         "dense": {"pf_mode": "dense"}, "auto_small": {"max_gb": 0.02}, "auto_tiny": {"max_gb": 0.004}}
for sd in (0.5, 2.0):
    grid = OrientationSet.from_matrices(mats, np.deg2rad(sd))
    for name, kw in cases.items():
        op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, ctx=ctx, queue=q, normalized=True, **kw)
        key = f"{sd}_{name}"
        out[key + "_mode"] = f"{op.pf_mode} {getattr(op, 'pf_storage', '')} {len(op.batches)}"
        rng = np.random.default_rng(0)
        x = rng.random(op.coeff_shape).astype(np.float32)
        out[key + "_fwd"] = h(op.direct(x))
        out[key + "_adj"] = h(op.adjoint(data))
        if op.pf_mode != "dense":
            op.set_omega_subsets(subs)
            xd = cla.to_device(q, x)
            ds = cla.empty(q, op.subset_data_shape(3), np.float32)
            op.direct_cl(xd, ds, subset=3)
            out[key + "_fwd_sub3"] = h(ds.get())
            if name in ("auto", "auto_small"):
                sol = SPDHG(op, Poisson(data), subsets=8)
                out[key + "_spdhg_5"] = h(sol.run(5))
        print(key, out[key + "_mode"], flush=True)
        op.free_memory()
        del op
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("wrote", sys.argv[1], len(out), "keys")
