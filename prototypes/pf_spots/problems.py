"""Benchmark problems for pf_mode "spots": the README example and Al1050 (examples/al1050_odf_basis, inputs in
AL_RUN). load(name) -> dict(data, cfg, mat, grid, loss, fitted, gain, weights)."""
import json
import os
import sys

import numpy as np

W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
AL_RUN = "/dtu-compute/msaca/claude_scratch/gpu_profile/al_run"
AL_BASIS = "/dtu-compute/msaca/claude_scratch/pf_spots_check/al_basis_ob{}.npz"


def load_al(omega_bin=12, stride=1):
    import matplotlib
    matplotlib.use("Agg")
    from diffractom import OrientationSet, Poisson
    from diffractom.evaluation import block_split
    cwd = os.getcwd()
    os.chdir(AL_RUN)
    sys.path.insert(0, AL_RUN)
    nb = json.load(open(os.path.join(W, "examples/al1050_odf_basis/al1050_odf_basis.ipynb")))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    ns = {"__name__": "__main__", "display": lambda *a, **k: None}
    for c in cells[:7]:
        exec("".join(c["source"]).replace("OMEGA_BIN = 12", f"OMEGA_BIN = {omega_bin}"), ns)
    os.chdir(cwd)
    arr, cfg, mat, weights, gain = (ns[k] for k in ("arr", "cfg", "mat", "weights", "gain"))
    fitted = block_split(arr.shape[0])
    z = np.load(AL_BASIS.format(omega_bin))
    basis = z["basis"][::stride]          # stride > 1: a reduced basis (every stride-th orientation)
    return dict(data=arr, cfg=cfg, mat=mat, fitted=fitted, gain=gain, weights=weights, basis=basis,
                sigma=float(z["sigma"]), grid=lambda s=None: OrientationSet.from_matrices(
                    basis, float(z["sigma"]) if s is None else s),
                loss=Poisson(arr, gain=gain, weights=weights, rows=fitted))


def load_readme():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from dump_readme import readme_problem
    from diffractom import OrientationSet, Poisson
    from diffractom.evaluation import block_split
    data, cfg, mat, mats = readme_problem()
    fitted = block_split(data.shape[0])
    return dict(data=data, cfg=cfg, mat=mat, fitted=fitted, basis=mats,
                grid=lambda s: OrientationSet.from_matrices(mats, s), loss=Poisson(data, rows=fitted))


def load(name, omega_bin=12):
    """'readme', 'al' (Al1050 OB12, the stored basis) or 'alN' (every N-th orientation of it)."""
    return load_al(omega_bin, int(name[2:] or 1)) if name.startswith("al") else load_readme()


def pf_bytes(op):
    if op.pf_mode == "spots":
        return op.pf_spots.nbytes()
    n = sum(a.nbytes for sb in (op.sparse_batches or []) if sb for a in sb.values())
    return n + (op.pf_gen.nbytes() if getattr(op, "pf_gen", None) is not None else 0)
