"""Al1050 (examples/al1050_odf_basis, inputs in the cwd): pf_mode "spots" vs the default.
usage: bench_al.py heldout <omega_bin> <out json>      basis from a coarse bulk ODF (saved), SPDHG 30 epochs with
                                                        pf_mode sparse and spots, held-out deviance per point
       bench_al.py odf <omega_bin> <out json> <mode ...> the notebook's bulk ODF (reconstruct_odf) per pf_mode: time,
                                                        PF memory per level; basis + SPDHG (default operator) held-out
GPU job, -n 4 rusage[mem=16GB]."""
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402

part, omega_bin, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
modes = sys.argv[4:]
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.getcwd())
nb = json.load(open(os.path.join(W, "examples/al1050_odf_basis/al1050_odf_basis.ipynb")))
cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
ns = {"__name__": "__main__", "display": print}
for c in cells[:7]:
    exec("".join(c["source"]).replace("OMEGA_BIN = 12", f"OMEGA_BIN = {omega_bin}"), ns)
import diffractom.odf_basis as ob  # noqa: E402
from diffractom import OrientationSet, Poisson, SPDHG, SinglePhaseForwardOperator, rotation_angles_from_frames  # noqa
from diffractom.evaluation import block_split  # noqa: E402

arr, cfg, mat, weights, gain, data = (ns[k] for k in ("arr", "cfg", "mat", "weights", "gain", "data"))
N_Omega = arr.shape[0]
fitted = block_split(N_Omega)
loss = Poisson(arr, gain=gain, weights=weights, rows=fitted)
res = json.load(open(out)) if os.path.exists(out) else {}
res["N_Omega"] = N_Omega
SCR = os.environ.get("PF_SPOTS_SCRATCH", "pf_spots_check")  # outputs (dumps, models, logs)


def pf_bytes(op):
    if op.pf_mode == "spots":
        return op.pf_spots.nbytes()
    n = sum(a.nbytes for sb in (op.sparse_batches or []) if sb for a in sb.values())
    return n + (op.pf_gen.nbytes() if op.pf_gen is not None else 0)


def spdhg(grid, mode, seed=0):
    t0 = time.perf_counter()
    op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, normalized=True, pf_mode=mode)
    op.queue.finish()
    setup = time.perf_counter() - t0
    t0 = time.perf_counter()
    x = SPDHG(op, loss, seed=seed).run(30)
    t = time.perf_counter() - t0
    mu = op.direct(x)
    r = dict(pf_mode=op.pf_mode, setup_s=setup, spdhg_s=t, pf_MB=pf_bytes(op) / 2**20, K=op.K,
             held=float(loss(mu, rows=~fitted, per_point=True)), fit=float(loss(mu, rows=fitted, per_point=True)))
    if op.pf_mode == "spots":
        r.update(spots=int(op.pf_spots.n_spots), chunks=int(op.pf_spots.n_chunks), build_s=op.pf_spots.build_seconds)
    else:
        r.update(nnz=int(getattr(op, "sparse_nnz", 0) or 0))
    op.free_memory()
    return r


def odf(mode, b, angles):
    cfg_c = dict(cfg)
    cfg_c["rotation_angles"] = angles
    info = []
    orig = ob.bulk_operator

    def wrapped(*a, **kw):
        t0 = time.perf_counter()
        op = orig(*a, **kw)
        op.queue.finish()
        info.append(dict(K=op.K, pf_mode=op.pf_mode, pf_MB=pf_bytes(op) / 2**20, op_MB=op.device_bytes() / 2**20,
                         build_s=time.perf_counter() - t0))
        return op
    ob.bulk_operator = wrapped
    try:
        t0 = time.perf_counter()
        levels = ob.reconstruct_odf(cfg_c, mat, b, weights=weights, spacing=np.deg2rad(4.0), levels=3,
                                    sigma_factor=0.6, niter_first=50, niter_between=50, niter=60, keep_mass=0.99,
                                    pf_mode=mode)
        total = time.perf_counter() - t0
    finally:
        ob.bulk_operator = orig
    for i, lv in zip(info, levels):
        i.update(seconds=lv.seconds, residual=lv.residual)
    return levels, total, info


if part == "heldout":
    path = os.path.join(SCR, f"al_basis_ob{omega_bin}.npz")
    if not os.path.exists(path):
        k = 5    # the basis from a bulk ODF on 5x coarser rotation bins (the fit below uses all bins)
        bc = arr.reshape(N_Omega // k, k, *arr.shape[1:]).mean(axis=1)
        ang = (rotation_angles_from_frames(np.deg2rad(data.omega_deg[:ns["N_FRAMES"]]), "start",
                                           frames_per_bin=omega_bin * k) - ns["OMEGA_OFFSET"])
        levels, _, _ = odf("auto", bc, ang)
        basis = ob.basis_from_odf(levels[-1], mat, rel=0.03, min_distance=np.deg2rad(0.4))
        np.savez(path, basis=basis, sigma=levels[-1].sigma)
    z = np.load(path)
    grid = OrientationSet.from_matrices(z["basis"], float(z["sigma"]))
    for mode in ("sparse", "spots"):
        res[mode] = spdhg(grid, mode)
        print(mode, res[mode], flush=True)
        json.dump(res, open(out, "w"), indent=1)
    res["sparse_seed1"] = spdhg(grid, "sparse", seed=1)
    print("sparse seed 1", res["sparse_seed1"], flush=True)
    json.dump(res, open(out, "w"), indent=1)
else:
    for mode in modes:
        levels, total, info = odf(mode, arr, cfg["rotation_angles"])
        basis = ob.basis_from_odf(levels[-1], mat, rel=0.03, min_distance=np.deg2rad(0.4))
        grid = OrientationSet.from_matrices(basis, levels[-1].sigma)
        r = dict(odf_s=total, levels=info, K_basis=len(grid))
        print(mode, "ODF", total, info, flush=True)
        r["spdhg"] = spdhg(grid, "auto")
        res[mode] = r
        print(mode, r, flush=True)
        json.dump(res, open(out, "w"), indent=1)
