"""Spot models vs the exact dense PF of the README operator (dump_readme.py output). CPU job.
usage: compare.py <dump dir> <out dir> <sigma_deg ...>
Writes <out>/cmp_s<sigma>.json (errors, sizes) and <out>/model_s<sigma>_<name>.npz (sparse PF, for fit_readme.py)."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spots import Problem, load, omega_nodes, to_dense, wrap  # noqa: E402


def axis_distance(g, C, e_lo, de):
    """(C,) distance (rad) of every eta bin center from the eta where the probed direction is closest to the axis."""
    k = np.asarray(g["rot_axis"], float)
    ek = np.arctan2(k @ np.asarray(g["e90"], float), k @ np.asarray(g["e0"], float))
    ec = e_lo + (np.arange(C) + 0.5) * de
    return np.minimum(np.abs(wrap(ec - ek)), np.abs(wrap(ec - ek - np.pi)))


BANDS = [(0, 5), (5, 15), (15, 30), (30, 91)]


def metrics(model, ref, dist):
    d = (model - ref).astype(np.float64)
    ref = ref.astype(np.float64)
    nr = np.sqrt(np.sum(ref ** 2, axis=(0, 2, 3)))
    nd = np.sqrt(np.sum(d ** 2, axis=(0, 2, 3)))
    row = nd / np.maximum(nr, 1e-30)
    out = dict(overall=float(np.sqrt(np.sum(d ** 2) / np.sum(ref ** 2))),
               row_median=float(np.median(row)), row_p95=float(np.percentile(row, 95)), row_max=float(row.max()),
               maxabs_rel_peak=float(np.abs(d).max() / np.abs(ref).max()),
               sum_ratio=float(model.sum() / ref.sum()))
    e2 = np.sum(d ** 2, axis=(0, 1, 3))
    r2 = np.sum(ref ** 2, axis=(0, 1, 3))
    deg = np.degrees(dist)
    for lo, hi in BANDS:
        m = (deg >= lo) & (deg < hi)
        out[f"band_{lo}_{hi}"] = dict(rel=float(np.sqrt(e2[m].sum() / max(r2[m].sum(), 1e-30))),
                                      err_share=float(e2[m].sum() / e2.sum()), ref_share=float(r2[m].sum() / r2.sum()),
                                      bins_share=float(m.mean()))
    return out


def save_sparse(path, pf):
    flat = pf.astype(np.float32).reshape(-1)
    idx = np.flatnonzero(flat)
    np.savez(path, shape=np.array(pf.shape), idx=idx, val=flat[idx])


if __name__ == "__main__":
    dump, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for sd in [float(s) for s in sys.argv[3:]]:
        res = {}
        g, shape, idx, val = load(os.path.join(dump, f"readme_s{sd:g}_op.npz"))
        exact = to_dense(shape, idx, val)
        gr, _, idx_r, val_r = load(os.path.join(dump, f"readme_s{sd:g}_ref.npz"))
        ref = to_dense(shape, idx_r, val_r)
        pr = Problem(g)
        R, K, C, P = shape
        dist = axis_distance(g, C, pr.e_lo, pr.de)
        res["shape"] = shape
        res["nnz_exact"] = int(len(idx))
        res["nnz_per_k"] = len(idx) / K
        res["quad_S"] = [int(g["S"]), int(g["S_eta"])]
        res["op_vs_ref"] = metrics(exact, ref, dist)
        ks = np.arange(K)
        fine = omega_nodes(g, "fine", 16)
        models = {}
        t0 = time.perf_counter()
        models["track"], nsp_track = pr.pf_track(ks, *fine)
        res["t_track"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        models["track_opnodes"], _ = pr.pf_track(ks, *omega_nodes(g, "op"))
        res["t_track_op"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        models["local_bspline"], sp, nsp = pr.pf_local(ks, *fine, kind="bspline")
        res["t_local"] = time.perf_counter() - t0
        models["local_bspline_opnodes"], _, _ = pr.pf_local(ks, *omega_nodes(g, "op"), kind="bspline")
        models["local_gauss"], _, _ = pr.pf_local(ks, *fine, kind="gauss")
        models["null_bspline"], _, _ = pr.pf_local(ks, *fine, kind="bspline", null=True)
        res["spots_local_per_k"] = dict(mean=float(nsp.mean()), min=int(nsp.min()), max=int(nsp.max()))
        res["spots_track_per_k"] = dict(mean=float(nsp_track.mean()), min=int(nsp_track.min()),
                                        max=int(nsp_track.max()))
        sdw = np.degrees(g["sigma"][sp["k"]] / np.maximum(np.abs(sp["dpsi"]), 1e-9))
        res["sigma_omega_deg_pct"] = {str(q): float(np.percentile(sdw, q)) for q in (5, 50, 90, 99, 99.9)}
        res["cstar_gt_0.99_share"] = float(np.mean(sp["cstar"] > 0.99))
        res["N_A"] = int(pr.A)
        for name, m in models.items():
            res[name] = dict(vs_op=metrics(m, exact, dist), vs_ref=metrics(m, ref, dist))
            if name in ("track", "local_bspline", "local_gauss", "null_bspline"):
                save_sparse(os.path.join(out, f"model_s{sd:g}_{name}.npz"), m)
            print(f"sigma {sd}: {name}: rel L2 vs op {res[name]['vs_op']['overall']:.4f}, vs ref "
                  f"{res[name]['vs_ref']['overall']:.4f}, row p95 {res[name]['vs_op']['row_p95']:.4f}; bands vs op "
                  + " ".join(f"{k[5:]}: {v['rel']:.3f}" for k, v in res[name]["vs_op"].items() if k.startswith("band")),
                  flush=True)
        print(f"sigma {sd}: op vs ref {res['op_vs_ref']['overall']:.4f}; nnz/k {res['nnz_per_k']:.0f}; spots/k local "
              f"{nsp.mean():.1f}, track {nsp_track.mean():.1f}; sigma_omega pct {res['sigma_omega_deg_pct']}", flush=True)
        json.dump(res, open(os.path.join(out, f"cmp_s{sd:g}.json"), "w"), indent=1)
