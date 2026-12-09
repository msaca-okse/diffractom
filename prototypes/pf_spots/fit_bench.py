"""PF modes on one problem: setup, PF memory, operator forward / adjoint (full), SPDHG 30 epochs (Poisson,
block_split held-out), held-out deviance per point. Results are appended to the json (key sigma/mode[/tag]).
usage: fit_bench.py <al|readme> <out json> <sigma_deg list, 0 = stored basis width> <mode list> [seeds] [tag]
e.g. fit_bench.py al al.json 0,1,2 sparse,spots 0,1      GPU job."""
import json
import os
import sys
import time

import numpy as np
import pyopencl.array as cla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from problems import load, pf_bytes  # noqa: E402

from diffractom import SPDHG, SinglePhaseForwardOperator  # noqa: E402

name, out = sys.argv[1], sys.argv[2]
sigmas = [float(v) for v in sys.argv[3].split(",")]
modes = sys.argv[4].split(",")
seeds = [int(v) for v in sys.argv[5].split(",")] if len(sys.argv) > 5 else [0]
tag = sys.argv[6] if len(sys.argv) > 6 else ""
EPOCHS = int(os.environ.get("SN_EPOCHS", 30))
P = load(name)
loss, fitted = P["loss"], P["fitted"]


def timed(f, n=3):
    f()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


for sd in sigmas:
    grid = P["grid"](np.deg2rad(sd) if sd > 0 else None)
    for mode in modes:
        res = json.load(open(out)) if os.path.exists(out) else {}
        t0 = time.perf_counter()
        try:
            kw = {"max_gb": float(os.environ["SN_MAXGB"])} if os.environ.get("SN_MAXGB") else {}
            if os.environ.get("SN_SPMAXGB"):
                kw["sparse_max_gb"] = float(os.environ["SN_SPMAXGB"])
            pm = "spots" if mode.startswith("spots_poly") else mode     # spots_polyW: compact eta profile, +-W sd
            op = SinglePhaseForwardOperator(cfg=P["cfg"], material=P["mat"], grid=grid, normalized=True,
                                            pf_mode=pm, **kw)
            if mode.startswith("spots_poly"):
                op.pf_spots.profile = "poly"
                op.pf_spots.poly_w = float(mode[10:]) if len(mode) > 10 else float(np.sqrt(7.0))
                op.pf_spots._build_kernels()
            op.queue.finish()
        except Exception as e:   # e.g. out of memory
            res[f"{sd:g}/{mode}{tag}"] = dict(error=repr(e)[:300])
            json.dump(res, open(out, "w"), indent=1)
            print(sd, mode, "failed", repr(e)[:300], flush=True)
            continue
        r = dict(pf_mode=op.pf_mode, setup_s=time.perf_counter() - t0, pf_MB=pf_bytes(op) / 2**20, K=op.K,
                 max_gb=kw.get("max_gb"), sparse_max_gb=kw.get("sparse_max_gb"),
                 storage=getattr(op, "pf_storage", None),
                 device=op.queue.device.name, sigma_rad=float(np.median(op.sigma_cpu)))
        if op.pf_mode == "spots":
            r.update(spots=int(op.pf_spots.n_spots), chunks=int(op.pf_spots.n_chunks),
                     build_s=op.pf_spots.build_seconds)
        else:
            r.update(nnz=int(getattr(op, "sparse_nnz", 0) or 0))
        q = op.queue
        x = cla.to_device(q, (np.random.default_rng(0).random(op.coeff_shape) * op.support_mask()[None]
                              ).astype(np.float32))
        d = cla.empty(q, op.data_shape, np.float32)
        r["fwd_s"] = timed(lambda: (op.direct_cl(x, d), q.finish()))
        r["adj_s"] = timed(lambda: (op.adjoint_cl(d, x), q.finish()))
        del x, d
        for seed in seeds:
            t0 = time.perf_counter()
            try:
                xs = SPDHG(op, loss, seed=seed).run(EPOCHS)
            except Exception as e:     # e.g. dense: no omega subsets
                r["spdhg_error"] = repr(e)[:200]
                break
            q.finish()
            mu = op.direct(xs)
            r[f"spdhg_s_{seed}"] = time.perf_counter() - t0
            r[f"held_{seed}"] = float(loss(mu, rows=~fitted, per_point=True))
            r[f"fit_{seed}"] = float(loss(mu, rows=fitted, per_point=True))
        res[f"{sd:g}/{mode}{tag}"] = r
        json.dump(res, open(out, "w"), indent=1)
        print(f"{sd:g}/{mode}{tag}", {k: (float(f"{v:.5g}") if isinstance(v, float) else v) for k, v in r.items()},
              flush=True)
        op.free_memory()
        del op
