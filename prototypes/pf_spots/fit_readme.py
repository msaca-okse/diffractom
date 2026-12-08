"""Held-out model check on the README example: SPDHG 30 epochs (Poisson, block_split held-out angles) with the exact
PF (control, two seeds), the tight-quadrature PF, and the spot models (compare.py output) injected into a sparse-mode
operator. GPU job. usage: fit_readme.py <model dir> <out json> <sigma_deg ...>"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dump_readme import readme_problem  # noqa: E402
from inject import coo_from_npz, coo_from_operator, inject_sparse  # noqa: E402

from diffractom import OrientationSet, Poisson, SPDHG, SinglePhaseForwardOperator  # noqa: E402
from diffractom.evaluation import block_split  # noqa: E402

mdir, out = sys.argv[1], sys.argv[2]
data, cfg, mat, mats = readme_problem()
fitted = block_split(data.shape[0])
loss = Poisson(data, rows=fitted)
res = json.load(open(out)) if os.path.exists(out) else {}
for sd in [float(s) for s in sys.argv[3:]]:
    grid = OrientationSet.from_matrices(mats, np.deg2rad(sd))
    arms = [("exact", 0.05, None, 0), ("exact_reinjected", 0.05, "self", 0), ("exact_seed1", 0.05, None, 1),
            ("ref_quadrature", 0.002, None, 0)]
    arms += [(m, 0.05, os.path.join(mdir, f"model_s{sd:g}_{m}.npz"), 0)
             for m in ("track", "local_bspline", "local_gauss", "null_bspline")]
    r = res.setdefault(f"{sd:g}", {})
    for name, tol, path, seed in arms:
        if path not in (None, "self") and not os.path.exists(path):
            continue
        op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, pf_mode="sparse", quadrature_tol=tol)
        if path == "self":           # sanity check of the injection: the operator's own matrix
            inject_sparse(op, *coo_from_operator(op))
        elif path is not None:
            _, rr, kk, jj, vv = coo_from_npz(path)
            inject_sparse(op, rr, kk, jj, vv)
        t0 = time.perf_counter()
        x = SPDHG(op, loss, seed=seed).run(30)
        t = time.perf_counter() - t0
        mu = op.direct(x)
        r[name] = dict(held=float(loss(mu, rows=~fitted, per_point=True)), fit=float(loss(mu, rows=fitted, per_point=True)),
                       nnz=int(op.sparse_nnz), spdhg_s=t)
        print(f"sigma {sd}: {name:15s} held-out {r[name]['held']:.5f}  fit {r[name]['fit']:.5f}  nnz {op.sparse_nnz}  "
              f"{t:.1f} s", flush=True)
        del op, x, mu
        json.dump(res, open(out, "w"), indent=1)
