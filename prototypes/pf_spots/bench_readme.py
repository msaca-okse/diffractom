"""README example: pf_mode sparse / generated / spots - setup, PF memory, product times, SPDHG 30 epochs, held-out
deviance per point; spots against the prototype track model at the operator's omega nodes (injected into a sparse
operator). GPU job. usage: bench_readme.py <out json> <sigma_deg ...>"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dump_readme import geometry, readme_problem  # noqa: E402
from inject import inject_sparse  # noqa: E402
from spots import Problem, coo_track, omega_nodes  # noqa: E402

from diffractom import OrientationSet, Poisson, SPDHG, SinglePhaseForwardOperator  # noqa: E402
from diffractom.evaluation import block_split  # noqa: E402


def pf_bytes(op):
    if op.pf_mode == "spots":
        return op.pf_spots.nbytes()
    n = sum(a.nbytes for sb in (op.sparse_batches or []) if sb for a in sb.values())
    return n + (op.pf_gen.nbytes() if op.pf_gen is not None else 0)


def timed(f, n=5):
    op_q = None
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


out = sys.argv[1]
data, cfg, mat, mats = readme_problem()
fitted = block_split(data.shape[0])
loss = Poisson(data, rows=fitted)
res = json.load(open(out)) if os.path.exists(out) else {}
rng = np.random.default_rng(0)
for sd in [float(s) for s in sys.argv[2:]]:
    grid = OrientationSet.from_matrices(mats, np.deg2rad(sd))
    r = res.setdefault(f"{sd:g}", {})
    x_rand = None
    for mode in ("sparse", "generated", "spots"):
        t0 = time.perf_counter()
        op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, pf_mode=mode)
        op.queue.finish()
        setup = time.perf_counter() - t0
        if x_rand is None:
            x_rand = (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32)
            y_rand = rng.random(op.data_shape).astype(np.float32)
        import pyopencl.array as cla
        xd, yd = cla.to_device(op.queue, x_rand), cla.to_device(op.queue, y_rand)
        dd, ad = cla.empty(op.queue, op.data_shape, np.float32), cla.empty(op.queue, op.coeff_shape, np.float32)
        tf = timed(lambda: (op.direct_cl(xd, dd), op.queue.finish()))
        ta = timed(lambda: (op.adjoint_cl(yd, ad), op.queue.finish()))
        fwd = dd.get()
        t0 = time.perf_counter()
        x = SPDHG(op, loss, seed=0).run(30)
        op.queue.finish()
        t_sp = time.perf_counter() - t0
        mu = op.direct(x)
        r[mode] = dict(setup_s=setup, pf_MB=pf_bytes(op) / 2**20, forward_s=tf, adjoint_s=ta, spdhg_s=t_sp,
                       held=float(loss(mu, rows=~fitted, per_point=True)), fit=float(loss(mu, rows=fitted, per_point=True)),
                       batches=len(op.batches))
        if mode == "sparse":
            ref_fwd = fwd
            g = geometry(op)
        else:
            r[mode]["fwd_rel_vs_sparse"] = float(np.linalg.norm(fwd - ref_fwd) / np.linalg.norm(ref_fwd))
        if mode == "spots":
            r[mode].update(spots=int(op.pf_spots.n_spots), chunks=int(op.pf_spots.n_chunks),
                           build_s=op.pf_spots.build_seconds, LC=[b["LC"] for b in op.pf_spots.batches])
            spots_fwd = fwd
        print(f"sigma {sd} {mode}: {r[mode]}", flush=True)
        del op, xd, yd, dd, ad
    # the prototype track model at the operator's omega nodes, injected into a sparse operator
    pr = Problem(g)
    (rr, kk, jj, vv), _, _ = coo_track(pr, np.arange(pr.K), *omega_nodes(g, "op"))
    op = SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, pf_mode="sparse")
    inject_sparse(op, rr.astype(np.int64), kk.astype(np.int64), jj.astype(np.int64), vv.astype(np.float32))
    proto = op.direct(x_rand)
    r["spots_vs_prototype_rel"] = float(np.linalg.norm(spots_fwd - proto) / np.linalg.norm(proto))
    print(f"sigma {sd}: spots vs prototype (forward of random x) rel {r['spots_vs_prototype_rel']:.2e}", flush=True)
    del op
    json.dump(res, open(out, "w"), indent=1)
