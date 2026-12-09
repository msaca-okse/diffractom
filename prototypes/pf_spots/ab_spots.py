"""A/B of pf_mode "spots" kernel variants on one operator: kernel times (full and one SPDHG subset), outputs against
the first variant, <F s, d> vs <s, F^T d> per variant, and the operator's subset products.
usage: ab_spots.py <al|readme> <sigma_deg or 0> <out json> <variant json ...>   variant = attributes of SpotPF, e.g.
'{"name": "base", "adj_local": false, "fwd_variant": "tiled"}'. GPU job."""
import json
import os
import sys
import time

import numpy as np
import pyopencl.array as cla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from problems import load  # noqa: E402

from diffractom import SinglePhaseForwardOperator  # noqa: E402
from diffractom.evaluation import interleaved_subsets  # noqa: E402

name, sd, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
variants = [w for v in sys.argv[4:] for w in (json.load(open(v[1:])) if v.startswith("@") else [json.loads(v)])]
P = load(name)
grid = P["grid"](np.deg2rad(sd) if sd > 0 else None)
t0 = time.perf_counter()
op = SinglePhaseForwardOperator(cfg=P["cfg"], material=P["mat"], grid=grid, normalized=True, pf_mode="spots")
op.queue.finish()
res = dict(setup_s=time.perf_counter() - t0, build_s=op.pf_spots.build_seconds, K=op.K, My=int(op.My),
           R=int(op.N_Omega), device=op.queue.device.name, variants={})
op.set_omega_subsets(interleaved_subsets(P["fitted"], 8))
q, sp = op.queue, op.pf_spots
fin = q.finish
Kmax, nb, Rm = op.K_batch_max, len(op.batches), len(op.omega_subsets[0])
om = op._sub_omegas[0]
rng = np.random.default_rng(0)
s_host = rng.random((int(op.N_Omega), int(op.My), Kmax)).astype(np.float32)
s_in = cla.to_device(q, s_host)
s_out = cla.empty_like(s_in)
d_host = rng.random(op.data_shape).astype(np.float32)
d_in = cla.to_device(q, d_host)
d_out = cla.empty_like(d_in)
ds_in = cla.to_device(q, rng.random(op.subset_data_shape(0)).astype(np.float32))
ds_out = cla.empty_like(ds_in)


def timed(f, n=5):
    f()
    fin()
    ts = []
    for _ in range(n):
        t1 = time.perf_counter()
        f()
        fin()
        ts.append(time.perf_counter() - t1)
    return float(np.median(ts))


def fwd(ib=0):
    d_out.fill(0)
    sp.forward(ib, s_in, Kmax, d_out)
    return d_out.get()


def adj(ib=0):
    sp.adjoint(ib, d_in, s_out, Kmax, 1.0)
    return s_out.get()


ref = None
default = {k: getattr(sp, k) for k in {k for v in variants for k in v if k not in ("name", "patch")}}
for v in variants:
    for k, val in default.items():
        setattr(sp, k, val)
    for k, val in v.items():
        if k not in ("name", "patch"):
            setattr(sp, k, val)
    src = None
    if v.get("patch"):     # "nomath": entries without asin / exp / atan2 / erf; "noaccum": no products with the operand
        import diffractom.operators.pf_spots as pfs
        src = open(pfs.__file__.replace(".py", ".cl")).read()
        if "nomath" in v["patch"]:
            src = src.replace("asin(clamp(z, -1.0f, 1.0f))", "z").replace("exp(-e)", "(1.0f - e)")
            src = src.replace("atan2(y, x)", "(y)").replace("erfc(", "(1.0f - ").replace("erf(", "(")
        if "noaccum" in v["patch"]:
            src = src.replace("acc[t] += v * vload4(t, s4);", "acc[t] += v;").replace(
                "acc[t] += v * vload4(t, d4);", "acc[t] += v;")
    sp._build_kernels(src)
    for k, val in v.items():     # _build_kernels resets derived sizes (E, Ef): set them again
        if k in ("E", "Ef"):
            setattr(sp, k, val)
    r = {}
    r["k_fwd"] = timed(lambda: [sp.forward(i, s_in, Kmax, d_out) for i in range(nb)], 3)
    r["k_adj"] = timed(lambda: [sp.adjoint(i, d_in, s_out, Kmax, 1.0) for i in range(nb)], 3)
    r["k_fwd_sub"] = timed(lambda: [sp.forward(i, s_in, Kmax, ds_out, omegas=om, n_rows=Rm) for i in range(nb)])
    r["k_adj_sub"] = timed(lambda: [sp.adjoint(i, ds_in, s_out, Kmax, 1.0, omegas=om, n_rows=Rm) for i in range(nb)])
    f, a = fwd(), adj()
    kb = int(op.batches[0]["K_batch"])
    lhs = float(np.sum(f.astype(np.float64) * d_host))
    rhs = float(np.sum(s_host[..., :kb].astype(np.float64) * a[..., :kb]))
    r["transpose_rel"] = abs(lhs / rhs - 1)
    if ref is None:
        ref = (f, a[..., :kb])
    else:
        r["fwd_rel_vs_first"] = float(np.linalg.norm(f - ref[0]) / np.linalg.norm(ref[0]))
        r["adj_rel_vs_first"] = float(np.linalg.norm(a[..., :kb] - ref[1]) / np.linalg.norm(ref[1]))
    x = cla.to_device(q, (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32))
    r["op_fwd_sub"] = timed(lambda: op.direct_cl(x, ds_out, subset=0))
    r["op_adj_sub"] = timed(lambda: op.adjoint_cl(ds_in, x, subset=0))
    res["variants"][v.get("name", str(v))] = r
    print(v.get("name", v), {k: float(f"{val:.4g}") for k, val in r.items()}, flush=True)
    json.dump(res, open(out, "w"), indent=1)
