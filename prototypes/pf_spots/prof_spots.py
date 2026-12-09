"""Profile pf_mode "spots" against sparse: operator products (full and one SPDHG subset), the spot kernels alone,
and kernel variants (no math: entries without asin/exp/atan2/erf; no accumulation: entries only), spot-list build.
usage: prof_spots.py <al|readme> <sigma_deg or 0 for the stored basis width> <out json> [modes...]   GPU job."""
import json
import sys
import time

import numpy as np
import pyopencl as cl
import pyopencl.array as cla

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from problems import load, pf_bytes  # noqa: E402

from diffractom import SinglePhaseForwardOperator  # noqa: E402
from diffractom.evaluation import interleaved_subsets  # noqa: E402
import diffractom.operators.pf_spots as pfs  # noqa: E402

name, sd, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
modes = sys.argv[4:] or ["sparse", "spots"]
P = load(name)
grid = P["grid"](np.deg2rad(sd) if sd > 0 else None)
subs = interleaved_subsets(P["fitted"], 8)
res = {}


def timed(f, n=5):
    f()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def variant(sp, op, kind):
    src = open(pfs.__file__.replace(".py", ".cl")).read()
    if "nomath" in kind:
        src = src.replace("asin(clamp(z, -1.0f, 1.0f))", "z").replace("exp(-e)", "(1.0f - e)")
        src = src.replace("atan2(y, x)", "(y)").replace("erfc(", "(1.0f - ").replace("erf(", "(")
    if "noaccum" in kind:
        src = src.replace("acc[t] += v * sino[(sline0 + t) * Kstride + k];", "acc[t] += v;")
        src = src.replace("acc[t] += v * data[(dline0 + t) * CP + jj];", "acc[t] += v;")
    opts = [f"-DSPMM_TY={pfs.SPMM_TY}", f"-DSMAX={int(op.N_Omega_subdivisions)}", *op.pf_cut_options]
    prg = cl.Program(op.ctx, src).build(options=opts)
    sp.k_fwd, sp.k_adj, sp.k_fwd_t = (cl.Kernel(prg, n) for n in ("spots_forward", "spots_adjoint",
                                                                    "spots_forward_tiled"))


for mode in modes:
    t0 = time.perf_counter()
    op = SinglePhaseForwardOperator(cfg=P["cfg"], material=P["mat"], grid=grid, normalized=True, pf_mode=mode)
    op.queue.finish()
    r = dict(setup_s=time.perf_counter() - t0, pf_MB=pf_bytes(op) / 2**20, K=op.K, R=int(op.N_Omega), My=int(op.My),
             C=int(op.N_eta), P=int(op.N_peaks), S=int(op.N_Omega_subdivisions), batches=len(op.batches),
             device=op.queue.device.name)
    op.set_omega_subsets(subs)
    q = op.queue
    rng = np.random.default_rng(0)
    x = cla.to_device(q, (rng.random(op.coeff_shape) * op.support_mask()[None]).astype(np.float32))
    x2 = cla.empty_like(x)
    d = cla.to_device(q, rng.random(op.data_shape).astype(np.float32))
    ds = cla.to_device(q, rng.random(op.subset_data_shape(0)).astype(np.float32))
    fin = q.finish
    r["fwd_s"] = timed(lambda: (op.direct_cl(x, d), fin()), 3)
    r["adj_s"] = timed(lambda: (op.adjoint_cl(d, x2), fin()), 3)
    r["fwd_sub_s"] = timed(lambda: (op.direct_cl(x, ds, subset=0), fin()))
    r["adj_sub_s"] = timed(lambda: (op.adjoint_cl(ds, x2, subset=0), fin()))
    if mode == "spots":
        sp = op.pf_spots
        Kmax, nb, Rm = op.K_batch_max, len(op.batches), len(op.omega_subsets[0])
        sino = op.coeffs_sino_C
        om = op._sub_omegas[0]
        r.update(spots=int(sp.n_spots), chunks=int(sp.n_chunks), build_s=sp.build_seconds,
                 LC=[b["LC"] for b in sp.batches][:4], tiled=bool(sp.tiled), ls=sp.ls)

        def kern(tag):
            r[f"k_fwd_{tag}"] = timed(lambda: ([sp.forward(i, sino, Kmax, d) for i in range(nb)], fin()), 3)
            r[f"k_adj_{tag}"] = timed(lambda: ([sp.adjoint(i, d, sino, Kmax, 1.0) for i in range(nb)], fin()), 3)
            r[f"k_fwd_sub_{tag}"] = timed(lambda: ([sp.forward(i, sino, Kmax, ds, omegas=om, n_rows=Rm)
                                                     for i in range(nb)], fin()))
            r[f"k_adj_sub_{tag}"] = timed(lambda: ([sp.adjoint(i, ds, sino, Kmax, 1.0, omegas=om, n_rows=Rm)
                                                     for i in range(nb)], fin()))
            print(tag, {k: round(v, 4) for k, v in r.items() if k.endswith(tag)}, flush=True)
        kern("base")
        sp.tiled = False
        r["k_fwd_untiled"] = timed(lambda: ([sp.forward(i, sino, Kmax, d) for i in range(nb)], fin()), 3)
        sp.tiled = True
        for kind in ("nomath", "noaccum", "nomath_noaccum"):
            variant(sp, op, kind)
            kern(kind)
        # spot-list build: time of the parts
        tt = {"intervals": 0.0, "runs": 0.0}
        for nm in ("_intervals", "_runs"):
            f = getattr(pfs.SpotPF, nm)

            def wrap(self, *a, _f=f, _n=nm):
                t1 = time.perf_counter()
                o = _f(self, *a)
                tt[_n[1:]] += time.perf_counter() - t1
                return o
            setattr(sp, nm, wrap.__get__(sp))
        sp.build(op.batches, op.poles_gpu.get(), op.sigma_cpu)
        r.update(rebuild_s=sp.build_seconds, **{f"build_{k}_s": v for k, v in tt.items()})
    res[mode] = r
    print(mode, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    json.dump(res, open(out, "w"), indent=1)
    op.free_memory()
    del op, x, x2, d, ds
