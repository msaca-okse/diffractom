"""pass 1 of fiber_gpu vs fiber_gpu on the same GPU and the same fibers (bed, 64 tiles): time and agreement."""
import os, sys, time
import numpy as np
import pyopencl as cl, pyopencl.array as clarray
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.environ.get("BED_DIR", "/dtu-compute/msaca/claude_scratch/searchbed"))   # data: the search test bed
sys.path.insert(0, "/dtu-compute/msaca/adaptive_basis_simulations"); sys.path.insert(0, HERE)
from simtools import stability
from diffractom import SinglePhaseForwardOperator, MatrixGrid
import index_search as IX, fiber_gpu as F2, fiber_gpu as F3
P = stability.load_problem("domains_mosaicity_1p0deg"); cfg, mat = P["cfg"], P["material"]
No, My, Ns = P["data"].shape; Ne, Nr = P["weights"].shape; test = (np.arange(No) // 5) % 5 == 2
G = np.asarray(mat.point_group_matrices, np.float64).reshape(-1, 3, 3); G = G[np.linalg.det(G) > 0]
ctx = cl.create_some_context(interactive=False); q = cl.CommandQueue(ctx)
op1 = SinglePhaseForwardOperator(cfg, mat, MatrixGrid(np.eye(3)[None], np.array([np.deg2rad(0.4)])), 1.0, normalized=True, pf_mode="generated", ctx=ctx, queue=q)
axes, ch, th, wts = F2.operator_axes(op1); del op1
geo = F2.Geometry(cfg, Ne, Nr)
e, d = np.load("cache/e_finj.npy"), np.load("cache/d_finj.npy"); w = P["weights"].reshape(-1) > 0
e = np.where(w, e, 0).astype(np.float32); d = np.where(w, d, 0).astype(np.float32)
pk = IX.residual_peaks(e, d, Ne, Nr, 3.0); idx = IX.PeakIndex(pk, No, My)
geo_t = IX.Geometry(cfg, np.zeros(Nr), Ne)
ed, dd = clarray.to_device(q, e), clarray.to_device(q, d)
rng = np.random.default_rng(0); tiles = [(int(a), int(b)) for a, b in zip(rng.integers(10, 40, 64), rng.integers(10, 40, 64))]
T = np.array([geo_t.t(tx * 2 + 0.5, ty * 2 + 0.5) for ty, tx in tiles]); y0 = np.round(T - 0.5).astype(np.int32)
res = {}
for name, M_ in (("v2", F2), ("v3", F3)):
    for fm in (False, True):
        fs = M_.FiberSearch(ctx, q, geo, axes, ch, th, wts, G, test, dphi=1.0, width=2, fast_math=fm)
        seeds, items, til = [], [], []; ns = 0
        for k in range(len(tiles)):
            sel = idx.on_rays(T[k], tol=1.5); sel = sel[np.argsort(-pk["z"][sel])[:1500]]
            it = fs.items(pk["p"][sel]); it[:, 0] += ns; ns += len(sel)
            seeds.append(np.stack([pk["o"][sel], pk["c"][sel]], 1)); items.append(it); til.append(np.full(len(it), k))
        dev = fs.upload(np.concatenate(seeds), np.concatenate(items), np.concatenate(til))
        ED = fs.ray_sums(ed, dd, y0)
        for A1 in (31, 165):
            ts = []
            for rep in range(3):
                q.finish(); t1 = time.perf_counter(); b = fs.pass1(ED, dev, A1, 10); q.finish(); ts.append(time.perf_counter() - t1)
            res[(name, fm, A1)] = b.get()
            print(f"{name} fast_math {fm} A1 {A1}: pass1 {min(ts):.3f} s ({int(fs.cls_n_cpu[np.concatenate(items)[:, 1]].sum())} points)", flush=True)
for A1 in (31, 165):
    ref = res[("v2", False, A1)]
    for key in (("v3", False, A1), ("v2", True, A1), ("v3", True, A1)):
        b = res[key]
        rel = np.abs(b[:, 0] - ref[:, 0]) / (np.abs(ref[:, 0]) + 1)
        print(f"A1 {A1} {key[0]} fast {key[1]} vs v2: best z max rel diff {rel.max():.2e}, same best step {np.mean(b[:, 1] == ref[:, 1]):.4f}, "
              f"z rel diff > 1e-3: {np.mean(rel > 1e-3):.4f}", flush=True)
