"""Bed driver for fiber_gpu.search: whole bed, selection as the grid search, new orientations added to the fit's basis.
    python fiber_bed3.py TAG FIT   (env M, DPHI, DPHI2, A1FRAC, N1, W, KEEP, SEP, RATIO, MINT, MAXP, SIG_NEW, FAST)"""
import json, os, sys, time
import numpy as np
import pyopencl as cl
from scipy.spatial.transform import Rotation
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.environ.get("BED_DIR", "/dtu-compute/msaca/claude_scratch/searchbed"))   # data: the search test bed
sys.path.insert(0, "/dtu-compute/msaca/adaptive_basis_simulations"); sys.path.insert(0, HERE)
from simtools import stability  # noqa: E402
from diffractom import SinglePhaseForwardOperator, MatrixGrid  # noqa: E402
from diffractom.orientation_search import scramble_eta, select_candidates  # noqa: E402
import importlib, index_search as IX  # noqa: E402
sys.path.insert(0, "/dtu-compute/msaca/claude_scratch/searchbed"); import searchlib as SL  # noqa: E402  (dedup)
F2 = importlib.import_module(os.environ.get("FMOD", "fiber_gpu"))
E = os.environ
TAG, FIT = sys.argv[1], sys.argv[2]; TILE, DATA = 2, E.get("DATA", "inj")
t0 = time.perf_counter(); timing = {}
P = stability.load_problem("domains_mosaicity_1p0deg"); cfg, mat = P["cfg"], P["material"]
No, My, Ns = P["data"].shape; Ne, Nr = P["weights"].shape
test = (np.arange(No) // 5) % 5 == 2
G = np.asarray(mat.point_group_matrices, np.float64).reshape(-1, 3, 3); G = G[np.linalg.det(G) > 0]
ctx = cl.create_some_context(interactive=False); q = cl.CommandQueue(ctx)
op1 = SinglePhaseForwardOperator(cfg, mat, MatrixGrid(np.eye(3)[None], np.array([np.deg2rad(0.4)])), 1.0, normalized=True, pf_mode="generated", ctx=ctx, queue=q)
axes, ch, th, wts = F2.operator_axes(op1); del op1
geo = F2.Geometry(cfg, Ne, Nr)
fs = F2.FiberSearch(ctx, q, geo, axes, ch, th, wts, G, test, dphi=float(E.get("DPHI", 1.0)), width=TILE, fast_math=E.get("FAST", "0") == "1")
A1 = fs.n_axes(float(E.get("A1FRAC", 0.4)))
print(f"{fs.A} axes, pass 1 on {A1}; fiber classes {len(fs.cls_cpu)}", flush=True)
e, d = np.load(f"cache/e_{FIT}.npy"), np.load(f"cache/d_{FIT}.npy"); w = P["weights"].reshape(-1) > 0
e = np.where(w, e, 0).astype(np.float32); d = np.where(w, d, 0).astype(np.float32); wm = w[None, None, :]
data = {"real": (e, d), "null": (scramble_eta(e, Ne, Nr, mask=wm), scramble_eta(d, Ne, Nr, mask=wm))}
t1 = time.perf_counter()
peaks = {}
for k, (a, b) in data.items():
    pk = IX.residual_peaks(a, b, Ne, Nr, float(E.get("THR", 3))); peaks[k] = (pk, IX.PeakIndex(pk, No, My))
timing["peaks_s"] = time.perf_counter() - t1
geo_t = IX.Geometry(cfg, np.zeros(Nr), Ne)
nt = -(-int(cfg["Nx"]) // TILE)
ty_, tx_ = np.mgrid[:nt, :nt]
T = np.array([[geo_t.t(tx * TILE + (TILE - 1) / 2, ty * TILE + (TILE - 1) / 2) for tx in range(nt)] for ty in range(nt)])   # (nt, nt, No)
inside = ((T >= 0) & (T <= My - 1)).all(-1)
hy, hx = np.nonzero(inside); pix = (hy * nt + hx).astype(np.int64)
t1 = time.perf_counter()
r = F2.search(fs, data, peaks, T[hy, hx], G, M=int(E.get("M", 1500)), A1=A1, n1=int(E.get("N1", 300)), w=int(E.get("W", 2)),
              dphi2=float(E.get("DPHI2", E.get("DPHI", 1.0))), keep=int(E.get("KEEP", 20)), sep=float(E.get("SEP", 3.0)), log=lambda s: print(s, flush=True))
timing["search_s"] = time.perf_counter() - t1; timing.update({f"t_{k}": v for k, v in r["timing"].items()})
print(f"{len(hy)} tiles, {r['fibers']} fibers, {r['points']} fiber points; search {timing['search_s']:.0f} s", flush=True)
real = {"idx": r["idx"], "z": r["z"]}; null = {"idx": np.zeros((len(hy), 1), np.int64), "z": r["null"]}
np.savez(f"out/fiber_top_{TAG}.npz", rots=r["rots"], idx=r["idx"], z=r["z"], null=r["null"], hy=hy, hx=hx, nt=nt)
cand = select_candidates(real, null, r["rots"], pix, (nt, nt), G, ratio=float(E.get("RATIO", 1.5)), sep=np.deg2rad(float(E.get("SEPSEL", 8))),
                         link=np.deg2rad(float(E.get("LINK", 5))), max_per_tile=int(E.get("MAXP", 3)), min_tiles=int(E.get("MINT", 1)))
f = np.load(f"out/fit_{FIT}.npz"); base = np.load(str(f["basis"]))
R_new = cand.rotations.reshape(-1, 3, 3)
keep = SL.dedup(R_new, base["rot"], G, float(E.get("DUP", 1.0))) if len(R_new) else np.zeros(0, int)
R_new = R_new[keep]; S_new = np.full(len(R_new), np.deg2rad(float(E.get("SIG_NEW", 0.1))))
np.savez(f"out/basis_{TAG}.npz", rot=np.concatenate([base["rot"], R_new]), sigma=np.concatenate([base["sigma"], S_new]))


def mis1(A, B):
    qa = Rotation.from_matrix(A).as_quat(); best = 180.0
    for g in G:
        best = min(best, float(np.degrees(2 * np.arccos(np.clip(np.abs(Rotation.from_matrix(B @ g).as_quat() @ qa), 0, 1))).min()))
    return best


out = {"tag": TAG, "fit": FIT, "method": "fiber2", "tiles": int(len(hy)), "fibers": r["fibers"], "points": r["points"], "A1": A1, "selected": int(len(cand)),
       "added": int(len(R_new)), **timing, "env": {k: E[k] for k in ("M", "DPHI", "DPHI2", "A1FRAC", "N1", "W", "KEEP", "SEP", "RATIO", "MINT", "MAXP", "FAST") if k in E}}
if DATA != "base":
    tr = np.load(f"cache/bed_{DATA}.npz"); got = np.zeros(len(tr["rot"]), bool); err = np.full(len(tr["rot"]), np.nan); matched = np.zeros(len(cand), bool)
    for j in range(len(cand)):
        t_ = cand.tiles[j]; ty, tx = (t_ // nt) * TILE + (TILE - 1) / 2, (t_ % nt) * TILE + (TILE - 1) / 2
        for i in range(len(tr["rot"])):
            m_ = mis1(tr["rot"][i], cand.rotations[j:j + 1])
            if m_ < 2:
                matched[j] = True
                if (np.hypot(ty - tr["iy"][i], tx - tr["ix"][i]) <= tr["radius"][i] + TILE).any():
                    got[i] = True; err[i] = np.fmin(err[i], m_)
    out.update(inj_found=int(got.sum()), inj_found_by_radius={str(v): int(got[tr["radius"] == v].sum()) for v in np.unique(tr["radius"])},
               candidates_matching_none=int((~matched).sum()), found_err_median_deg=float(np.nanmedian(err)) if got.any() else None)
    print(f"[{TAG}] injected found {got.sum()} of {len(got)} {out['inj_found_by_radius']}; selected {len(cand)}, matching none {out['candidates_matching_none']}; "
          f"error median {out['found_err_median_deg']}", flush=True)
json.dump(out, open(f"out/search_{TAG}.json", "w"), indent=1)
print(f"[{TAG}] added {len(R_new)}; times {json.dumps({k: round(v, 1) for k, v in timing.items()})} (total {time.perf_counter() - t0:.0f} s)", flush=True)
