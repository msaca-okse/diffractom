"""Fiber search (searchbed/fiber_gpu.py) on the amphibolite residual, one phase.
    python am_fiber.py PHASE TAGX   (env RES_TAG, MODE check | subset | full, M, A1FRAC, N1, W, DPHI, DPHI2, KEEP, NRAND, PART i:n)
check: true orientations of the injected crystals (out/inj_<INJ>.npz) scored at their tiles vs random orientations.
subset: tiles under the injected crystals + NRAND random tiles; per crystal: in the tile list within 2 deg, passes the
        selection rule (fitted z >= RATIO x tile null, held-out z >= null's).
full:   all tiles in the sample hull -> out/vs_top_<PHASE><TAGX>.npz (the format of vs_fast.py / vs_am.py)."""
import json, os, sys, time
from types import SimpleNamespace
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.environ.get("AM_DIR", "/dtu-compute/msaca/claude_scratch/am_night"))   # data: the amphibolite workspace
SS, SB = "/dtu-compute/msaca/claude_scratch/ss_night", "/dtu-compute/msaca/claude_scratch/searchbed"
sys.path.insert(0, SS); sys.path.insert(0, SB); sys.path.insert(0, HERE)
sys.path.insert(0, "/dtu-compute/msaca/rocks_texture_tomography"); sys.path.insert(0, "/dtu-compute/msaca/rocks_texture_tomography/texture_tomography")
import rock_phases as RP  # noqa: E402
import pyopencl as cl  # noqa: E402
import pyopencl.array as clarray  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from diffractom import SinglePhaseForwardOperator, MatrixGrid  # noqa: E402
from diffractom.orientation_search import scramble_eta  # noqa: E402
from wrap import Wrapped  # noqa: E402
import importlib, index_search as IX  # noqa: E402
F2 = importlib.import_module(os.environ.get("FMOD", "fiber_gpu"))
E = os.environ
PHASE, TAGX = sys.argv[1], sys.argv[2]
MODE, RT, INJ = E.get("MODE", "subset"), E.get("RES_TAG", "_inj1"), E.get("INJ", "inj1")
t0 = time.perf_counter(); log = lambda s: print(s, flush=True)
meta = json.load(open("cache/meta.json")); No, My, Ne, Nw = meta["No"], meta["My"], meta["Ne"], meta["Nw"]
mat = RP.materials("amphibolite", meta["names"])[PHASE]
wj_all = RP.meta("amphibolite")["windows"]; wj = [wj_all[i] for i in meta["used"]]
rs = [(ix.tolist(), w.tolist()) for ix, w in RP.rings(PHASE, mat, wj)]
im = {**RP.intensity_model(), "data": "q_bin_mean"}
scales = np.asarray(meta["scales"], np.float32)
test = (np.arange(No) // 5) % 5 == 2
NT = 142; cfg = dict(meta["cfg"]); cfg.update(Nx=NT, Ny=NT, voxel_size=2.0)
G = np.asarray(mat.point_group_matrices, np.float64).reshape(-1, 3, 3); G = G[np.linalg.det(G) > 0]
ctx = cl.create_some_context(interactive=False); q = cl.CommandQueue(ctx)
op1 = SinglePhaseForwardOperator(cfg, mat, MatrixGrid(np.eye(3)[None], np.array([np.deg2rad(0.3)])), 1.0, normalized=False, intensity_model=im, rings=rs,
                                 reflection_two_theta=True, pf_mode="generated", ctx=ctx, queue=q)
axes, ch, th, wts = F2.operator_axes(op1); del op1
geo = F2.Geometry(cfg, Ne, Nw)
fs = F2.FiberSearch(ctx, q, geo, axes, ch, th, wts, G, test, dphi=float(E.get("DPHI", 1.0)), width=2)
A1 = fs.n_axes(float(E.get("A1FRAC", 0.4)))
ncls = fs.classes_per_seed(np.arange(Nw))
log(f"{PHASE}: {fs.A} axes (pass 1: {A1}), fiber classes {len(fs.cls_cpu)}, per window min/median/max {ncls.min()}/{int(np.median(ncls))}/{ncls.max()} ({time.perf_counter() - t0:.0f} s)")
# residual score inputs, wrapped as for the grid search (attenuation, beam blur, window scales)
e = np.load(f"cache/vs_e{RT}.npy"); d = np.load(f"cache/vs_d{RT}.npy")
wmask = (d.max(axis=(0, 1)) > 0)[None, None, :]
T = np.load("cache/T_0.5.npy").astype(np.float32)
shim = SimpleNamespace(queue=q, ctx=ctx, data_shape=e.shape)
Wd = Wrapped(shim, T=T, sigma=0.45, S=np.tile(scales, Ne).astype(np.float32))


def wrap(a):
    a_ = clarray.to_device(q, np.ascontiguousarray(a, np.float32)); o_ = clarray.empty_like(a_)
    Wd._run("adj", o_, a_, Wd.rows_all, p=1); out = o_.get(); a_.base_data.release(); o_.base_data.release(); return out


data = {"real": (wrap(e), wrap(d))}
e0, d0 = scramble_eta(e, Ne, Nw, block=12, mask=wmask), scramble_eta(d, Ne, Nw, block=12, mask=wmask); del e, d
data["null"] = (wrap(e0), wrap(d0)); del e0, d0
Wd.tmp.base_data.release()
log(f"inputs wrapped ({time.perf_counter() - t0:.0f} s)")
hull = np.load("cache/hull.npy")[:568, :568].reshape(NT, 4, NT, 4).mean(axis=(1, 3)) >= 0.5
geo_t = IX.Geometry(cfg, np.zeros(Nw), Ne, voxel_size=2.0)
tile_t = lambda ty, tx: geo_t.t(tx, ty)
tr = np.load(f"out/inj_{INJ}.npz", allow_pickle=True)
sel_inj = np.nonzero(tr["phase"] == PHASE)[0]

if MODE == "check":
    ED_t, Us, tl, labels = [], [], [], []
    rng = np.random.default_rng(0); R_rand = Rotation.random(2000, random_state=rng).as_matrix()
    tiles = [(int(tr["iy"][i]) // 4, int(tr["ix"][i]) // 4) for i in sel_inj]
    for kind in ("real",):
        ed, dd = (clarray.to_device(q, a) for a in data[kind])
        res = []
        for b0 in range(0, len(tiles), 8):
            tb = tiles[b0:b0 + 8]
            y0 = np.round(np.array([tile_t(ty, tx) for ty, tx in tb]) - 0.5).astype(np.int32)
            ED = fs.ray_sums(ed, dd, y0)
            for k, i in enumerate(sel_inj[b0:b0 + 8]):
                U = np.concatenate([tr["rot"][i][None], R_rand])
                zt, zh = fs.score_rotations(ED, U, np.full(len(U), k))
                res.append((float(tr["radius_um"][i]), float(tr["fraction"][i]), zt[0], zt[1:].max(), np.median(zt[1:])))
    for r in res:
        log(f"  r {r[0]:.0f} f {r[1]}: z(true) {r[2]:.1f}, random max {r[3]:.1f}, median {r[4]:.1f}")
    log(f"true > random max: {sum(r[2] > r[3] for r in res)} of {len(res)}")
    sys.exit(0)

t1 = time.perf_counter()
peaks = {}
for k, (a, b) in data.items():
    pk = IX.residual_peaks(a, b, Ne, Nw, float(E.get("THR", 3))); peaks[k] = (pk, IX.PeakIndex(pk, No, My))
log(f"peaks real {len(peaks['real'][0]['o'])}, null {len(peaks['null'][0]['o'])} ({time.perf_counter() - t1:.0f} s)")
hy, hx = np.nonzero(hull)
if MODE == "subset":
    rng = np.random.default_rng(1)
    under = set()
    for i in sel_inj:
        cy, cx = hy * 4 + 1.5, hx * 4 + 1.5
        dist = np.hypot(cy - tr["iy"][i], cx - tr["ix"][i]) * 10
        for t in np.nonzero(dist <= tr["radius_um"][i] + 20)[0]:
            under.add(int(t))
        under.add(int(np.argmin(dist)))
    rand = rng.choice(np.setdiff1d(np.arange(len(hy)), list(under)), int(E.get("NRAND", 300)), replace=False)
    keep_t = np.array(sorted(under) + sorted(rand.tolist())); hy, hx = hy[keep_t], hx[keep_t]
if E.get("PART"):
    i_, n_ = (int(v) for v in E["PART"].split(":")); cut = np.array_split(np.arange(len(hy)), n_)[i_]; hy, hx = hy[cut], hx[cut]
tiles_t = np.array([tile_t(ty, tx) for ty, tx in zip(hy, hx)])
log(f"{len(hy)} tiles")
t1 = time.perf_counter()
r = F2.search(fs, data, peaks, tiles_t, G, M=int(E.get("M", 1500)), A1=A1, n1=int(E.get("N1", 2000)), w=int(E.get("W", 2)),
              dphi2=float(E.get("DPHI2", E.get("DPHI", 1.0))), keep=int(E.get("KEEP", 20)), sep=float(E.get("SEP", 3.0)), log=log)
ts = time.perf_counter() - t1
log(f"{len(hy)} tiles, {r['fibers']} fibers, {r['points']} points: {ts:.0f} s ({ts / len(hy):.2f} s per tile) " + json.dumps({k: round(v, 1) for k, v in r["timing"].items()}))
PART = f"_part{E['PART'].split(':')[0]}" if E.get("PART") else ""
np.savez(f"out/vs_top_{PHASE}{TAGX}{PART}.npz", cands=r["rots"].astype(np.float32), sig=0.1, hy=hy, hx=hx, n=NT,
         real_idx=r["idx"].astype(np.int32), real_ztr=r["z"][0], real_zte=r["z"][1], null_idx=np.zeros((len(hy), 1), np.int32),
         null_ztr=r["null"][0], null_zte=r["null"][1])
json.dump({"phase": PHASE, "mode": MODE, "tiles": int(len(hy)), "fibers": r["fibers"], "points": r["points"], "A1": A1, "search_s": ts,
           "s_per_tile": ts / len(hy), "timing": r["timing"], "env": {k: E[k] for k in ("M", "A1FRAC", "N1", "W", "DPHI", "DPHI2", "KEEP", "RES_TAG") if k in E}},
          open(f"out/vs_fiber_{PHASE}{TAGX}{PART}.json", "w"), indent=1)
if MODE == "subset":
    RATIO = float(E.get("RATIO", 1.5)); nmax0, nmax1 = r["null"][0, :, 0], r["null"][1, :, 0]
    rows = []
    for i in sel_inj:
        dist = np.hypot(hy * 4 + 1.5 - tr["iy"][i], hx * 4 + 1.5 - tr["ix"][i]) * 10
        under = np.nonzero(dist <= tr["radius_um"][i] + 20)[0]
        if not len(under):
            under = np.array([int(np.argmin(dist))])
        inlist, passed, best = False, False, 0.0
        for t in under:
            ok = r["idx"][t] >= 0
            if not ok.any():
                continue
            U = r["rots"][r["idx"][t][ok]]
            qa = Rotation.from_matrix(tr["rot"][i]).as_quat(); m = np.full(len(U), 180.0)
            for g in G:
                m = np.minimum(m, np.degrees(2 * np.arccos(np.clip(np.abs(Rotation.from_matrix(U @ g).as_quat() @ qa), 0, 1))))
            near = m < 2
            if near.any():
                inlist = True
                zt, zh = r["z"][0, t][ok][near], r["z"][1, t][ok][near]
                best = max(best, float(zt.max() / max(nmax0[t], 1e-30)))
                passed |= bool(((zt >= RATIO * nmax0[t]) & (zh >= nmax1[t])).any())
        rows.append({"radius_um": float(tr["radius_um"][i]), "fraction": float(tr["fraction"][i]), "in_list": inlist, "pass": passed, "ratio": best})
    for rr in sorted({x["radius_um"] for x in rows}):
        g_ = [x for x in rows if x["radius_um"] == rr]
        log(f"  r {rr:.0f} um: in list {sum(x['in_list'] for x in g_)}/{len(g_)}, pass {sum(x['pass'] for x in g_)}; by fraction " +
            str({f: sum(x["pass"] for x in g_ if x["fraction"] == f) for f in sorted({x["fraction"] for x in g_})}))
    nr = len(rand); fp = int(sum((r["z"][0, len(keep_t) - nr + k] >= RATIO * nmax0[len(keep_t) - nr + k]).sum() for k in range(nr)))
    log(f"{PHASE}: injected passing {sum(x['pass'] for x in rows)}/{len(rows)}, in list {sum(x['in_list'] for x in rows)}; "
        f"random tiles: list entries passing the ratio {fp} over {nr} tiles")
    json.dump(rows, open(f"out/fiber_subset_{PHASE}{TAGX}.json", "w"))
