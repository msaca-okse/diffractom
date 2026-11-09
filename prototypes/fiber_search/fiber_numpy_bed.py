"""Fiber search on the bed, one fiber per symmetry class of plane normals, in parallel over tiles, with diagnostics of why a
crystal is missed: is its orientation detectable at all (score of the exact orientation against the null), and is one of
its spots among the seeds.
    python fiber_bed2.py FIT DATA TAG   (env M seeds, PERBLOCK, BLOCK, DPHI, THR, TILE, BLUR omega bins, TUBE eta offsets per seed, WORKERS)"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.environ.get("BED_DIR", "/dtu-compute/msaca/claude_scratch/searchbed"))   # data: the search test bed
sys.path.insert(0, "/dtu-compute/msaca/adaptive_basis_simulations"); sys.path.insert(0, HERE)
from simtools import stability  # noqa: E402
from diffractom.crystallography.intensity import group_reflections_into_rings  # noqa: E402
from diffractom.orientation_search import scramble_eta  # noqa: E402
import index_search as IX  # noqa: E402
E = os.environ
FIT, DATA, TAG = sys.argv[1:4]
M, DPHI, THR = int(E.get("M", 20)), float(E.get("DPHI", 1.0)), float(E.get("THR", 3))
TILE, BLUR, TUBE = int(E.get("TILE", 2)), int(E.get("BLUR", 0)), int(E.get("TUBE", 1))
PB, BL, WK = int(E.get("PERBLOCK", 1)), int(E.get("BLOCK", 10)), int(E.get("WORKERS", 8))
t0 = time.perf_counter()
P = stability.load_problem("domains_mosaicity_1p0deg"); cfg, mat = P["cfg"], P["material"]
No, My, Ns = P["data"].shape; Ne, Nr = P["weights"].shape
rings = group_reflections_into_rings(mat); tth = np.array([mat.reflections["two_theta"][r[0]] for r in rings])
geo = IX.Geometry(cfg, tth, Ne); axes = IX.pole_axes(mat, rings)
G = np.asarray(mat.point_group_matrices, np.float64).reshape(-1, 3, 3); G = G[np.linalg.det(G) > 0]
ax_all = np.concatenate(axes); ax_ch = np.concatenate([np.full(len(a), i) for i, a in enumerate(axes)]); ax_w = 1.0 / np.array([len(axes[i]) for i in ax_ch])


def fiber_classes(ax, G, tol=1e-4):
    """One representative plane normal per symmetry class of +-ax, with the fiber length 360 / (rotations fixing it)."""
    n = np.concatenate([ax, -ax]); seen = np.zeros(len(n), bool); out = []
    for i in range(len(n)):
        if seen[i]:
            continue
        im = G @ n[i]
        seen |= (np.abs(n[:, None] - im[None]).max(-1) < tol).any(1)
        out.append((n[i], 360.0 / int((np.abs(im - n[i]).max(-1) < tol).sum())))
    return out


classes = [fiber_classes(a, G) for a in axes]
print("distinct fibers per ring:", [len(c) for c in classes], flush=True)


def v_at(o, eta, p):
    """probed direction at omega bin o, continuous eta (rad), channel p."""
    th = geo.th[p]
    u = np.cos(th) * (np.cos(eta) * geo.d0 + np.sin(eta) * geo.d90) - np.sin(th) * geo.p0
    return geo.R[o].T @ u


def fiber_len(a, g, dphi, length):
    U0, _ = Rotation.align_vectors(g[None], a[None])
    phi = np.deg2rad(np.arange(0, length, dphi))
    return (Rotation.from_rotvec(phi[:, None] * g) * U0).as_matrix()


def mis(A, B):
    qa = Rotation.from_matrix(A).as_quat(); best = np.full((len(A), len(B)), 180.0)
    for g in G:
        best = np.minimum(best, np.degrees(2 * np.arccos(np.clip(np.abs(qa @ Rotation.from_matrix(B @ g).as_quat().T), 0, 1))))
    return best


def distinct(U, z, sep=3.0, keep=20):
    """Greedy: strongest first, at least sep deg apart."""
    out = []
    for i in range(len(U)):
        if not out or mis(U[i:i + 1], U[out]).min() > sep:
            out.append(i)
            if len(out) >= keep:
                break
    return U[out], z[out]


e, d = np.load(f"cache/e_{FIT}.npy"), np.load(f"cache/d_{FIT}.npy")
w = np.broadcast_to(P["weights"].reshape(-1)[None, None, :], e.shape); e = np.where(w > 0, e, 0).astype(np.float32); d = np.where(w > 0, d, 0).astype(np.float32)
wm = (P["weights"].reshape(-1) > 0)[None, None, :]
DATA_ = {"real": (e, d), "null": (scramble_eta(e, Ne, Nr, mask=wm), scramble_eta(d, Ne, Nr, mask=wm))}
pk = {k: IX.residual_peaks(v[0], v[1], Ne, Nr, THR) for k, v in DATA_.items()}
idx = {k: IX.PeakIndex(v, No, My) for k, v in pk.items()}
tr = np.load(f"cache/bed_{DATA}.npz")
tiles = sorted({(int(tr["iy"][i]) // TILE, int(tr["ix"][i]) // TILE) for i in range(len(tr["rot"]))})
print(f"setup {time.perf_counter() - t0:.0f} s; {len(tiles)} tiles", flush=True)


def work(job):
    kind, (ty, tx) = job
    ee, dd = DATA_[kind]
    cy, cx = ty * TILE + (TILE - 1) / 2, tx * TILE + (TILE - 1) / 2
    Et, Dt = IX.tile_rays(ee, geo, cx, cy, TILE), IX.tile_rays(dd, geo, cx, cy, TILE)
    if BLUR:
        f = (2 * BLUR + 1, 1)
        Et = ndi.uniform_filter(Et, size=f, mode="nearest") * f[0]; Dt = ndi.uniform_filter(Dt, size=f, mode="nearest") * f[0]
    sel = idx[kind].on_rays(geo.t(cx, cy), tol=TILE / 2 + 0.5)
    if not len(sel):
        return job, np.zeros((0, 3, 3)), np.zeros(0), None, 0
    pz = pk[kind]["z"][sel]
    order = np.argsort(-pz)                                  # peaks on the rays, strongest first
    s = IX.spread_top(pz, pk[kind]["o"][sel], M, BL, PB)
    offs = ((np.arange(TUBE) + 0.5) / TUBE - 0.5) * geo.deta
    Us = []
    for i in sel[s]:
        o, c, p = pk[kind]["o"][i], pk[kind]["c"][i], pk[kind]["p"][i]
        eta = geo.eta[c]
        for de in offs:
            g = v_at(o, eta + de, p); g /= np.linalg.norm(g)
            for a, length in classes[p]:
                Us.append(fiber_len(a, g, DPHI, length))
    U = np.concatenate(Us)
    z = IX.score_fibers(U, Et, Dt, geo, ax_all, ax_ch, ax_w)
    top = np.argsort(-z)[:400]
    Ud, zd = distinct(U[top], z[top])
    info = {"o": pk[kind]["o"][sel], "c": pk[kind]["c"][sel], "p": pk[kind]["p"][sel], "order": order, "seeds": s} if kind == "real" else None
    if kind == "real":
        info["Et"], info["Dt"] = None, None
    return job, Ud, zd, info, len(U)


def diag(i, info):
    """Per injected crystal: score of the true orientation on the tile's rays; rank of its best spot among the peaks on the rays; is a spot a seed."""
    U = tr["rot"][i:i + 1]
    ty, tx = int(tr["iy"][i]) // TILE, int(tr["ix"][i]) // TILE
    cy, cx = ty * TILE + (TILE - 1) / 2, tx * TILE + (TILE - 1) / 2
    Et, Dt = IX.tile_rays(e, geo, cx, cy, TILE), IX.tile_rays(d, geo, cx, cy, TILE)
    if BLUR:
        f = (2 * BLUR + 1, 1)
        Et = ndi.uniform_filter(Et, size=f, mode="nearest") * f[0]; Dt = ndi.uniform_filter(Dt, size=f, mode="nearest") * f[0]
    zt = float(IX.score_fibers(U, Et, Dt, geo, ax_all, ax_ch, ax_w)[0])
    o_, c_ = IX.predict_spots(geo, U, ax_all, ax_ch)
    ok = o_[0] >= 0
    so, sc, sp = o_[0][ok], c_[0][ok], np.broadcast_to(ax_ch[:, None], o_[0].shape)[ok]
    if info is None:
        return zt, -1, False, 0
    po, pc, pp = info["o"], info["c"], info["p"]
    rank_of = np.empty(len(po), int); rank_of[info["order"]] = np.arange(len(po))
    m = (po[:, None] - so[None]).__abs__() <= 1
    cd = np.abs(pc[:, None] - sc[None]); m &= np.minimum(cd, Ne - cd) <= 1
    m &= pp[:, None] == sp[None]
    hit = m.any(1)
    best = int(rank_of[hit].min()) if hit.any() else -1
    seeded = bool(hit[info["seeds"]].any())
    return zt, best, seeded, int(hit.sum())


jobs = [(k, t) for k in ("real", "null") for t in tiles]
res = {}; nc = 0
with ProcessPoolExecutor(max_workers=WK, mp_context=mp.get_context("fork")) as ex:
    for job, U, z, info, n in ex.map(work, jobs, chunksize=1):
        res[job] = (U, z, info); nc = max(nc, n)
print(f"searched {len(jobs)} tiles, up to {nc} candidates per tile ({time.perf_counter() - t0:.0f} s)", flush=True)
rows = []
for i in range(len(tr["rot"])):
    t = (int(tr["iy"][i]) // TILE, int(tr["ix"][i]) // TILE)
    U, z, info = res[("real", t)]; Un, zn, _ = res[("null", t)]
    m = mis(tr["rot"][i:i + 1], U)[0] if len(U) else np.zeros(0)
    hit = np.nonzero(m < 2)[0]
    zt, best, seeded, nhit = diag(i, info)
    rows.append({"radius": float(tr["radius"][i]), "fraction": float(tr["fraction"][i]), "rank": int(hit[0]) if len(hit) else -1, "zfound": float(z[hit[0]]) if len(hit) else 0.0,
                 "znull": float(zn.max()) if len(zn) else 0.0, "ztop": float(z[0]) if len(z) else 0.0, "ztrue": zt, "spot_rank": best, "seeded": seeded, "spots_in_peaks": nhit, "err": float(m[hit[0]]) if len(hit) else None})
    res_i = rows[-1]
for r in sorted({x["radius"] for x in rows}):
    for f in sorted({x["fraction"] for x in rows}):
        g = [x for x in rows if x["radius"] == r and x["fraction"] == f]
        print(f"r {r:.0f} f {f:.1f}: found {sum(x['rank'] >= 0 for x in g)}/{len(g)}, rank<=2 {sum(0 <= x['rank'] <= 2 for x in g)}, seeded {sum(x['seeded'] for x in g)}; z(true)/znull {[round(x['ztrue'] / max(x['znull'], 1e-9), 1) for x in g]}; best spot rank {[x['spot_rank'] for x in g]}", flush=True)
tot = len(rows)
print(f"TOTAL found {sum(x['rank'] >= 0 for x in rows)}/{tot}, rank<=2 {sum(0 <= x['rank'] <= 2 for x in rows)}, z>1.5 null {sum(x['zfound'] > 1.5 * x['znull'] for x in rows)}, seeded {sum(x['seeded'] for x in rows)}, true orientation z > 1.5 null {sum(x['ztrue'] > 1.5 * x['znull'] for x in rows)}, peak-list contains a spot {sum(x['spot_rank'] >= 0 for x in rows)} ({time.perf_counter() - t0:.0f} s)", flush=True)
json.dump(rows, open(f"out/fiber2_{TAG}.json", "w"))
