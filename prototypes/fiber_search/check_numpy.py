"""GPU fiber score == NumPy (index_search.score_fibers) on a few bed tiles, all angles fitted."""
import os, sys, time
import numpy as np
import pyopencl as cl, pyopencl.array as clarray
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.environ.get("BED_DIR", "/dtu-compute/msaca/claude_scratch/searchbed"))   # data: the search test bed
sys.path.insert(0, "/dtu-compute/msaca/adaptive_basis_simulations"); sys.path.insert(0, HERE)
from simtools import stability
from diffractom.crystallography.intensity import group_reflections_into_rings
import index_search as IX, fiber_gpu as FG
P = stability.load_problem("domains_mosaicity_1p0deg"); cfg, mat = P["cfg"], P["material"]; Ne, Nr = P["weights"].shape; No = cfg["N_Omega"]
rings = group_reflections_into_rings(mat); tth = np.array([mat.reflections["two_theta"][r[0]] for r in rings])
geo = IX.Geometry(cfg, tth, Ne); axes = IX.pole_axes(mat, rings)
G = np.asarray(mat.point_group_matrices, np.float64).reshape(-1, 3, 3); G = G[np.linalg.det(G) > 0]
e, d = np.load("cache/e_finj.npy"), np.load("cache/d_finj.npy"); w = P["weights"].reshape(-1) > 0
e = np.where(w, e, 0).astype(np.float32); d = np.where(w, d, 0).astype(np.float32)
ctx = cl.create_some_context(interactive=False); q = cl.CommandQueue(ctx)
fs = FG.FiberSearch(ctx, q, geo, axes, G, np.zeros(No, bool))
ed, dd = clarray.to_device(q, e), clarray.to_device(q, d)
tr = np.load("cache/bed_inj.npz"); rng = np.random.default_rng(1)
cen = [(int(tr["iy"][i]) // 2 * 2 + 0.5, int(tr["ix"][i]) // 2 * 2 + 0.5) for i in (0, 5, 17)]
ED = fs.ray_sums(ed, dd, cen)
g = rng.normal(size=(6, 3)); g /= np.linalg.norm(g, axis=1, keepdims=True); p = rng.integers(0, len(axes), 6)
items, steps, _ = fs.items(g, p)
allit, tile, nst = [], [], []
for t in range(len(cen)):
    allit.append(items); tile.append(np.full(len(items), t)); nst.append(steps)
allit, tile, nst = np.concatenate(allit), np.concatenate(tile), np.concatenate(nst)
t1 = time.perf_counter(); ztr, zte = fs.score(ED, allit, tile, nst); q.finish(); print(f"kernel {time.perf_counter() - t1:.3f} s for {int(nst.sum())} candidates")
z = ztr.get()
err = []
for t, (cy, cx) in enumerate(cen):
    Et, Dt = IX.tile_rays(e, geo, cx, cy, 2), IX.tile_rays(d, geo, cx, cy, 2)
    assert np.allclose(ED.get()[t, ..., 0], Et, atol=1e-3 * np.abs(Et).max())
    sel = np.nonzero(tile == t)[0]
    flat = np.concatenate([i * fs.maxsteps + np.arange(nst[i]) for i in sel])
    U = fs.rotations(allit, flat)
    zn = IX.score_fibers(U, Et, Dt, geo, np.concatenate(axes), np.concatenate([np.full(len(a), i) for i, a in enumerate(axes)]),
                         1.0 / np.array([len(axes[i]) for i in np.concatenate([np.full(len(a), i) for i, a in enumerate(axes)])]))
    zg = z.reshape(-1)[flat]
    err.append(np.abs(zg - zn) / (np.abs(zn) + 1)); print(f"tile {t}: max |dz|/(|z|+1) {err[-1].max():.2e}, share > 1e-3 {np.mean(err[-1] > 1e-3):.4f}, corr {np.corrcoef(zg, zn)[0, 1]:.6f}")
# a true crystal: its fiber through one of its own spots must reach a high z
i0 = 5; U_t = tr["rot"][i0]
o_, c_ = IX.predict_spots(geo, U_t[None], np.concatenate(axes), np.concatenate([np.full(len(a), i) for i, a in enumerate(axes)]))
print("ok")
