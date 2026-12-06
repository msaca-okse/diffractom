"""Union of two candidate sets (vs_clusters / vs_L2 files) for vs_am.py add: B's candidates that repeat one of A's (within
2 deg, tiles <= 2 apart) are dropped.    python merge_union.py A B OUT"""
import os, sys
import numpy as np
from scipy.spatial.transform import Rotation
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.environ.get("AM_DIR", "/dtu-compute/msaca/claude_scratch/am_night"))   # data: the amphibolite workspace
sys.path.insert(0, "/dtu-compute/msaca/rocks_texture_tomography"); sys.path.insert(0, "/dtu-compute/msaca/rocks_texture_tomography/texture_tomography")
import rock_phases as RP
A, B, OUT = sys.argv[1:4]
names = ["Hornblende", "Albite"]; mats = RP.materials("amphibolite", names)
for nm in names:
    pg = np.asarray(mats[nm].point_group_matrices, np.float64).reshape(-1, 3, 3); G = pg[np.linalg.det(pg) > 0]
    ca, cb = np.load(f"out/vs_clusters_{nm}{A}.npz"), np.load(f"out/vs_clusters_{nm}{B}.npz")
    la, lb = np.load(f"out/vs_L2_{nm}{A}.npz")["best"], np.load(f"out/vs_L2_{nm}{B}.npz")["best"]
    assert np.array_equal(ca["hy"], cb["hy"]) and np.array_equal(ca["hx"], cb["hx"])
    qb = Rotation.from_matrix(lb).as_quat(); M = np.full((len(lb), len(la)), 180.0)
    for g in G:
        M = np.minimum(M, np.degrees(2 * np.arccos(np.clip(np.abs(qb @ Rotation.from_matrix(la @ g).as_quat().T), 0, 1))))
    tl = lambda c, j: np.stack([c["hy"][c["tiles"][c["offs"][j]:c["offs"][j + 1]]], c["hx"][c["tiles"][c["offs"][j]:c["offs"][j + 1]]]], 1)
    keep = [i for i in range(len(lb)) if not any((np.abs(tl(cb, i)[:, None] - tl(ca, j)[None]).max(-1) <= 2).any() for j in np.nonzero(M[i] < 2)[0])]
    nB = [int(cb["offs"][i + 1] - cb["offs"][i]) for i in keep]
    tiles = np.concatenate([ca["tiles"]] + [cb["tiles"][cb["offs"][i]:cb["offs"][i + 1]] for i in keep])
    n = np.concatenate([ca["n"], np.array(nB, int)])
    cands = np.concatenate([ca["cands"], cb["cands"]]); null_k = np.concatenate([ca["null_k"], cb["null_k"][keep] + len(ca["cands"])])
    np.savez(f"out/vs_clusters_{nm}{OUT}.npz", rot=np.concatenate([ca["rot"], cb["rot"][keep]]), score=np.concatenate([ca["score"], cb["score"][keep]]), n=n,
             offs=np.cumsum(np.r_[0, n]), tiles=tiles, hy=ca["hy"], hx=ca["hx"], tile_n=ca["tile_n"], null_k=null_k, cands=cands)
    np.savez(f"out/vs_L2_{nm}{OUT}.npz", best=np.concatenate([la, lb[keep]]))
    print(f"{nm}: {len(la)} from {A} + {len(keep)} of {len(lb)} from {B}")
