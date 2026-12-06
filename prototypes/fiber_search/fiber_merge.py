"""Merge the tile parts of am_fiber.py (MODE=full PART=i:n) into out/vs_top_<PHASE><TAGX>.npz.
    python fib_merge.py PHASE TAGX N"""
import sys, json
import numpy as np
import os
os.chdir(os.environ.get("AM_DIR", "/dtu-compute/msaca/claude_scratch/am_night"))
PHASE, TAGX, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
parts = [np.load(f"out/vs_top_{PHASE}{TAGX}_part{i}.npz") for i in range(N)]
off = np.cumsum([0] + [len(p["cands"]) for p in parts])
idx = np.concatenate([np.where(p["real_idx"] >= 0, p["real_idx"] + o, -1) for p, o in zip(parts, off)])
out = {k: np.concatenate([p[k] for p in parts]) for k in ("hy", "hx", "real_ztr", "real_zte", "null_idx", "null_ztr", "null_zte")}
np.savez(f"out/vs_top_{PHASE}{TAGX}.npz", cands=np.concatenate([p["cands"] for p in parts]), sig=parts[0]["sig"], n=parts[0]["n"], real_idx=idx.astype(np.int32), **out)
js = [json.load(open(f"out/vs_fiber_{PHASE}{TAGX}_part{i}.json")) for i in range(N)]
json.dump({"phase": PHASE, "tiles": sum(j["tiles"] for j in js), "search_s": sum(j["search_s"] for j in js), "parts": js}, open(f"out/vs_fiber_{PHASE}{TAGX}.json", "w"), indent=1)
print(f"{PHASE}{TAGX}: {len(out['hy'])} tiles, {off[-1]} candidates, search {sum(j['search_s'] for j in js):.0f} s")
