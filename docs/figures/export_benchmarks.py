"""Export the benchmark results (benchmarks/results/*.jsonl, newest result per version, case and mode, as report.py reads
them) to docs/_static/data/benchmarks.json for the interactive chart of the documentation.

    python docs/figures/export_benchmarks.py
"""
import glob
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks"))
import report  # noqa: E402

rows = report.load(sorted(glob.glob(str(ROOT / "benchmarks" / "results" / "*.jsonl"))))
versions = report.versions_of(rows)
plain = lambda s: re.sub(r"`([^`]*)`", r"\1", s)
out_v = [dict(sha=v["sha"], date=v["date"][:10], label=plain(report.LABELS.get(v["sha"], v["subject"]))) for v in versions]
cases = {}
for r in rows:
    c = r["case"]
    key = f'{c["K"]}|{c["N"]}|{c["sigma_deg"]:g}'
    e = cases.setdefault(key, dict(K=c["K"], N=c["N"], sigma=c["sigma_deg"], runs={}))
    ph = r.get("phases", {})
    f = ph.get("fista", {})
    s_it = f.get("steady_per_iteration") or f.get("per_iteration") if r["status"] == "ok" else None
    e["runs"][f'{r["version"]["sha"]}|{c["mode"]}'] = dict(
        status=r["status"], s_it=s_it, gpu_mib=r.get("peak_gpu_mib") if r["status"] == "ok" else None,
        gpu_name=r.get("machine", {}).get("gpu", ""))
titles = {f"{K}|{N}|{s:g}": t for t, K, N, s in report.CASES}
base = report.BASE
for key, e in cases.items():
    if key in titles:
        e["title"] = titles[key]
    elif (e["K"], e["N"], e["sigma"]) == (base["K"], base["N"], base["sigma_deg"]):
        e["title"] = "base case"
    n_ok = sum(1 for x in e["runs"].values() if x["s_it"])
    e["n_ok"] = n_ok
order = sorted(cases, key=lambda k: (k not in titles and cases[k].get("title") != "base case", cases[k]["N"], cases[k]["K"], cases[k]["sigma"]))
data = dict(versions=out_v, cases=[dict(key=k, **cases[k]) for k in order if cases[k]["n_ok"] >= 2],
            note="One NVIDIA A40 (node n-62-18-4); synthetic problems with 360 rotation steps, 360 azimuthal bins and 14 rings; "
                 "seconds per FISTA iteration (steady state) and peak GPU memory of the process.")
path = ROOT / "docs" / "_static" / "data" / "benchmarks.json"
path.write_text(json.dumps(data, separators=(",", ":")))
print(path, path.stat().st_size, "bytes,", len(out_v), "versions,", len(data["cases"]), "cases")
