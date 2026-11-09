"""Figure: where the GPU memory of one SPDHG reconstruction goes, for a small and a large problem, with the coefficients on the
GPU or streamed from host memory. runs.py memory (sizes of the arrays; total measured with nvidia-smi).

    python docs/figures/fig_memory.py
"""
import json

import numpy as np
import matplotlib.pyplot as plt

import style

R = "/dtu-compute/msaca/claude_scratch/docs_fig/runs/memory.json"
GiB = 2 ** 30


def main():
    d = json.load(open(R))
    rows = [("example/all", "small, on the GPU"), ("example/none", "small, streamed"),
            ("large/auto", "large, on the GPU"), ("large/none", "large, streamed")]
    for theme in style.THEMES:
        t = style.use(theme, 14)
        cats = [("data_arrays", "data arrays (4)", t["c1"]), ("coeff_arrays", "coefficient arrays (3)", t["c2"]),
                ("stream_buffers", "streaming buffers", t["c4"]), ("pf_matrix", "pole-figure matrix", t["c3"]),
                ("rest", "other", t["line"])]
        fig = plt.figure(figsize=style.size(12.8, 5.0))
        ax = fig.add_axes([0.30, 0.21, 0.67, 0.5])
        for i, (key, lab) in enumerate(rows):
            r = d[key]; y = len(rows) - 1 - i
            vals = {"data_arrays": r["data_arrays"], "coeff_arrays": r["coeff_arrays"], "stream_buffers": r["stream_buffers"], "pf_matrix": r["pf_matrix"]}
            vals["rest"] = r["measured_mib"] * 2 ** 20 - sum(vals.values())
            x0 = 0
            for k, _, col in cats:
                v = vals[k] / GiB
                if v <= 0: continue
                ax.barh(y, v, left=x0, height=0.62, color=col, edgecolor=t["bg"], linewidth=2)
                if v > 0.55 and key.startswith("large"): ax.text(x0 + v / 2, y, f"{v:.1f}", ha="center", va="center", fontsize=11 if v < 1.4 else 12, color="#ffffff" if k != "rest" else t["fg"])
                x0 += v
            ax.text(33.0, y, f"{r['measured_mib'] / 1024:.1f} GiB", va="center", fontsize=13, color=t["fg"], weight=500)
            if key.startswith("example"):
                parts = [f"{nm} {vals[k] / GiB:.2g}" for k, nm in (("data_arrays", "data"), ("coeff_arrays", "coefficients"), ("stream_buffers", "streaming"), ("pf_matrix", "PF matrix"), ("rest", "other")) if vals[k] > 0]
                ax.text(x0 + 0.5, y, "(" + ", ".join(parts) + " GiB)", va="center", fontsize=11.5, color=t["muted"])
            ax.text(-0.015, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=13.5, color=t["fg"])
        ax.set_yticks([]); ax.set_xlim(0, 36.5); ax.set_xlabel("GPU memory (GiB)"); ax.grid(True, axis="x", alpha=0.6); ax.set_axisbelow(True)
        ax.axvline(32, color=t["muted"], lw=1.2, ls="--"); ax.text(31.8, 3.42, "GPU size (32 GiB)", ha="right", fontsize=12, color=t["muted"]); ax.text(33.0, 3.42, "total", fontsize=12, color=t["muted"])
        for s in ("left",): ax.spines[s].set_visible(False)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(fc=col, ec="none", label=lab) for _, lab, col in cats], ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02),
                  fontsize=12.5, handlelength=1.1, columnspacing=1.2, frameon=False)
        ex, lg = d["example/all"], d["large/none"]
        fig.text(0.02, 0.945, "GPU memory of one reconstruction (SPDHGPoisson, 10 000 orientations)", fontsize=16.5, weight=500, color=t["fg"])
        fig.text(0.02, 0.025, "small: 99 × 99 voxels, data 180 × 103 × 900; large: 400 × 400 voxels, data 360 × 400 × 5 040. One V100 (32 GiB).", fontsize=11.5, color=t["muted"])
        style.save_still(fig, f"memory_{theme}", dpi=150); plt.close(fig)
    style.register({"memory_light.webp": "GPU memory of an SPDHG reconstruction by array, small and large problem, light.", "memory_dark.webp": "The same, dark."})


if __name__ == "__main__":
    main()
