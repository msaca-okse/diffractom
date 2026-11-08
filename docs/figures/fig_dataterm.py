"""Figure: the Poisson likelihood against least squares at low counts, and how fast the three Poisson solvers get there.
Simulated sample (10 degree mosaicity, indexed basis); runs.py solvers_noise / solvers_conv.

    python docs/figures/fig_dataterm.py
"""
import json
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import style
from maps import misorientation

R = "/dtu-compute/msaca/claude_scratch/docs_fig/runs/"


def main():
    nz = json.load(open(R + "solvers_noise.json")); cv = json.load(open(R + "solvers_conv.json"))
    gt = np.load(R + "bases_maps.npz")["gt"][::4, ::4]; gv = np.load(R + "bases_maps.npz")["gt_valid"][::4, ::4]
    maps = {}
    for k in ("LS", "P"):
        m = np.load(R + f"medoid_noise_{k}_0.0843.npz")["medoid"]
        v = gv & np.isfinite(m[..., 0, 0])
        maps[k] = misorientation(gt, m, v)
    levels = [("clean", "no noise"), ("0.337", ""), ("0.0843", "")]
    for theme in style.THEMES:
        t = style.use(theme, 14)
        fig = plt.figure(figsize=style.size(12.8, 4.6))
        a = fig.add_axes([0.075, 0.19, 0.235, 0.62]); b = fig.add_axes([0.375, 0.21, 0.165, 0.60])
        c = fig.add_axes([0.555, 0.21, 0.165, 0.60]); dax = fig.add_axes([0.83, 0.19, 0.155, 0.62])
        # accuracy against counts
        xs = np.arange(3)
        for key, lab, col, mk in (("LS", "least squares", t["c2"], "s"), ("Poisson", "Poisson likelihood", t["c1"], "o")):
            ys = [100 * nz[f"{lv}/{key}"]["frac5"] for lv, _ in levels]
            a.plot(xs, ys, "-" + mk, color=col, ms=8, mec=t["bg"], mew=1.5)
            a.annotate(lab, (xs[-1], ys[-1]), xytext=(-6, 8 if key == "LS" else -16), textcoords="offset points", ha="right", color=t["fg"], fontsize=13)
        a.set_xticks(xs); a.set_xticklabels(["no noise", f"{nz['0.337/photons']:.1f}", f"{nz['0.0843/photons']:.1f}"])
        a.set_xlabel("photons per data point (median)"); a.set_ylabel("voxels more than 5° off (%)"); a.set_ylim(0, 30); a.grid(True, axis="y", alpha=0.6)
        a.set_title("Accuracy at low counts", loc="left", fontsize=15, color=t["fg"], pad=8)
        mis_cm = LinearSegmentedColormap.from_list("m", [t["line"], t["c1"], t["c3"], t["c2"]])
        for ax, k, title in ((b, "LS", "least squares"), (c, "P", "Poisson likelihood")):
            m = maps[k][::-1, ::-1].T[::-1] if False else maps[k]
            img = mis_cm(np.clip(m / 5.0, 0, 1)); img[~np.isfinite(m), 3] = 0
            ax.imshow(img, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(True); s.set_color(t["line"])
            ax.set_title(title, fontsize=14, color=t["fg"], pad=6)
        fig.text(0.375, 0.885, f"Error maps, {nz['0.0843/photons']:.1f} photons", fontsize=15, color=t["fg"], weight=500)
        cax = fig.add_axes([0.42, 0.10, 0.25, 0.025]); cax.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=mis_cm, extent=(0, 5, 0, 1))
        cax.set_yticks([]); cax.set_xticks([0, 1, 2, 3, 4, 5]); cax.set_xticklabels(["0°", "1", "2", "3", "4", "≥ 5°"], fontsize=11); cax.tick_params(length=2, pad=2)
        for s_ in cax.spines.values(): s_.set_visible(False)
        # convergence of the Poisson solvers
        for name, col, mk in (("SPDHG (8 subsets)", t["c1"], "o"), ("PDHG", t["c3"], "^"), ("FISTA, Poisson", t["c4"], "s")):
            cu = cv[name]["curve"]; e = np.array(sorted(map(int, cu))); y = np.array([cu[str(k)] for k in e])
            dax.semilogx(e, y, "-" + mk, color=col, ms=6, mec=t["bg"], mew=1, label=name.split(" ")[0].rstrip(","))
        dax.set_xlabel("passes over the data"); dax.set_ylabel("held-out deviance", labelpad=2); dax.grid(True, axis="y", alpha=0.6); dax.tick_params(axis="y", labelsize=11)
        dax.legend(loc="upper right", fontsize=12, handlelength=1.4); dax.set_ylim(0.0145, 0.045)
        dax.set_title("Solver speed", loc="left", fontsize=15, color=t["fg"], pad=8)
        style.save_still(fig, f"dataterm_{theme}", dpi=150); plt.close(fig)
    style.register({"dataterm_light.webp": "Poisson against least squares at low counts and the Poisson solvers' convergence, light.", "dataterm_dark.webp": "The same, dark."})


if __name__ == "__main__":
    main()
