"""Figure: three orientation bases on the same simulated sample (10 degree mosaicity, 99 x 99 voxels): orientation maps, the
misorientation to the ground truth, and what each basis costs. runs.py bases_recon / bases_time.

    python docs/figures/fig_bases.py
"""
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import style
from maps import draw_key

R = "/dtu-compute/msaca/claude_scratch/docs_fig/runs/"
ORDER = [("uniform", "Uniform grid"), ("indexed", "From indexing"), ("odf", "From the bulk ODF")]


def main():
    d = np.load(R + "bases_maps.npz"); res = json.load(open(R + "bases.json")); tim = json.load(open(R + "bases_time.json"))
    for theme in style.THEMES:
        t = style.use(theme, 14)
        FW, FH = 10.0, 6.8
        fig = plt.figure(figsize=style.size(FW, FH))
        W = 0.19; X0 = 0.035; gap = 0.06
        mis_cm = LinearSegmentedColormap.from_list("m", ["#e9eef6", "#7a9cc6", "#3b4f8a", "#1b1340"] if theme == "light" else ["#1b2a44", "#3f6aa8", "#9fbde6", "#f2f6ff"])
        for j in range(len(ORDER) + 1):
            x = X0 + j * (W + gap)
            Hh = W * FW / FH
            a = fig.add_axes([x, 0.585, W, Hh]); b = fig.add_axes([x, 0.235, W, Hh]) if j else None
            if j == 0:
                a.imshow(d["gt_ipf"], interpolation="nearest"); a.set_title("Ground truth", fontsize=15, color=t["fg"], weight=500, pad=6)
                k = fig.add_axes([x + 0.012, 0.30, W - 0.024, 0.2]); draw_key(k, t)
                fig.text(x + W / 2, 0.285, "color: the crystal direction\nalong the sample's z axis", ha="center", va="top", fontsize=12, color=t["muted"])
            else:
                key, title = ORDER[j - 1]
                a.imshow(d[f"{key}_ipf"], interpolation="nearest"); a.set_title(title, fontsize=15, color=t["fg"], weight=500, pad=6)
                m = d[f"{key}_mis"][::-1, ::-1]
                img = mis_cm(np.clip(m / 5.0, 0, 1)); img[~np.isfinite(m), 3] = 0
                b.imshow(img, interpolation="nearest")
                r = res[key]; tt = tim.get(key, {})
                ncoef = r.get("n_coeff", r["K"] * 99 * 99)
                lines = [f"orientations: {r['K']:,}".replace(",", " "), (f"coefficients: {ncoef / 1e6:,.0f} M" if ncoef >= 1e7 else f"coefficients: {ncoef / 1e6:.1f} M").replace(",", " "),
                         f"per iteration: {tt['s_per_it']:.2g} s" if tt else "per iteration: –",
                         f"median error: {r['median']:.2f}°"]
                for i, s in enumerate(lines):
                    fig.text(x, 0.195 - i * 0.034, s, fontsize=12.5, color=t["fg"] if i == 3 else t["muted"], weight=500 if i == 3 else 400)
            for ax in (a, b):
                if ax is None: continue
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values(): s.set_visible(True); s.set_color(t["line"])
        fig.text(X0 + W + gap, 0.546, "misorientation to the ground truth", fontsize=12.5, color=t["muted"])
        cax = fig.add_axes([X0 + W + gap + 0.37, 0.551, 0.16, 0.013])
        cax.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=mis_cm, extent=(0, 5, 0, 1)); cax.set_yticks([]); cax.set_xticks([0, 1, 2, 3, 4, 5])
        cax.set_xticklabels(["0°", "1", "2", "3", "4", "≥ 5°"], fontsize=11); cax.tick_params(length=2, pad=2)
        for s in cax.spines.values(): s.set_visible(False)
        fig.text(X0, 0.955, "Three orientation bases on the same data", fontsize=19, weight=500, color=t["fg"])
        fig.text(X0, 0.035, "Simulated sample, 10° mosaicity, 99 × 99 voxels; 200 FISTA iterations each; times on one V100 GPU.", fontsize=12, color=t["muted"])
        style.save_still(fig, f"bases3_{theme}", dpi=150); plt.close(fig)
    style.register({"bases3_light.webp": "Three orientation bases on the simulated 10 deg sample (no local basis), light.", "bases3_dark.webp": "The same, dark."})


if __name__ == "__main__":
    main()
