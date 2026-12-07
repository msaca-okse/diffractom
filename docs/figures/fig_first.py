"""Figure: what the first reconstruction gives: the dominant orientation of every voxel for the script's uniform grid and for the
notebook's tailored grid, and the data against the prediction for one rotation step. runs.py first_recon.

    python docs/figures/fig_first.py
"""
import numpy as np
import matplotlib.pyplot as plt

import style
from maps import draw_key, rgba

R = "/dtu-compute/msaca/claude_scratch/docs_fig/runs/"


def main():
    f = np.load(R + "first.npz")
    io = 60
    for theme in style.THEMES:
        t = style.use(theme, 14)
        fig = plt.figure(figsize=style.size(12.8, 4.4))
        W = 0.19; Hh = W * 12.8 / 4.4
        axes = [fig.add_axes([0.05 + i * 0.225, 0.12, W, Hh]) for i in range(2)]
        for ax, o, dn, title in ((axes[0], f["ori"], f["dens"], "uniform grid, 3° apart\nK = " + f"{int(f['K']):,}".replace(",", " ") + ", σ = 2°"),
                                 (axes[1], f["ori2"], f["dens2"], f"tailored grid\nK = {int(f['K2'])}, σ = 0.5°")):
            mask = dn > 0.08 * np.percentile(dn, 99)
            ax.imshow(rgba(o, mask), interpolation="nearest"); ax.set_xticks([0, 98]); ax.set_yticks([0, 98])
            ax.set_xlabel("column ix", labelpad=-4); ax.set_title(title, fontsize=13, color=t["fg"], pad=6, linespacing=1.3)
            for s_ in ax.spines.values(): s_.set_visible(True); s_.set_color(t["line"])
        axes[0].set_ylabel("row iy", labelpad=-6)
        k = fig.add_axes([0.485, 0.42, 0.075, 0.2]); draw_key(k, t, 0.85)
        fig.text(0.522, 0.37, "crystal direction\nalong the\nrotation axis z", ha="center", va="top", fontsize=11, color=t["muted"])
        b = f["b"][io, :, :, 0]; p = f["pred"][io, :, :, 0]; p2 = f["pred2"][io, :, :, 0]; v = np.percentile(b[b > 0], 99)
        for i, (m, title) in enumerate(((b, f"data, rotation step {io} of {f['b'].shape[0]} (ω = {io + 0.5:.1f}°), ring {{111}}"), (p, "predicted, uniform grid"), (p2, "predicted, tailored grid"))):
            ax = fig.add_axes([0.655, 0.685 - i * 0.265, 0.305, 0.185])
            ax.imshow(np.clip(m / v, 0, 1) ** 0.5, aspect="auto", cmap=style.cmap(theme), origin="lower", extent=(0, 360, 0, m.shape[0]), interpolation="nearest")
            ax.set_title(title, fontsize=12.5, color=t["fg"], loc="left", pad=3); ax.set_yticks([0, m.shape[0] - 1]); ax.set_ylabel("translation", fontsize=11)
            ax.set_xticks([0, 90, 180, 270, 360]); ax.set_xticklabels([] if i < 2 else ["0°", "90°", "180°", "270°", "360°"])
            for s_ in ax.spines.values(): s_.set_visible(True); s_.set_color(t["line"])
        ax.set_xlabel("azimuth η", labelpad=1)
        cb = fig.add_axes([0.968, 0.205, 0.009, 0.665])
        cb.imshow(np.linspace(0, 1, 256)[::-1, None], aspect="auto", cmap=style.cmap(theme), extent=(0, 1, 0, 1))
        cb.set_xticks([]); cb.set_yticks([])
        fig.text(0.9725, 0.885, "max", ha="center", va="bottom", fontsize=10.5, color=t["muted"]); fig.text(0.9725, 0.198, "0", ha="center", va="top", fontsize=10.5, color=t["muted"])
        for s_ in cb.spines.values(): s_.set_visible(False)
        fig.text(0.05, 0.915, "The strongest orientation in every voxel", fontsize=15.5, weight=500, color=t["fg"])
        
        style.save_still(fig, f"first_result_{theme}", dpi=150); plt.close(fig)
    style.register({"first_result_light.webp": "Result of the first reconstruction: orientation maps and data against prediction, light.", "first_result_dark.webp": "The same, dark."})


if __name__ == "__main__":
    main()
