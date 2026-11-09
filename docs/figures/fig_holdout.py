"""Figure: holding rotation angles out to choose a regularisation weight. Example data of the repository (runs.py holdout for
the measured sinogram, runs.py holdout_cv for the five splits and six total-variation weights).

    python docs/figures/fig_holdout.py
"""
import json

import numpy as np
import matplotlib.pyplot as plt

import style

RUN = "/dtu-compute/msaca/claude_scratch/docs_fig/runs/holdout.json"
CV = "/dtu-compute/msaca/claude_scratch/docs_fig/runs/holdout_cv.json"
MAPS = "/dtu-compute/msaca/claude_scratch/docs_fig/runs/holdout_cv_maps.npz"
CS = ["0.003", "0.01", "0.03", "0.1", "0.3"]
SHOWN = ["0", "0.03", "0.3"]


def main():
    r = json.load(open(RUN)); cv = json.load(open(CV)); mp = np.load(MAPS)
    sino = np.array(r["sino"]); No = sino.shape[0]
    test = (np.arange(No) // 5) % 5 == 2
    cw = np.array([float(c) for c in CS])
    rel = np.array([[100 * (cv[f"{s}/{c}"]["test"] / cv[f"{s}/0"]["test"] - 1) for c in CS] for s in range(5)])
    base = np.array([cv[f"{s}/0"]["test"] for s in range(5)])
    best = CS[int(np.argmin(rel.mean(0)))]
    print("relative change per split (%):\n", np.round(rel, 2), "\nbest", best, "spread of the absolute deviance", np.round(100 * (base.max() / base.min() - 1), 1), "%")
    fov = mp["fov"]
    for theme in style.THEMES:
        t = style.use(theme, 15)
        cm = style.cmap(theme)
        fig = plt.figure(figsize=style.size(12.8, 4.9))
        a = fig.add_axes([0.06, 0.2, 0.2, 0.6]); d = fig.add_axes([0.36, 0.2, 0.21, 0.6])
        # 1. the held-out angles
        v = sino / np.percentile(sino, 99.7)
        a.imshow(np.clip(v, 0, 1).T ** 0.7, aspect="auto", origin="lower", cmap=cm, extent=(0, 180, 0, sino.shape[1]), interpolation="nearest")
        dw = 180 / No; i = 0
        while i < No:
            if test[i]:
                j = i
                while j + 1 < No and test[j + 1]: j += 1
                a.axvspan(i * dw, (j + 1) * dw, fc=t["fg"], alpha=0.16, ec=t["fg"], lw=0.9, hatch="////")
                i = j + 1
            else: i += 1
        for s in a.spines.values(): s.set_visible(True)
        a.set(xlabel="rotation angle ω (deg)", ylabel="translation index", xticks=[0, 60, 120, 180], yticks=[0, sino.shape[1] - 1])
        a.set_title("Held-out angles", loc="left", fontsize=15.5, color=t["fg"], pad=8)
        # 2. the change in held-out error, per split
        d.axhline(0, color=t["muted"], lw=1.2, ls="--")
        d.text(cw[0] * 0.92, 0.25, "no regularisation", color=t["muted"], fontsize=12.5, ha="left", va="bottom")
        d.semilogx(cw, rel.mean(0), "-", color=t["c1"], lw=1.6, alpha=0.8)
        jit = np.array([-0.08, -0.04, 0, 0.04, 0.08])
        for s in range(5):
            d.semilogx(cw * 10 ** jit[s], rel[s], "o", color=t["c1"], ms=5.5, mec=t["bg"], mew=0.8, zorder=4)
        k = CS.index(best)
        d.plot(cw[k], rel.mean(0)[k], "o", ms=22, mfc="none", mec=t["c2"], mew=2.0)
        d.annotate("lowest in all\nfive splits", (cw[k], rel.mean(0)[k]), xytext=(0.0024, -1.75), textcoords="data", color=t["fg"], ha="left", va="center", fontsize=12.5,
                   arrowprops=dict(arrowstyle="-", color=t["c2"], lw=1))
        d.text(0.0024, 3.9, "dots: the five splits\nline: their mean\nlower is better", color=t["muted"], fontsize=11.5, ha="left", va="top", linespacing=1.25)
        d.set_xticks(cw); d.set_xticklabels([c for c in CS], fontsize=11.5); d.minorticks_off()
        d.set(xlabel="total-variation weight c", ylabel="held-out deviance change (%)", ylim=(-2.2, 4.2), xlim=(0.002, 0.45))
        d.set_title("Choosing the TV weight", loc="left", fontsize=15.5, color=t["fg"], pad=8); d.grid(True, axis="y", alpha=0.6)
        # 3. what the weight does to the image
        fig.text(0.635, 0.83, "Density of one split's fit", fontsize=15.5, color=t["fg"], weight=500)
        mx = np.percentile(mp["0"][fov], 99.5)
        for i, c in enumerate(SHOWN):
            ax = fig.add_axes([0.625 + i * 0.123, 0.31, 0.115, 0.42])
            img = cm(np.clip(mp[c] / mx, 0, 1)); img[~fov, 3] = 0
            ax.imshow(img, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
            for s_ in ax.spines.values(): s_.set_visible(False)
            ax.set_title("no TV" if c == "0" else f"c = {c}", fontsize=13, color=t["fg"], pad=5)
            ax.text(0.5, -0.05, f"{cv['2/' + c]['holes']} empty\nvoxels", transform=ax.transAxes, ha="center", va="top", fontsize=11.5, color=t["muted"], linespacing=1.15)
        cax = fig.add_axes([0.70, 0.085, 0.2, 0.022])
        cax.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=cm, extent=(0, 1, 0, 1)); cax.set_xticks([]); cax.set_yticks([])
        for s_ in cax.spines.values(): s_.set_visible(False)
        fig.text(0.695, 0.096, "density 0", ha="right", va="center", fontsize=11.5, color=t["muted"]); fig.text(0.905, 0.096, "high", ha="left", va="center", fontsize=11.5, color=t["muted"])
        style.save_still(fig, f"holdout_{theme}", dpi=150); plt.close(fig)
    style.register({"holdout_light.webp": "Held-out rotation angles: which rows, the change in held-out error with the TV weight over five splits, density maps, light.",
                    "holdout_dark.webp": "The same, dark."})


if __name__ == "__main__":
    main()
