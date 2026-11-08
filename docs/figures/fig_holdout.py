"""Figure: holding rotation angles out to check a fit and to choose a regularisation weight. Example data of the repository
(runs.py holdout; TV sweep from the study of the SPDHG total variation).

    python docs/figures/fig_holdout.py
"""
import json

import numpy as np
import matplotlib.pyplot as plt

import style

RUN = "/dtu-compute/msaca/claude_scratch/docs_fig/runs/holdout.json"
TV = "/dtu-compute/msaca/claude_scratch/poisson_rocks/out/example_tv.json"


def main():
    r = json.load(open(RUN)); tv = json.load(open(TV))
    sino = np.array(r["sino"]); test = np.array(r["test_rows"], bool)
    no = r["tvs"]["no regularisation"]
    ep = np.array(sorted(map(int, no["test"])))
    tr = np.array([no["train"][str(e)] for e in ep]); te = np.array([no["test"][str(e)] for e in ep])
    c = [x for x in tv["runs"] if x["epochs"] == 100 and x["tv"] > 0 and x["tv_prob"] != 0.5]
    # a duplicate run with another tv_prob is left out
    seen = {}
    for x in c: seen.setdefault(round(x["tv"]), x)
    c = sorted(seen.values(), key=lambda x: x["tv"])
    cw = np.array([x["tv"] / tv["scale"] for x in c]); dev = np.array([x["test_dev"] for x in c])
    base = [x for x in tv["runs"] if x["epochs"] == 100 and x["tv"] == 0][0]["test_dev"]
    print("c", np.round(cw, 4), "dev", np.round(dev, 5), "no tv", round(base, 5))
    for theme in style.THEMES:
        t = style.use(theme, 15)
        fig = plt.figure(figsize=style.size(12.8, 4.7))
        a = fig.add_axes([0.07, 0.22, 0.245, 0.6]); b = fig.add_axes([0.405, 0.22, 0.24, 0.6]); d = fig.add_axes([0.745, 0.22, 0.24, 0.6])
        v = sino / np.percentile(sino, 99.7)
        a.imshow(np.clip(v, 0, 1).T ** 0.7, aspect="auto", origin="lower", cmap=style.cmap(theme), extent=(0, 180, 0, sino.shape[1]), interpolation="nearest")
        dw = 180 / len(test); i = 0
        while i < len(test):
            if test[i]:
                j = i
                while j + 1 < len(test) and test[j + 1]: j += 1
                a.axvspan(i * dw, (j + 1) * dw, fc=t["accent"], alpha=0.30, ec=t["accent"], lw=1.0, hatch="///")
                i = j + 1
            else: i += 1
        for s in a.spines.values(): s.set_visible(True)
        a.set(xlabel="rotation angle ω (deg)", ylabel="translation", xticks=[0, 60, 120, 180])
        a.set_title("Held-out angles (stripes)", loc="left", fontsize=15.5, color=t["fg"], pad=8)
        b.semilogx(ep, tr, "-o", color=t["c1"], ms=5); b.semilogx(ep, te, "-o", color=t["c2"], ms=5)
        b.annotate("fitted angles", (ep[-1], tr[-1]), xytext=(-4, -16), textcoords="offset points", color=t["fg"], ha="right", fontsize=14)
        b.annotate("held-out angles", (ep[-1], te[-1]), xytext=(-4, 22), textcoords="offset points", color=t["fg"], ha="right", fontsize=14)
        b.set(xlabel="epochs (passes over the data)", ylabel="deviance per data point", ylim=(0.06, 0.13), xlim=(4, 400))
        b.set_title("Error during the fit", loc="left", fontsize=15.5, color=t["fg"], pad=8); b.grid(True, axis="y", alpha=0.6)
        d.semilogx(cw, dev, "-o", color=t["c2"], ms=7)
        i = int(np.argmin(dev))
        d.plot(cw[i], dev[i], "o", ms=15, mfc="none", mec=t["brand"], mew=2.2)
        d.annotate("best weight", (cw[i], dev[i]), xytext=(0, -24), textcoords="offset points", color=t["fg"], ha="center", fontsize=14)
        d.set_ylim(0.0718, 0.0762)
        d.axhline(base, color=t["muted"], lw=1.3, ls="--"); d.text(cw[0], base + 0.00012, "no total variation", color=t["muted"], fontsize=13.5, ha="left", va="bottom")
        d.set(xlabel="total-variation weight\n(relative to the data term)", ylabel="held-out deviance")
        d.set_title("Choosing a setting", loc="left", fontsize=15.5, color=t["fg"], pad=8); d.grid(True, axis="y", alpha=0.6)
        style.save_still(fig, f"holdout_{theme}", dpi=150); plt.close(fig)
    style.register({"holdout_light.webp": "Held-out rotation angles: which rows, the error, choosing the TV weight, light.", "holdout_dark.webp": "The same, dark."})


if __name__ == "__main__":
    main()
