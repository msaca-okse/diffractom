"""Figures: the Poisson likelihood against least squares at low counts (dataterm_*), and how fast the three Poisson
solvers get there (solvers_*). Simulated sample (10 degree mosaicity, indexed basis); runs.py solvers_noise,
ls_early, solvers_conv.

    python docs/figures/fig_dataterm.py
"""
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import style
from maps import misorientation

R = "/dtu-compute/msaca/claude_scratch/docs_fig/runs/"
LOW = "0.0843"                                  # the lowest counting level, shown in the maps


def error_map(name, gt, gv):
    m = np.load(R + name)["medoid"]
    return misorientation(gt, m, gv & np.isfinite(m[..., 0, 0]))


def main():
    nz = json.load(open(R + "solvers_noise.json")); cv = json.load(open(R + "solvers_conv.json")); le = json.load(open(R + "ls_early.json")); pe = json.load(open(R + "poisson_epochs.json"))
    gt = np.load(R + "bases_maps.npz")["gt"][::4, ::4]; gv = np.load(R + "bases_maps.npz")["gt_valid"][::4, ::4]
    levels = ["clean", "0.337", LOW]
    # least squares stopped at its best iteration count (by the ground truth), per level
    best_n = {lv: min((v["frac5"], int(k.split("/")[1])) for k, v in le.items() if k.split("/")[0] == lv) for lv in levels}
    n_low = best_n[LOW][1]
    maps = [("least squares", "400 iterations", error_map(f"medoid_noise_LS_{LOW}.npz", gt, gv), nz[f"{LOW}/LS"]["frac5"]),
            ("least squares", f"best stop: {n_low} iterations", error_map(f"medoid_lse_LSe_{LOW}_{n_low}.npz", gt, gv), best_n[LOW][0]),
            ("Poisson likelihood", "SPDHG, 50 epochs", error_map(f"medoid_noise_P_{LOW}.npz", gt, gv), nz[f"{LOW}/Poisson"]["frac5"])]
    for theme in style.THEMES:
        t = style.use(theme, 14)
        # ------------------------------------------------------------------ data term
        fig = plt.figure(figsize=style.size(12.8, 8.8))
        a = fig.add_axes([0.065, 0.6, 0.25, 0.31]); bi = fig.add_axes([0.405, 0.6, 0.25, 0.31]); ch = fig.add_axes([0.765, 0.6, 0.215, 0.31])
        xs = np.arange(3)
        rows = (("least squares, 400 iterations", t["c2"], "s", t["c2"], -0.13, [100 * nz[f"{lv}/LS"]["frac5"] for lv in levels], "-"),
                ("least squares, best stop", t["c2"], "s", t["bg"], 0.0, [100 * best_n[lv][0] for lv in levels], "--"),
                ("Poisson likelihood", t["c1"], "o", t["c1"], 0.13, [100 * nz[f"{lv}/Poisson"]["frac5"] for lv in levels], "-"))
        for lab, col, mk, mfc, dx, ys, ls in rows:
            a.plot(xs + dx, ys, ls + mk, color=col, ms=8, mfc=mfc, mec=col if mfc == t["bg"] else t["bg"], mew=1.6, label=lab, zorder=3)
        a.legend(loc="upper left", fontsize=12, handlelength=2.2, borderaxespad=0.3)
        a.set_xticks(xs); a.set_xticklabels(["no noise", f"{nz['0.337/photons']:.1f}", f"{nz[LOW + '/photons']:.1f}"])
        a.set_xlim(-0.4, 2.4)
        a.set_xlabel("photons per non-empty data point (median)"); a.set_ylabel("voxels more than 5° off (%)"); a.set_ylim(0, 40); a.grid(True, axis="y", alpha=0.6)
        a.set_title("Accuracy at three counting levels", loc="left", fontsize=14, color=t["fg"], pad=8)
        # accuracy and held-out error against iterations, 1.1 photons, both fitted on the same 80 % of the angles
        ln = np.array([25, 50, 100, 200, 400]); lf = np.array([100 * le[f"{LOW}/{n}"]["frac5"] for n in ln]); lr = np.array([le[f"{LOW}/{n}"]["heldout_rss"] for n in ln])
        pn = np.array([10, 25, 50, 100, 200]); pf = np.array([100 * pe[f"{LOW}/{n}"]["frac5"] for n in pn]); pr = np.array([pe[f"{LOW}/{n}"]["heldout_dev"] for n in pn])
        bi.semilogx(ln, lf, "-s", color=t["c2"], ms=7, mec=t["bg"], mew=1.2, label="least squares")
        bi.semilogx(pn, pf, "-o", color=t["c1"], ms=7, mec=t["bg"], mew=1.2, label="Poisson likelihood")
        k = int(np.argmin(lf)); bi.plot(ln[k], lf[k], "s", ms=13, mfc="none", mec=t["c2"], mew=1.8)
        bi.annotate("best by the\nground truth", (ln[k], lf[k]), xytext=(15, 14), color=t["fg"], fontsize=12, ha="center", arrowprops=dict(arrowstyle="-", color=t["muted"], lw=1))
        bi.annotate("lowest held-out error", (ln[-1], lf[-1]), xytext=(ln[-1] * 0.85, 36), color=t["fg"], fontsize=12, ha="right", va="center", arrowprops=dict(arrowstyle="-", color=t["muted"], lw=1))
        bi.text(150, 24, "least squares", color=t["c2"], fontsize=12.5, ha="right", va="center", weight=500)
        bi.text(60, 3.0, "Poisson likelihood", color=t["c1"], fontsize=12.5, ha="center", va="top", weight=500)
        bi.set(xlabel="iterations (Poisson: epochs)", ylabel="voxels more than 5° off (%)", ylim=(0, 40), xlim=(7, 560))
        bi.grid(True, axis="y", alpha=0.6)
        bi.set_title(f"Accuracy during the fit, {nz[LOW + '/photons']:.1f} photons", loc="left", fontsize=14, color=t["fg"], pad=8)
        ch.semilogx(ln, 100 * lr / lr[0], "-s", color=t["c2"], ms=7, mec=t["bg"], mew=1.2)
        ch.semilogx(pn, 100 * pr / pr[0], "-o", color=t["c1"], ms=7, mec=t["bg"], mew=1.2)
        ch.set(xlabel="iterations (Poisson: epochs)", ylabel="held-out misfit (%)", xlim=(7, 560), ylim=(84, 101))
        ch.text(150, 95.9, "least squares", color=t["c2"], fontsize=12.5, ha="center", va="top", weight=500)
        ch.text(pn[2] * 0.85, 100 * pr[2] / pr[0] - 0.8, "Poisson", color=t["c1"], fontsize=12.5, ha="right", va="top", weight=500)
        ch.grid(True, axis="y", alpha=0.6)
        ch.set_title("Held-out error keeps falling", loc="left", fontsize=14, color=t["fg"], pad=8)
        mis_cm = LinearSegmentedColormap.from_list("m", ["#e9eef6", "#7a9cc6", "#3b4f8a", "#1b1340"] if theme == "light" else ["#1b2a44", "#3f6aa8", "#9fbde6", "#f2f6ff"])
        x0, wd, gap = 0.065, 0.2, 0.035
        hh = wd * 12.8 / 8.8
        for i, (t1, t2, m, f5) in enumerate(maps):
            ax = fig.add_axes([x0 + i * (wd + gap), 0.075, wd, hh])
            img = mis_cm(np.clip(m / 5.0, 0, 1)); img[~np.isfinite(m), 3] = 0
            ax.imshow(img, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(True); s.set_color(t["line"])
            ax.set_title(f"{t1}\n{t2}", fontsize=13, color=t["fg"], pad=5, linespacing=1.25)
            ax.text(0.5, -0.025, f"{100 * f5:.0f} % more than 5° off", transform=ax.transAxes, ha="center", va="top", fontsize=11.5, color=t["muted"])
        fig.text(x0, 0.445, f"Error maps at {nz[LOW + '/photons']:.1f} photons per non-empty data point", fontsize=15, color=t["fg"], weight=500)
        cax = fig.add_axes([0.785, 0.25, 0.19, 0.016])
        cax.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=mis_cm, extent=(0, 5, 0, 1))
        cax.set_yticks([]); cax.set_xticks([0, 1, 2, 3, 4, 5]); cax.set_xticklabels(["0°", "1", "2", "3", "4", "≥ 5°"], fontsize=11); cax.tick_params(length=2, pad=2)
        cax.set_title("misorientation to the ground truth", fontsize=11.5, color=t["muted"], pad=4, fontweight="normal")
        for s_ in cax.spines.values(): s_.set_visible(False)
        style.save_still(fig, f"dataterm_{theme}", dpi=150); plt.close(fig)
        # ------------------------------------------------------------------ solver speed
        fig = plt.figure(figsize=style.size(7.2, 4.4))
        dax = fig.add_axes([0.14, 0.17, 0.82, 0.68])
        for name, lab, col, mk in (("SPDHG (8 subsets)", "SPDHGPoisson, 8 subsets", t["c1"], "o"), ("PDHG", "PDHGPoisson", t["c3"], "^"), ("FISTA, Poisson", "FISTAPoisson", t["c4"], "s")):
            cu = cv[name]["curve"]; e = np.array(sorted(map(int, cu))); y = np.array([cu[str(k)] for k in e])
            dax.semilogx(e, y, "-" + mk, color=col, ms=7, mec=t["bg"], mew=1, label=lab)
        dax.set_xlabel("iterations (SPDHG: epochs)"); dax.set_ylabel("held-out deviance per data point"); dax.grid(True, axis="y", alpha=0.6)
        dax.legend(loc="upper right", fontsize=12, handlelength=1.6); dax.set_ylim(0.0145, 0.052)
        dax.set_title(f"Poisson solvers at {cv['median_photons']:.1f} photons per data point", loc="left", fontsize=14, color=t["fg"], pad=8)
        style.save_still(fig, f"solvers_{theme}", dpi=150); plt.close(fig)
    style.register({"dataterm_light.webp": "Poisson against least squares at low counts, with error maps, light.", "dataterm_dark.webp": "The same, dark.",
                    "solvers_light.webp": "Held-out deviance against iterations for the three Poisson solvers, light.", "solvers_dark.webp": "The same, dark."})


if __name__ == "__main__":
    main()
