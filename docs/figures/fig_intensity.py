"""Animation: how the predicted ring intensities are built up from physical factors, compared at the end with the rings of a
simulated data set. Numbers from diffractom's Material / IntensityModel.

    python docs/figures/fig_intensity.py
"""
import json

import numpy as np
import matplotlib.pyplot as plt

import style
from diffractom import Material

CIF = "/dtu-compute/msaca/textom_simulations/textom/data/samples/AL.cif"
MEASURED = "/dtu-compute/msaca/claude_scratch/structure_factors/sims/domains_mosaicity_10p0deg.json"
WL = 0.2479
RINGS = [[(1, 1, 1)], [(2, 0, 0)], [(2, 2, 0)], [(3, 1, 1)], [(2, 2, 2)], [(4, 0, 0)], [(3, 3, 1)], [(4, 2, 0)], [(4, 2, 2)],
         [(3, 3, 3), (5, 1, 1)], [(4, 4, 0)], [(5, 3, 1)], [(6, 0, 0), (4, 4, 2)], [(6, 2, 0)], [(5, 3, 3)], [(6, 2, 2)]]


def factors():
    hkl = np.array([h for r in RINGS for h in r])
    m = Material.from_cif(CIF, wavelength_A=WL, hkl_list=hkl)
    m.anomalous = {"Al": (-1.0, 0.0)}           # the form-factor table of the simulator
    m.compute_reflections(q_max=np.inf, wavelength_A=WL, hkl_list=hkl)
    r = m.reflections
    key = {tuple(sorted(map(abs, h))): i for i, h in enumerate(r["hkl"])}
    idx = [[key[tuple(sorted(h))] for h in ring] for ring in RINGS]
    tt = np.array([r["two_theta"][i[0]] for i in idx])
    mult = np.array([r["multiplicity"][i].sum() for i in idx], float)
    return m, r, idx, tt, mult


def main():
    m, r, idx, tt, mult = factors()
    th = tt / 2
    hkl_rep = np.array([RINGS[i][0] for i in range(len(RINGS))])
    sf = np.array([(r["multiplicity"][i] * r["sf_squared"][i]).sum() for i in idx], float)      # m |F|^2, with the Debye-Waller factor
    nodw = []
    for ring, i in zip(RINGS, idx):
        f2 = np.abs(m.structure_factors(np.array(ring, float), debye_waller=False)) ** 2
        nodw.append((r["multiplicity"][i] * f2).sum())
    nodw = np.array(nodw, float)
    final = sf / np.sin(th) ** 2
    g = np.array(json.load(open(MEASURED))["g_raw"])
    meas = g / g[0]
    meas = meas * np.exp(np.mean(np.log((final / final[0]) / meas)))       # one global scale, no per-ring fitting
    print("agreement rms (log)", np.sqrt(np.mean(np.log(final / final[0] / meas) ** 2)), "DW 622", sf[-1] / nodw[-1])
    steps = [
        ("Equal rings", "Ring strength = the total intensity of a ring. Divided by its own total (ring-normalised), every ring is equally strong.", np.ones_like(tt)),
        ("× multiplicity", "Rings with more symmetry-equivalent planes have more crystals in a diffracting orientation.", mult),
        ("× structure factor |F|²", "How strongly the atoms of the unit cell scatter into this reflection; it falls with the scattering angle.", nodw),
        ("× Debye-Waller factor", "Thermal motion of the atoms weakens the outer rings further.", sf),
        ("× Lorentz factor 1/sin θ", "Rotation scan: time in the diffraction condition (1/sin 2θ), times the cos θ of the operator's pole figures.", sf / np.sin(th)),
        ("× data reduction 1/sin θ", "pyFAI averages the pixels of each (q, η) bin, and a bin of an outer ring covers more pixels (roughly in proportion to sin θ).", final),
    ]
    labels = ["/".join("".join(map(str, h)) for h in ring) for ring in RINGS]
    x = np.degrees(tt)
    for theme in style.THEMES:
        t = style.use(theme, 16)
        vals = [s[2] / s[2][0] for s in steps]
        ymin, ymax = min(v.min() for v in vals + [meas]) * 0.55, max(v.max() for v in vals + [meas]) * 14
        fr = []
        def render(cur, y, show_meas, sub, ghost=None):
            fig = plt.figure(figsize=(12.8, 6.4))
            ax = fig.add_axes([0.085, 0.30, 0.60, 0.53] if show_meas > 0 else [0.085, 0.14, 0.60, 0.69])
            ax.set_yscale("log"); ax.set_ylim(ymin, ymax); ax.set_xlim(x.min() - 1.2, x.max() + 1.2)
            ax.grid(True, axis="y", which="major", alpha=0.7); ax.set_axisbelow(True)
            if ghost is not None:
                ax.plot(x, ghost, "o", ms=7, mfc=t["line"], mec="none", zorder=2, label="before this factor")
            if show_meas <= 0:
                ax.legend(loc="lower left", frameon=False, handlelength=1.2)
            ax.plot(x, y, "o", ms=10, mfc=t["accent"], mec=t["bg"], mew=1.5, label="predicted", zorder=3)
            if show_meas > 0:
                ax.plot(x, meas, "o", ms=17, mfc="none", mec=t["brand"], mew=2.2, alpha=show_meas, zorder=4, label="measured (simulated data)")
                ax.legend(loc="lower left", frameon=False, handlelength=1.2)
                b = fig.add_axes([0.085, 0.13, 0.60, 0.13]); b.axhline(1, color=t["muted"], lw=1)
                b.plot(x, meas / y, "o", ms=8, mfc="none", mec=t["brand"], mew=1.8, alpha=show_meas)
                b.set_xlim(x.min() - 1.2, x.max() + 1.2); b.set_ylim(0.85, 1.15); b.set_yticks([0.9, 1.0, 1.1]); b.set_ylabel("measured\n/ predicted", fontsize=13)
                b.set_xlabel("scattering angle 2θ (deg)"); ax.set_xticklabels([])
            else:
                ax.set_xlabel("scattering angle 2θ (deg)")
            for j, (xi, l) in enumerate(zip(x, labels)):
                ax.annotate(l, (xi, ymax / (1.25 if j % 2 == 0 else 3.4)), rotation=0, ha="center", va="top", fontsize=11.5, color=t["muted"])
            ax.set_ylabel("ring strength (first ring = 1)")
            fig.text(0.04, 0.925, "Why the diffraction rings have different strengths", fontsize=21, weight=500, color=t["fg"])
            fig.text(0.04, 0.865, sub, fontsize=15, color=t["muted"])
            yy = 0.755; names = [s_[0] for s_ in steps] + ["compared with data"]
            for i, n in enumerate(names):
                active = i == cur
                done = i < cur
                col = t["fg"] if active else (t["muted"] if done else t["line"])
                fig.text(0.725, yy, n, fontsize=16, color=col, weight=500 if active else 400)
                if active:
                    fig.add_artist(plt.Rectangle((0.71, yy - 0.012), 0.006, 0.05, transform=fig.transFigure, fc=t["accent"], ec="none"))
                yy -= 0.082
            arr = style.fig_to_rgb(fig); plt.close(fig)
            return arr
        y = vals[0]
        for _ in range(22): fr.append(render(0, y, 0, steps[0][1]))
        for k in range(1, len(steps)):
            for i in range(16):
                e = style.ease(i / 15)
                ynow = np.exp((1 - e) * np.log(vals[k - 1]) + e * np.log(vals[k]))
                fr.append(render(k, ynow, 0, steps[k][1], vals[k - 1]))
            for _ in range(26): fr.append(render(k, vals[k], 0, steps[k][1], vals[k - 1]))
        S = "Strength = c · m |F|² e^(−2B s²) / sin² θ. Circles: rings in simulated data; one overall scale c, nothing fitted per ring."
        for i in range(14): fr.append(render(len(steps), vals[-1], style.ease(i / 13), S))
        for _ in range(16): fr.append(render(len(steps), vals[-1], 1, S))
        name = f"ring_factors_{theme}"
        style.save_anim(fr, name, fps=12.5, quality=82, hold_last=50)
        print(name, len(fr), flush=True)
    style.register({"ring_factors_light.webp": "Ring intensities built from physical factors, light.", "ring_factors_dark.webp": "The same, dark.",
                    "ring_factors_light.poster.webp": "Last frame.", "ring_factors_dark.poster.webp": "Last frame."})


if __name__ == "__main__":
    main()
