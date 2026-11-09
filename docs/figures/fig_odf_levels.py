"""Figure: the bulk-ODF basis, coarse to fine. A thin slab of orientation space (Rodrigues vectors) at each level of the Al1050 fit:
points are orientations, colour their fitted weight. Refinement only adds orientations where the previous level found weight.

    python docs/figures/fig_odf_levels.py
"""
import numpy as np
import matplotlib.pyplot as plt

import style
from diffractom.odf_basis import symmetry_rotations, to_fundamental_zone

A = "/dtu-compute/msaca/claude_scratch/readme_media/al/"
SPACE = [4, 2, 1, 0.5]
Z0, DZ = -0.02, 0.012                    # the slab in r_z


def rod(q):
    q = q * np.sign(q[:, 3:4] + 1e-12)
    return q[:, :3] / q[:, 3:4]


def main():
    L = np.load(A + "odf_ck/levels.npz"); sym = symmetry_rotations("cubic")
    pts = []
    for l in range(4):
        q, w = L[f"q{l}"], L[f"w{l}"]
        r = rod(to_fundamental_zone(q, sym))
        keep = np.abs(r[:, 2] - Z0) < DZ * (1 + 1.2 * (3 - l))     # coarser levels: a thicker slab, so that their points show
        pts.append((r[keep, 0], r[keep, 1], w[keep] / w.max(), len(q)))
    b = np.load(A + "odf_basis_q.npy"); rb = rod(to_fundamental_zone(b, sym)); keep = np.abs(rb[:, 2] - Z0) < DZ
    pts_b = (rb[keep, 0], rb[keep, 1], len(b))
    sizes = [34, 12, 4.5, 1.3]
    lim = 0.44
    for theme in style.THEMES:
        t = style.use(theme, 15)
        fig = plt.figure(figsize=style.size(12.8, 4.6))
        cm = style.cmap(theme); W = 0.172; gap = 0.0155; x0 = 0.04
        for i in range(5):
            ax = fig.add_axes([x0 + i * (W + gap), 0.2, W, W * 12.8 / 4.6])
            ax.set_aspect("equal"); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(True); s.set_color(t["line"])
            if i == 0:
                ax.set_xlabel("Rodrigues $r_x$", fontsize=12, labelpad=3); ax.set_ylabel("Rodrigues $r_y$", fontsize=12, labelpad=3)
            if i < 4:
                x, y, w, K = pts[i]; o = np.argsort(w)
                ax.scatter(x[o], y[o], c=np.clip(w[o], 1e-4, 1) ** 0.45, s=sizes[i], cmap=cm, vmin=-0.03, vmax=0.85, edgecolors="none", rasterized=True)
                title = f"{SPACE[i]:g}° grid"; sub = f"{K:,} orientations".replace(",", " ")
            else:
                x, y, K = pts_b
                ax.scatter(x, y, s=1.6, color=t["brand"], edgecolors="none", rasterized=True)
                title = "the basis"; sub = f"{K:,} orientations".replace(",", " ")
                ax.text(0.5, -0.06, "0.5° points above 3 % of\nthe maximum, thinned to 0.4°", transform=ax.transAxes, ha="center", va="top", fontsize=11, color=t["muted"])
            ax.set_title(title, fontsize=16.5, color=t["fg"], pad=25, weight=500)
            ax.text(0.5, 1.03, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=13.5, color=t["muted"])
            if i < 4:
                fig.text(x0 + (i + 1) * (W + gap) - gap / 2, 0.2 + W * 12.8 / 4.6 / 2, "›", ha="center", va="center", fontsize=25, color=t["muted"])
        cax = fig.add_axes([x0 + 1 * (W + gap), 0.075, 2 * W + gap, 0.03]); cax.imshow(np.linspace(0, 1, 256)[None] ** 0.45, aspect="auto", cmap=cm, vmin=-0.03, vmax=0.85, extent=(0, 1, 0, 1))
        cax.set_yticks([]); cax.set_xticks([0, 1]); cax.set_xticklabels(["0", "max"], fontsize=11); cax.tick_params(length=2, pad=2)
        for s_ in cax.spines.values(): s_.set_visible(False)
        fig.text(x0 + 1 * (W + gap) - 0.008, 0.088, "fitted weight", ha="right", va="center", fontsize=12, color=t["muted"])
        style.save_still(fig, f"odf_levels_{theme}", dpi=170); plt.close(fig)
    style.register({"odf_levels_light.webp": "Coarse-to-fine bulk ODF of Al1050 in a slab of orientation space, light.", "odf_levels_dark.webp": "The same, dark."})


if __name__ == "__main__":
    main()
