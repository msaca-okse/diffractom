"""Gallery images: the published reconstructions of the two simulated samples next to their ground truth (orientation maps,
IPF colours). The Al1050 image is the README figure (media al1050_*.webp).

    python docs/figures/fig_gallery.py
"""
import json
import sys

import numpy as np
import matplotlib.pyplot as plt

import style

sys.path.insert(0, "/dtu-compute/msaca/adaptive_basis_simulations")
from simtools import figures, stability  # noqa: E402

SIMS = "/dtu-compute/msaca/adaptive_basis_simulations/processed/"
CACHE = "/dtu-compute/msaca/claude_scratch/docs_fig/runs/"


def main():
    stats = {}
    for smp, name in (("domains_mosaicity_1p0deg", "sim1"), ("domains_mosaicity_10p0deg", "sim10")):
        gd = stability.display_grid(smp, 4)
        ori, valid = stability.medoid_map(SIMS + f"{smp}/reconstruction_adaptive.h5", gd, CACHE + f"medoid_gallery_{smp}.npz")
        mm = figures.misorientation_map(gd["gt"], ori, valid)
        stats[name] = dict(median=float(np.nanmedian(mm)), frac5=float(np.nanmean(mm[valid] > 5)))
        a, b = stability.ipf_image(gd["gt"], gd["gt_valid"]), stability.ipf_image(ori, valid)
        for theme in style.THEMES:
            t = style.use(theme, 14)
            fig = plt.figure(figsize=(8.0, 4.25))
            for i, (img, title) in enumerate(((a, "ground truth"), (b, "reconstruction"))):
                ax = fig.add_axes([0.02 + i * 0.49, 0.03, 0.47, 0.47 * 8.0 / 4.25])
                ax.imshow(img, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values(): s.set_visible(False)
                ax.set_title(title, fontsize=15, color=t["fg"], pad=6)
            style.save_still(fig, f"gallery_{name}_{theme}", dpi=150); plt.close(fig)
        print(name, stats[name], flush=True)
    json.dump(stats, open(CACHE + "gallery.json", "w"), indent=1)
    style.register({f"gallery_{n}_{t}.webp": f"Gallery: simulated sample {n}, ground truth and reconstruction, {t}." for n in ("sim1", "sim10") for t in style.THEMES})


if __name__ == "__main__":
    main()
