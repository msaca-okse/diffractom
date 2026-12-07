"""Figure: from one detector frame to the data of diffractom, with pyFAI (docs: Preparing your data). One measured
Al1050 rotation bin (20 frames summed) (DanMAX, Pilatus 2M) -> integrate2d (eta x q) -> the sum over each ring's q range (eta x ring) and the
gain of every segment. Same settings as examples/al1050_odf_basis/integrate.py.

    python docs/figures/fig_pyfai.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pyFAI
from matplotlib.colors import LogNorm
from scipy.ndimage import maximum_filter

import style

R = "/dtu-compute/msaca/claude_scratch/docs_fig/runs/"
EX = Path(__file__).resolve().parents[2] / "examples" / "al1050_odf_basis"
INTEGRATION = ("/dtu/3d-imaging-center/projects/2025_QIM_BlackBeauty/raw_data_extern/2025_Danmax_Al1050/process/"
               "scan-0048-0058_integrated_polcorr.json")


def compute():
    js = json.load(open(INTEGRATION))
    q_rings = np.array([r["q_nm"] for r in js["rings"]["selected"]])
    w = js["rings"]["q_width_nm"]
    ring_ranges = [(q - w / 2, q + w / 2) for q in q_rings]
    q_range = tuple(js["integration"]["radial_range_nm"])
    npt_rad = js["integration"]["npt_rad"]
    frame = np.load(R + "al1050_frame.npz")["sum20"].astype(np.float32)   # 20 frames, central translation
    ai = pyFAI.load(str(EX / "LaB6_34p798keV_244p89mm.poni"))
    mask = np.load(EX / "detector_mask.npz")["mask"]
    res = ai.integrate2d(frame, npt_rad, 360, unit="q_nm^-1", radial_range=q_range, azimuth_range=(-180, 180),
                         mask=mask, polarization_factor=1.0, method=("no", "csr", "cython"))
    in_ring = np.stack([(res.radial >= lo) & (res.radial < hi) for lo, hi in ring_ranges], axis=1).astype(np.float32)
    values = res.intensity @ in_ring
    norm = res.sum_normalization
    gain = np.where(norm > 0, 1 / np.where(norm > 0, norm, 1), 0) @ in_ring / in_ring.sum(axis=0)
    covered = ((res.count > 0).astype(np.float32) @ in_ring) == in_ring.sum(axis=0)
    q_pix = ai.qArray(frame.shape)          # nm^-1
    chi_pix = ai.center_array(frame.shape, unit="chi_deg")
    return dict(frame=frame, mask=mask.astype(bool) | (frame < 0), res=res, ring_ranges=ring_ranges,
                values=values, gain=gain, covered=covered, q_pix=q_pix, chi_pix=chi_pix, center=(ai.getFit2D()["centerX"], ai.getFit2D()["centerY"]))


def main():
    d = compute()
    res, cov = d["res"], d["covered"]
    n_rings = len(d["ring_ranges"])
    for theme in style.THEMES:
        t = style.use(theme, 18)
        cm = style.cmap(theme)
        cm.set_bad(t["bg"])
        fig = plt.figure(figsize=style.size(12.8, 5.2))
        B, H = 0.16, 0.68

        def bar(x, im, label, ticks=None):
            cax = fig.add_axes([x, B, 0.007, H])
            cb = fig.colorbar(im, cax=cax)
            if ticks is not None:
                cb.set_ticks(ticks); cb.set_ticklabels([f"{v:g}" for v in ticks])
            cb.ax.tick_params(labelsize=14, length=2)
            cb.ax.minorticks_off()
            cb.set_label(label, fontsize=15)
            cb.outline.set_visible(False)

        # (a) the detector: 20 frames summed, log scale; spots widened for display; ring q ranges outlined
        a = fig.add_axes([0.0, B, 0.21, H])
        img = maximum_filter(np.clip(d["frame"], 0, None), 5).astype(np.float32)
        img = np.ma.masked_where(d["mask"] | (img <= 0), img)
        norm_c = LogNorm(1, 3000)
        a.imshow(img, cmap=cm, norm=norm_c, interpolation="antialiased")
        for lo, hi in d["ring_ranges"]:
            a.contour(d["q_pix"], levels=[lo, hi], colors=[t["accent"]], linewidths=0.35, alpha=0.55)
        cx, cy = d["center"]
        for chi, lab, off in ((0, "η = 0°", (0, -110)), (90, "η = 90°", (-170, 40))):
            sel = (np.abs(d["chi_pix"] - chi) < 0.3) & (np.abs(d["q_pix"] - 24) < 0.3)
            yy, xx = np.nonzero(sel)
            px, py = xx.mean(), yy.mean()
            a.annotate("", xy=(px, py), xytext=(cx, cy), arrowprops=dict(arrowstyle="-|>", color=t["fg"], lw=1.4))
            a.text(px + off[0], py + off[1], lab, color=t["fg"], fontsize=15, ha="center", va="center")
        a.set_axis_off()
        a.set_title("detector (20 frames)", fontsize=17, pad=8)
        # (b) integrate2d: eta x q, the ring q ranges shaded
        b = fig.add_axes([0.30, B, 0.19, H])
        cake = np.ma.masked_where((res.count == 0) | (res.intensity <= 0), res.intensity)
        im = b.imshow(cake, cmap=cm, norm=LogNorm(1, 3000), aspect="auto", interpolation="nearest",
                      extent=[res.radial[0], res.radial[-1], 180, -180])
        for lo, hi in d["ring_ranges"]:
            b.axvspan(lo, hi, color=t["accent"], alpha=0.13, lw=0)
        b.set_xlabel("q (nm⁻¹)")
        b.set_ylabel("η (deg)", labelpad=2)
        b.set_yticks([-180, -90, 0, 90, 180])
        b.set_title("integrate2d: η × q", fontsize=17, pad=8)
        bar(0.497, im, "counts per pixel", [1, 10, 100, 1000])
        # (c) the data of this bin: eta x ring; segments not fully on the detector blank
        c = fig.add_axes([0.605, B, 0.1, H])
        v = np.ma.masked_where(~cov | (d["values"] <= 0), d["values"])
        im = c.imshow(v, cmap=cm, norm=LogNorm(3, 30000), aspect="auto", interpolation="nearest",
                      extent=[-0.5, n_rings - 0.5, 180, -180])
        c.set_xlabel("ring")
        c.set_yticks([-180, -90, 0, 90, 180]); c.set_yticklabels([])
        c.set_xticks([0, 5, 10])
        c.set_title("data: η × ring", fontsize=17, pad=8)
        bar(0.712, im, "data units", [10, 100, 1000, 10000])
        # (d) the gain of every segment
        g = fig.add_axes([0.805, B, 0.1, H])
        gm = np.ma.masked_where(~cov, d["gain"])
        im = g.imshow(gm, cmap="viridis", norm=LogNorm(0.05, 0.5), aspect="auto", interpolation="nearest",
                      extent=[-0.5, n_rings - 0.5, 180, -180])
        g.set_xlabel("ring")
        g.set_yticks([-180, -90, 0, 90, 180]); g.set_yticklabels([])
        g.set_xticks([0, 5, 10])
        g.set_title("gain: η × ring", fontsize=17, pad=8)
        bar(0.912, im, "data units per photon", [0.05, 0.1, 0.2, 0.5])
        style.save_still(fig, f"pyfai_steps_{theme}")
        plt.close(fig)
    style.register({"pyfai_steps_light.webp": "One Al1050 rotation bin (20 frames) through pyFAI: detector, eta x q, "
                                              "data eta x ring, gain (Preparing your data), light.",
                    "pyfai_steps_dark.webp": "The same, dark."})
    g = d["gain"]
    print("covered share", cov.mean(), "gain median per ring", np.round(np.nanmedian(np.where(cov, g, np.nan), 0), 3))


if __name__ == "__main__":
    main()
