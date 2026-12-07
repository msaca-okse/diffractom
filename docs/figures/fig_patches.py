"""Animation for the local basis: a patch of the coefficient image and the strip of the detector it projects to.
Synthetic grains; patch and strip as LocalSupport / LocalSinglePhaseForwardOperator define them.

    python docs/figures/fig_patches.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.ndimage import binary_dilation

import style

N, MY = 81, 115
NOM = 100                                   # rotation steps shown in the sweep (0-180 deg)
cx = (N - 1) / 2


def phantom():
    rng = np.random.default_rng(11)
    seeds = rng.uniform(4, N - 4, (16, 2))
    yy, xx = np.mgrid[:N, :N]
    lab = np.argmin([(yy - s[0]) ** 2 + (xx - s[1]) ** 2 for s in seeds], axis=0)
    disc = (yy - cx) ** 2 + (xx - cx) ** 2 <= (cx + 0.5) ** 2
    return lab, disc


def main():
    lab, disc = phantom()
    sizes = [((lab == k) & disc).sum() for k in range(16)]
    k0 = int(np.argsort(sizes)[9])                     # a middle-sized grain
    grain = (lab == k0) & disc
    support = binary_dilation(grain, iterations=2) & disc
    ys, xs = np.nonzero(support)
    y0, x0, h, w = ys.min(), xs.min(), ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    # geometry of the projector
    om = (np.arange(NOM) + 0.5) * np.pi / NOM
    X, Y = np.sin(om), -np.cos(om)
    T0 = (MY - 1) / 2 - X * cx - Y * cx
    ta, tb = np.outer([x0], X)[0], np.outer([x0 + w - 1], X)[0]
    ua, ub = np.outer([y0], Y)[0], np.outer([y0 + h - 1], Y)[0]
    tmin = np.minimum(ta, tb) + np.minimum(ua, ub) + T0
    tmax = np.maximum(ta, tb) + np.maximum(ua, ub) + T0
    off = np.floor(tmin - 1) - 1
    last = np.floor(tmax + 1) + 3
    W = int((last - off + 1).max())                     # the same width at every angle, as the operator stores it
    sino = np.zeros((MY, NOM))
    gy, gx = np.nonzero(grain)
    for a in range(NOM):
        t = gx * X[a] + gy * Y[a] + T0[a]
        i = np.floor(t).astype(int); f = t - i
        for ii, ww in ((i, 1 - f), (i + 1, f)):
            ok = (ii >= 0) & (ii < MY)
            np.add.at(sino[:, a], ii[ok], ww[ok])
    sino /= sino.max()
    n_global, n_patch, n_pairs = N * N, h * w, support.sum()
    frames_all = {}
    for theme in style.THEMES:
        t = style.use(theme, 16)
        cm = style.cmap(theme)
        grey = np.full((N, N, 3), 0.0)
        bgc = np.array(plt.matplotlib.colors.to_rgb(t["bg"]))
        fgc = np.array(plt.matplotlib.colors.to_rgb(t["muted"]))
        brand = np.array(plt.matplotlib.colors.to_rgb(t["brand"]))
        base = np.zeros((N, N))
        rng = np.random.default_rng(3); tone = 0.10 + 0.20 * rng.random(16)
        for k in range(16):
            base[lab == k] = tone[k]
        def img_rgb(show_support):
            """the grain; with show_support also the voxels grown around it (the free coefficients of the local basis)"""
            a = base[..., None] * disc[..., None]
            im = bgc * (1 - a) + fgc * a
            if show_support:
                im = np.where(support[..., None], bgc * 0.45 + brand * 0.55, im)
            im = np.where(grain[..., None], brand, im)
            return im
        mix = plt.matplotlib.colors.to_hex(bgc * 0.45 + brand * 0.55); grey_c = plt.matplotlib.colors.to_hex(bgc * 0.8 + fgc * 0.2)
        def render(phase_title, sub, glob_alpha, patch_alpha, a_now, sweep_done, counts, legend=True, rays=False):
            fig = plt.figure(figsize=(12.8, 6.4))
            axI = fig.add_axes([0.075, 0.25, 0.335, 0.54]); axS = fig.add_axes([0.525, 0.25, 0.445, 0.54])
            fig.text(0.04, 0.94, phase_title, fontsize=21, weight=500, color=t["fg"])
            fig.text(0.04, 0.89, sub, fontsize=15, color=t["muted"])
            axI.imshow(img_rgb(patch_alpha > 0.5), interpolation="nearest", extent=(-0.5, N - 0.5, N - 0.5, -0.5))
            if glob_alpha > 0:
                axI.add_patch(Rectangle((-0.5, -0.5), N, N, fc=t["accent"], ec=t["accent"], lw=2.5, alpha=0.20 * glob_alpha))
                axI.add_patch(Rectangle((-0.5, -0.5), N, N, fc="none", ec=t["accent"], lw=2.5, alpha=glob_alpha))
            if patch_alpha > 0:
                axI.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), w, h, fc="none", ec=t["accent"], lw=2.6, alpha=patch_alpha))
                axI.text(x0 + w + 1.5, y0 + h / 2, "patch", color=t["accent"], ha="left", va="center", fontsize=15, alpha=patch_alpha, weight=500, bbox=dict(fc=t["bg"], ec="none", pad=1.5, alpha=0.85), zorder=6)
            axI.set(xlim=(-0.5, N - 0.5), ylim=(N - 0.5, -0.5), xticks=[0, 80], yticks=[0, 80], xlabel="column ix", ylabel="row iy")
            for s in axI.spines.values(): s.set_visible(True)
            axS.set_facecolor(t["bg"])
            axS.add_patch(Rectangle((0, -0.5), 180, MY, fc=t["soft"], ec="none", alpha=0.75 if glob_alpha > 0 else 0.28, zorder=0))
            om_d = np.rad2deg(om)
            if glob_alpha > 0:
                axS.add_patch(Rectangle((0, -0.5), 180, MY, fc=t["accent"], ec=t["accent"], lw=2.5, alpha=0.18 * glob_alpha, zorder=1))
            if glob_alpha > 0.5:
                c = cm(np.clip(sino, 0, 1) ** 0.7); rgb = c.copy(); rgb[..., 3] = (sino > 0.01) * 1.0
                axS.imshow(rgb, aspect="auto", interpolation="nearest", extent=(0, 180, MY - 0.5, -0.5), origin="upper", zorder=2)
            if sweep_done >= 0:
                n = sweep_done + 1
                # the strip of the patch, and inside it the projection of the voxels
                disp = np.ma.masked_where(np.ones_like(sino, bool), sino).copy()
                vis = np.zeros_like(sino, bool)
                for a in range(n):
                    vis[int(max(off[a], 0)):int(min(off[a] + W, MY)), a] = True
                rgb = np.ones(sino.shape + (4,)); rgb[..., 3] = 0
                strip_col = np.array(plt.matplotlib.colors.to_rgb(t["accent"]))
                rgb[vis] = np.r_[strip_col, 0.28]
                on = vis & (sino > 0.01)
                c = cm(np.clip(sino, 0, 1) ** 0.7)
                rgb[on] = np.c_[c[on][:, :3], np.ones(on.sum())]
                axS.imshow(rgb, aspect="auto", interpolation="nearest", extent=(0, 180, MY - 0.5, -0.5), origin="upper", zorder=2)
                axS.plot(om_d[:n], off[:n], color=t["accent"], lw=1.4, zorder=3); axS.plot(om_d[:n], off[:n] + W, color=t["accent"], lw=1.4, zorder=3)
                axS.axvline(om_d[a_now], color=t["fg"], lw=1.2, zorder=4)
                if sweep_done > 20:
                    a0 = 14
                    axS.annotate("", (om_d[a0], off[a0]), (om_d[a0], off[a0] + W), arrowprops=dict(arrowstyle="<->", color=t["fg"], lw=1.4), zorder=6)
                    axS.text(om_d[a0], off[a0] - 3, f"{W} bins", color=t["fg"], fontsize=13, ha="center", va="top", zorder=6, bbox=dict(fc=t["bg"], ec="none", pad=1.5, alpha=0.85))
                if sweep_done > 45:
                    i = 40
                    axS.annotate(f"stored strip, {W} bins wide\n(cut where it runs off the detector)", (om_d[i], off[i] + W), (om_d[i] + 6, off[i] + W + 24), color=t["accent"], fontsize=14,
                                 arrowprops=dict(arrowstyle="-", color=t["accent"], lw=1), zorder=5, bbox=dict(fc=t["bg"], ec="none", pad=1.5, alpha=0.9))
            axS.set(xlim=(0, 180), ylim=(-0.5, MY - 0.5), xticks=[0, 45, 90, 135, 180], yticks=[0, 57, 114], xlabel="rotation angle ω (deg)", ylabel="translation index y")
            for s in axS.spines.values(): s.set_visible(True)
            axI.set_title("where this orientation has coefficients", fontsize=15.5, color=t["fg"], loc="left", pad=8)
            axS.set_title("its projection S(ω, y), before the pole-figure factor", fontsize=15.5, color=t["fg"], loc="left", pad=8)
            if a_now >= 0:
                a = a_now; dirx, diry = np.cos(om[a]), np.sin(om[a])
                ends = []
                for tt in (tmin[a], tmax[a]):
                    c0 = tt - (MY - 1) / 2
                    px, py = cx + np.sin(om[a]) * c0, cx - np.cos(om[a]) * c0
                    axI.plot([px - dirx * 200, px + dirx * 200], [py - diry * 200, py + diry * 200], color=t["accent"], lw=1.8)
                for tt in (max(off[a], 0) - 0.5, min(off[a] + W, MY) - 0.5):       # the stored strip, as rays through the slice
                    c0 = tt - (MY - 1) / 2
                    px, py = cx + np.sin(om[a]) * c0, cx - np.cos(om[a]) * c0
                    ends.append(((px - dirx * 200, py - diry * 200), (px + dirx * 200, py + diry * 200)))
                # the beam direction in the image: -(cos a, sin a) in (ix, iy)
                axI.annotate("", (72 - 6 * dirx, 72 - 6 * diry), (72 + 6 * dirx, 72 + 6 * diry), arrowprops=dict(arrowstyle="-|>", color=t["fg"], lw=1.6), zorder=7)
                axI.text(64.5, 72, "beam", color=t["fg"], fontsize=12, ha="right", va="center", zorder=7)
                from matplotlib.patches import Polygon
                axI.add_patch(Polygon([ends[0][0], ends[0][1], ends[1][1], ends[1][0]], closed=True, fc=t["accent"], ec="none", alpha=0.16, zorder=3))
                axI.set(xlim=(-0.5, N - 0.5), ylim=(N - 0.5, -0.5))
            fig.text(0.075, 0.03, counts[0], fontsize=14, color=t["fg"]); fig.text(0.525, 0.03, counts[1], fontsize=14, color=t["fg"])
            if legend:
                from matplotlib.patches import Rectangle as Rt
                items = ((0.075, t["brand"], "the grain"), (0.165, mix, "grown by 2 voxels"), (0.300, grey_c, "other grains")) if patch_alpha > 0.5 else \
                        ((0.075, t["brand"], "the grain"), (0.165, grey_c, "other grains"))
                for xx, col_, lab_ in items:
                    fig.add_artist(Rt((xx, 0.098), 0.012, 0.024, transform=fig.transFigure, fc=col_, ec=t["line"], lw=0.6))
                    fig.text(xx + 0.017, 0.11, lab_, color=t["muted"], fontsize=13, va="center")
                if glob_alpha > 0.5:
                    fig.text(0.075, 0.07, "blue: where this orientation has coefficients (everywhere)", color=t["accent"], fontsize=13, va="center")
                    fig.text(0.525, 0.11, "colour: projection of the grain · blue: stored (every translation)", color=t["muted"], fontsize=13, va="center")
                else:
                    fig.text(0.525, 0.11, "colour: projection of the grain · light blue: stored strip · line: current ω", color=t["muted"], fontsize=13, va="center")
            if rays:
                fig.text(0.075, 0.07, "lines: outermost rays through the patch · band: the stored strip of rays", color=t["accent"], fontsize=13, va="center")
            arr = style.fig_to_rgb(fig); plt.close(fig)
            return arr
        fr = []
        c_glob = (f"coefficients of this orientation: {n_global}", f"translation positions per angle: {MY}")
        c_loc = (f"stored: {n_patch} coefficients ({100 * n_patch / n_global:.0f} % of {n_global}), {n_pairs} free", f"translation positions per angle: {W}  ({100 * W / MY:.0f} % of {MY})")
        c_mid = (c_loc[0], "")
        T1, S1 = "Global basis", "Every orientation has an image of the whole slice, and its projection is stored for every translation."
        for i in range(24): fr.append(render(T1, S1, 1, 0, -1, -1, c_glob))
        T2, S2 = "Local basis", "Coefficients only where the orientation can occur: its voxels, grown by 2, inside one rectangle (the patch)."
        for i in range(20):
            e = style.ease(i / 19); fr.append(render(T2, S2, 1 - e, e, -1, -1, c_mid))
        for i in range(10): fr.append(render(T2, S2, 0, 1, -1, -1, c_mid))
        T3, S3 = "Local basis", "As the sample turns, the patch sweeps a band of translations. Only this strip is projected and stored."
        for a in range(0, NOM, 1): fr.append(render(T3, S3, 0, 1, a, a, c_loc, rays=True))
        name = "local_patches" + ("_" + theme)
        style.save_anim(fr, name, fps=14, quality=82, hold_last=40)
        print(name, len(fr), flush=True)
    style.register({"local_patches_light.webp": "Local basis: a patch of the image and its strip on the detector, light.", "local_patches_dark.webp": "The same, dark.",
                    "local_patches_light.poster.webp": "Last frame.", "local_patches_dark.poster.webp": "Last frame."})


if __name__ == "__main__":
    main()
