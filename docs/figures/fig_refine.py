"""Animation: refining one orientation and its kernel width by Gauss-Newton steps, on a synthetic single crystal.
Same model as the operator (pole figure of a Gaussian kernel, averaged over each (omega, eta) bin).

    python docs/figures/fig_refine.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from scipy.spatial.transform import Rotation

import style

WL, A = 0.2479, 4.05
D2R = np.pi / 180
K0, P0, D0, D90 = np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, -1.0, 0]), np.array([0, 0, -1.0])
FAM = {"111": [(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)], "200": [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
       "220": [(1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1)]}
HW, STEP = 0.8, 0.025                                 # half width of a spot window and its bin (deg)
SUB = np.array([-1 / 3, 0, 1 / 3]) * STEP * D2R      # the sub-samples of a bin


def theta(name):
    h = {"111": 3, "200": 4, "220": 8}[name]
    return np.arcsin(WL * np.sqrt(h) / (2 * A))


def axes(name):
    a = np.array(FAM[name], float)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def probed(om, eta, th):
    """v (..., 3) = R(om)^T u(eta, theta)"""
    e = np.cos(eta)[..., None] * D0 + np.sin(eta)[..., None] * D90
    u = np.cos(th) * e - np.sin(th) * P0
    c, s = np.cos(om)[..., None], np.sin(om)[..., None]
    return np.concatenate([c * u[..., [0]] + s * u[..., [1]], -s * u[..., [0]] + c * u[..., [1]], u[..., [2]]], axis=-1)


def pf(U, sig, v, ax):
    """kernel values, normalised like the operator (N(sigma) = 1 / (8 pi sigma^2))"""
    d = v @ (U @ ax.T)                                # (..., n_axes)
    a = np.abs(d)
    return (np.exp(-(1 - a) / sig ** 2) + np.exp(-(1 + a) / sig ** 2)).sum(-1) / (8 * np.pi * sig ** 2)


def binned(U, sig, om0, eta0, th, ax):
    """mean over the sub-samples of every (om, eta) bin; om0, eta0: 1-D bin centres (rad)."""
    O, E = np.meshgrid(om0, eta0, indexing="ij")
    out = 0.0
    for so in SUB:
        for se in SUB:
            out = out + pf(U, sig, probed(O + so, E + se, th), ax)
    return out / len(SUB) ** 2


def find_spots(U, n=3):
    """(ring, om, eta) of well-separated strong spots, away from the rotation axis (eta near 90/270)."""
    out = []
    for name in ("111", "200", "220"):
        th = theta(name); ax = axes(name)
        om = np.arange(0, 360, 0.25) * D2R; eta = np.arange(0, 360, 0.25) * D2R
        O, E = np.meshgrid(om, eta, indexing="ij")
        f = pf(U, 0.7 * D2R, probed(O, E, th), ax)
        f[np.abs(np.sin(E)) > 0.8] = 0                # away from eta = 90, 270 (the rotation axis)
        i = np.unravel_index(np.argmax(f), f.shape)
        out.append((name, om[i[0]], eta[i[1]]))
    return out[:n]


def main():
    Utrue = Rotation.from_euler("zxz", [31, 64, 118], degrees=True).as_matrix()
    sig_true = 0.15 * D2R
    spots = find_spots(Utrue)
    win = []
    for name, om, eta in spots:
        o = om + np.arange(-HW, HW + STEP / 2, STEP) * D2R; e = eta + np.arange(-HW, HW + STEP / 2, STEP) * D2R
        win.append(dict(name=name, om=o, eta=e, om0=om, eta0=eta, th=theta(name), ax=axes(name)))
    data = [binned(Utrue, sig_true, w["om"], w["eta"], w["th"], w["ax"]) for w in win]
    y = np.concatenate([d.ravel() for d in data])
    # start: off by 0.45 deg, kernel 0.4 deg (the width used for the basis)
    axis = np.array([0.5, -0.7, 0.51]); axis = axis / np.linalg.norm(axis)
    U = Rotation.from_rotvec(axis * 0.45 * D2R).as_matrix() @ Utrue
    sig = 0.4 * D2R
    def model(U_, s_): return np.concatenate([binned(U_, s_, w["om"], w["eta"], w["th"], w["ax"]).ravel() for w in win])
    def scale(m): return float(m @ y / (m @ m))
    hist = [(U.copy(), sig, scale(model(U, sig)))]
    h = 2e-5
    for it in range(8):
        m0 = model(U, sig)
        J = []
        for k in range(3):
            d = np.zeros(3); d[k] = h
            J.append((model(Rotation.from_rotvec(d).as_matrix() @ U, sig) - model(Rotation.from_rotvec(-d).as_matrix() @ U, sig)) / (2 * h))
        J.append((model(U, sig * np.exp(1e-3)) - model(U, sig * np.exp(-1e-3))) / 2e-3)
        c = scale(m0)
        J = c * np.array(J).T
        r = y - c * m0
        JJ = J.T @ J
        p = np.linalg.solve(JJ + 1e-3 * np.diag(np.diag(JJ)), J.T @ r)
        rot, ds = p[:3], p[3]
        rn = np.linalg.norm(rot)
        cap = 0.2 * D2R
        if rn > cap: rot = rot * cap / rn
        ds = np.clip(ds, -0.3, 0.3)
        U = Rotation.from_rotvec(rot).as_matrix() @ U
        sig = sig * np.exp(ds)
        hist.append((U.copy(), sig, scale(model(U, sig))))
    mis = [np.degrees(np.arccos(np.clip((np.trace(H[0] @ Utrue.T) - 1) / 2, -1, 1))) for H in hist]
    sigs = [np.degrees(H[1]) for H in hist]
    res = [np.linalg.norm(H[2] * model(H[0], H[1]) - y) / np.linalg.norm(y) for H in hist]
    print("mis", np.round(mis, 3), "sig", np.round(sigs, 3), "res", np.round(res, 3))
    vmax = max(d.max() for d in data)

    for theme in style.THEMES:
        t = style.use(theme, 15)
        cm = style.cmap(theme)
        def render(U_, s_, c_, step, cont):
            fig = plt.figure(figsize=(12.8, 6.4))
            fig.text(0.04, 0.94, "Refining an orientation from the data", fontsize=21, weight=500, color=t["fg"])
            fig.text(0.04, 0.845, "colour: measured intensity.   Solid line: half height of the predicted spot.   Dashed: half height of the measured spot.", fontsize=13, color=t["muted"])
            fig.text(0.04, 0.89, f"Step {step} of {len(hist) - 1}. Fitted: three rotation angles and the spread σ. A rotation moves the three spots differently, so together they fix it.", fontsize=15, color=t["muted"])
            W = 0.245; X = [0.055, 0.365, 0.675]
            for i, w in enumerate(win):
                ax = fig.add_axes([X[i], 0.405, W, 0.375])
                f = c_ * binned(U_, s_, w["om"], w["eta"], w["th"], w["ax"])
                ext = ((w["om"][0] - w["om0"]) / D2R - STEP / 2, (w["om"][-1] - w["om0"]) / D2R + STEP / 2, (w["eta"][0] - w["eta0"]) / D2R - STEP / 2, (w["eta"][-1] - w["eta0"]) / D2R + STEP / 2)
                ax.imshow((data[i] / vmax).T ** 0.6, origin="lower", cmap=cm, vmin=0, vmax=1, extent=ext, aspect="equal", interpolation="nearest")
                halo = [pe.Stroke(linewidth=4.6, foreground=t["bg"]), pe.Normal()]
                cs = ax.contour((w["om"] - w["om0"]) / D2R, (w["eta"] - w["eta0"]) / D2R, data[i].T, levels=[0.5 * data[i].max()], colors=t["fg"], linewidths=[1.6], linestyles=["--"])
                cs.set(path_effects=halo)
                cs = ax.contour((w["om"] - w["om0"]) / D2R, (w["eta"] - w["eta0"]) / D2R, f.T, levels=[0.5 * f.max()], colors=t["c2"], linewidths=[2.6])
                cs.set(path_effects=halo)
                ax.set_title(f"a spot of the {w['name']} ring", fontsize=15, color=t["fg"], pad=6)
                ax.set_xlabel("ω − ω₀ (deg)", labelpad=2); ax.tick_params(length=2)
                if i == 0: ax.set_ylabel("η − η₀ (deg)")
                for s in ax.spines.values(): s.set_visible(True)
            B = 0.095; H = 0.165
            def small(x, ys, lab, ref=None, n=None):
                ax = fig.add_axes([x, B, 0.245, H]); k = np.arange(len(hist))
                ax.plot(k[:step + 1], ys[:step + 1], "-o", color=t["accent"], ms=7, mec=t["bg"], mew=1)
                if ref is not None:
                    ax.axhline(ref, color=t["brand"], lw=1.3, ls="--"); ax.text(len(hist) - 1, ref + 0.09 * max(ys), n, color=t["brand"], ha="right", va="bottom", fontsize=13)
                ax.set_xlim(-0.4, len(hist) - 0.6); ax.set_ylim(0, max(ys) * 1.12); ax.set_xticks(k[::2])
                ax.set_title(lab, fontsize=14, color=t["fg"], loc="left", pad=2); return ax
            small(X[0], mis, "angle to the true orientation (deg)")
            small(X[1], sigs, "kernel width σ (deg)", np.degrees(sig_true), "true width")
            a3 = small(X[2], res, "misfit |prediction − data| / |data|")
            for ax_, lab in zip(fig.axes[-3:], ["step"] * 3): ax_.set_xlabel("step", labelpad=1)
            arr = style.fig_to_rgb(fig); plt.close(fig)
            return arr
        fr = []
        for _ in range(16): fr.append(render(hist[0][0], hist[0][1], hist[0][2], 0, 0))
        for k in range(1, len(hist)):
            U0, s0, c0 = hist[k - 1]; U1, s1, c1 = hist[k]
            dr = Rotation.from_matrix(U1 @ U0.T).as_rotvec()
            for i in range(10):
                e = style.ease((i + 1) / 10)
                fr.append(render(Rotation.from_rotvec(e * dr).as_matrix() @ U0, s0 * (s1 / s0) ** e, c0 * (c1 / c0) ** e, k, 0))
            for _ in range(8): fr.append(render(U1, s1, c1, k, 0))
        name = f"refine_{theme}"
        style.save_anim(fr, name, fps=12.5, quality=82, hold_last=40)
        print(name, len(fr), flush=True)
    style.register({"refine_light.webp": "Refining one orientation and its kernel width, synthetic single crystal, light.", "refine_dark.webp": "The same, dark.",
                    "refine_light.poster.webp": "Last frame.", "refine_dark.poster.webp": "Last frame."})


if __name__ == "__main__":
    main()
