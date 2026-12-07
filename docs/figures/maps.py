"""Orientation maps for the figures: inverse-pole-figure colours (TSL key, cubic, as in the simulation repository),
the colour key drawn in the theme, and misorientation angles. Needs orix."""
import numpy as np
from orix import plot as orix_plot
from orix.quaternion import Orientation, symmetry
from orix.vector import Vector3d

KEY = orix_plot.IPFColorKeyTSL(symmetry.Oh, direction=Vector3d(np.array([0.0, 0.0, 1.0])))


def ipf_rgb(U):
    """U (..., 3, 3), crystal -> sample; colour of the sample z direction in the crystal frame; NaN -> NaN."""
    shape = U.shape[:-2]
    u = np.nan_to_num(U.reshape(-1, 3, 3), nan=0.0).transpose(0, 2, 1)
    bad = ~np.isfinite(U.reshape(-1, 9)).all(axis=1)
    u[bad] = np.eye(3)
    rgb = KEY.orientation2color(Orientation.from_matrix(u, symmetry.Oh)).reshape(*shape, 3)
    rgb[bad.reshape(shape)] = np.nan
    return rgb


def rgba(U, mask):
    out = np.zeros((*U.shape[:-2], 4), np.float32)
    out[..., :3] = np.nan_to_num(ipf_rgb(U), nan=0.0)
    out[..., 3] = mask
    return out


def misorientation(A, B, valid):
    out = np.full(valid.shape, np.nan)
    if valid.any():
        a = Orientation.from_matrix(A[valid].transpose(0, 2, 1), symmetry.Oh)
        b = Orientation.from_matrix(B[valid].transpose(0, 2, 1), symmetry.Oh)
        out[valid] = np.degrees(np.asarray(a.angle_with(b)).ravel())
    return out


def draw_key(ax, t, size=1.0):
    """The colour key: the standard triangle 001-101-111 in stereographic projection, coloured by the TSL key."""
    n = 220
    xs = np.linspace(0, 0.43, n); ys = np.linspace(0, 0.39, n)
    X, Y = np.meshgrid(xs, ys)
    r2 = X ** 2 + Y ** 2
    v = np.stack([2 * X, 2 * Y, 1 - r2], -1) / (1 + r2)[..., None]       # inverse stereographic projection
    inside = (v[..., 1] <= v[..., 0] + 1e-9) & (v[..., 0] <= v[..., 2] + 1e-9) & (v[..., 1] >= -1e-9)
    col = KEY.direction_color_key.direction2color(Vector3d(v.reshape(-1, 3))).reshape(n, n, 3)
    img = np.zeros((n, n, 4)); img[..., :3] = col; img[..., 3] = inside
    ax.imshow(img, origin="lower", extent=(xs[0], xs[-1], ys[0], ys[-1]), interpolation="bilinear")
    def proj(d):
        d = np.asarray(d, float); d = d / np.linalg.norm(d); return d[0] / (1 + d[2]), d[1] / (1 + d[2])
    for d, lab, off in (((0, 0, 1), "001", (-0.03, -0.035)), ((1, 0, 1), "101", (0.0, -0.03)), ((1, 1, 1), "111", (0.012, 0.035))):
        x, y = proj(d); ax.text(x + off[0], y + off[1], lab, color=t["muted"], fontsize=12 * size, ha="center", va="center")
    ax.set_xlim(-0.04, 0.47); ax.set_ylim(-0.06, 0.42); ax.set_aspect("equal"); ax.axis("off")
