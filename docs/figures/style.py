"""Shared look of the documentation's figures: the theme's colours and fonts, light and dark, and the writers for
still images and animations (WebP). Files go to the staging folder DOCS_MEDIA (see docs/media.json)."""
import hashlib
import io
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

MEDIA = Path(os.environ.get("DIFFRACTOM_DOCS_MEDIA", "/dtu-compute/msaca/claude_scratch/docs_media"))
THEMES = ("light", "dark")
TOK = {
    "light": dict(bg="#ffffff", fg="#18202c", muted="#5b6575", line="#d9dee6", accent="#1663c4", brand="#8c2981", soft="#e3eefb",
                  c1="#1663c4", c2="#b35a00", c3="#8c2981", c4="#00876c"),
    "dark": dict(bg="#111a2b", fg="#e3e9f2", muted="#95a0b2", line="#24314a", accent="#6fd3ff", brand="#c45bd6", soft="#12304a",
                 c1="#2f97dc", c2="#c98414", c3="#b457c9", c4="#17a087"),
}


def cmap(theme):
    """Intensity scale: magma-like, zero fading into the page surface."""
    if theme == "dark":
        return LinearSegmentedColormap.from_list("dt_d", ["#111a2b", "#3b0f70", "#8c2981", "#de4968", "#fe9f6d", "#fcfdbf"])
    return LinearSegmentedColormap.from_list("dt_l", ["#ffffff", "#fcd9b6", "#f8765c", "#b73779", "#51127c", "#120a2e"])


def use(theme, base=15.0):
    """Set matplotlib's defaults; sizes assume figures about 1280 px wide (shown at ~720 CSS px)."""
    t = TOK[theme]
    plt.rcParams.update({
        "font.family": "Fira Sans", "mathtext.fontset": "custom", "mathtext.rm": "Fira Sans", "mathtext.it": "Fira Sans:italic",
        "mathtext.bf": "Fira Sans:bold", "mathtext.cal": "Fira Sans", "mathtext.tt": "Fira Mono", "mathtext.sf": "Fira Sans", "font.size": base, "axes.titlesize": base * 1.05, "axes.titleweight": 500,
        "axes.labelsize": base, "xtick.labelsize": base * 0.87, "ytick.labelsize": base * 0.87, "legend.fontsize": base * 0.9,
        "figure.facecolor": t["bg"], "axes.facecolor": t["bg"], "savefig.facecolor": t["bg"], "text.color": t["fg"],
        "axes.labelcolor": t["muted"], "axes.edgecolor": t["line"], "xtick.color": t["muted"], "ytick.color": t["muted"],
        "axes.titlecolor": t["fg"], "axes.linewidth": 1.0, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "figure.dpi": 100, "savefig.dpi": 100, "axes.grid": False, "grid.color": t["line"], "grid.linewidth": 0.8,
    })
    return t


def fig_to_rgb(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


SCALE = 0.84      # stills: figure inches x SCALE, so their text matches the animations when shown in the page column


def size(w, h):
    return (w * SCALE, h * SCALE)


def save_still(fig, name, dpi=200, quality=90, lossless=True):
    """fig -> <MEDIA>/<name>.webp (default twice the nominal resolution). Lossless by default: lossy WebP draws dark
    seams between the voxels of orientation maps."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi / SCALE)
    buf.seek(0)
    Image.open(buf).convert("RGB").save(MEDIA / f"{name}.webp", "WEBP", quality=quality, method=6, lossless=lossless)
    return MEDIA / f"{name}.webp"


def save_anim(frames, name, fps=12.5, quality=80, hold_last=30, poster=-1, lossless=True):
    """Frames (RGB arrays) -> animated <MEDIA>/<name>.webp plus the still <name>.poster.webp (lossless by default, as
    save_still)."""
    ims = [Image.fromarray(f) for f in frames]
    dur = [int(round(1000 / fps))] * len(ims)
    dur[-1] += int(round(hold_last * 1000 / fps))
    ims[0].save(MEDIA / f"{name}.webp", "WEBP", save_all=True, append_images=ims[1:], duration=dur, loop=0, quality=quality, method=4, lossless=lossless)
    ims[poster].save(MEDIA / f"{name}.poster.webp", "WEBP", quality=88, method=6, lossless=lossless)
    return MEDIA / f"{name}.webp"


def register(about):
    """Update docs/media.json for the files named in the dict {file: description}."""
    path = Path(__file__).resolve().parent.parent / "media.json"
    j = json.loads(path.read_text())
    for f, text in about.items():
        p = MEDIA / f
        j["files"][f] = {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "about": text}
    path.write_text(json.dumps(j, indent=1))


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)
