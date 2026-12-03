"""Directives of the diffractom documentation.

``media``: an image or animation from docs/_static/media, one file for both themes or a light and a dark variant::

    :::{media}
    :light: odf_basis_light.webp
    :dark: odf_basis_dark.webp
    :alt: What the animation shows, for screen readers.
    :width: 1280
    :height: 640

    Caption (Markdown).
    :::

Several ``media`` with a ``:title:`` inside a ``dt-carousel`` container are shown one at a time with left/right
buttons (``_static/js/carousel.js``); the first is shown first, and without JavaScript all are shown in turn::

    ::::{container} dt-carousel
    :::{media}
    :src: first.webp
    :title: First
    ...
    :::
    ::::

Large media are not in git (docs/media.json lists them, docs/fetch_media.py copies them). A file missing from
docs/_static/media is shown as a placeholder naming it, so the pages build without the media.

``placeholder``: a planned piece of content, shown as a marked box with its title and description::

    :::{placeholder} Conventions explorer
    :kind: interactive figure

    What it will show.
    :::
"""
import html
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective

logger = logging.getLogger(__name__)
MEDIA_DIR = Path(__file__).resolve().parent.parent / "_static" / "media"


def _static_prefix(docname: str) -> str:
    return "../" * docname.count("/") + "_static/media/"


class Media(SphinxDirective):
    has_content = True
    option_spec = {
        "src": directives.unchanged,
        "light": directives.unchanged,
        "dark": directives.unchanged,
        "alt": directives.unchanged_required,
        "width": directives.nonnegative_int,
        "height": directives.nonnegative_int,
        "class": directives.class_option,
        "eager": directives.flag,
        "title": directives.unchanged,
    }

    def run(self):
        opts = self.options
        if "src" in opts:
            variants = [(opts["src"], "")]
        elif "light" in opts and "dark" in opts:
            variants = [(opts["light"], "only-light"), (opts["dark"], "only-dark")]
        else:
            raise self.error("media: give :src: or both :light: and :dark:")
        alt = opts.get("alt", "")
        prefix = _static_prefix(self.env.docname)
        missing = [name for name, _ in variants if not (MEDIA_DIR / name).is_file()]

        box = nodes.container(classes=["dt-media"] + opts.get("class", []))
        if "title" in opts:                  # a short name, shown by the switcher of a ``dt-carousel`` container
            box["classes"].append("dt-titled")
            box += nodes.raw("", f'<span class="dt-media-title" hidden>{html.escape(opts["title"])}</span>',
                             format="html")
        if missing:
            logger.info(f"media not found locally (shown as a placeholder): {', '.join(missing)}",
                        location=self.get_location())
            text = (f'<div class="dt-media-missing" role="img" aria-label="{html.escape(alt)}">'
                    f'<span class="dt-eyebrow">media not in this build</span>'
                    f'<code>{html.escape(", ".join(missing))}</code>'
                    f'<span class="dt-muted">python docs/fetch_media.py copies it into docs/_static/media</span></div>')
        else:
            size = ""
            if "width" in opts and "height" in opts:
                size = f' width="{opts["width"]}" height="{opts["height"]}"'
            loading = "" if "eager" in opts else ' loading="lazy"'
            imgs = []
            for name, cls in variants:
                # an animation with a still <stem>.poster.webp: the still replaces it under "reduce motion"
                poster = Path(name).stem + ".poster.webp"
                anim = (MEDIA_DIR / poster).is_file()
                imgs.append(f'<img class="{cls}{" dt-anim" if anim else ""}" src="{prefix}{html.escape(name)}" '
                            f'alt="{html.escape(alt)}"{size}{loading} decoding="async">')
                if anim:
                    imgs.append(f'<img class="{cls} dt-poster" src="{prefix}{html.escape(poster)}" '
                                f'alt="{html.escape(alt)}"{size} loading="lazy" decoding="async">')
            text = "".join(imgs)
        box += nodes.raw("", text, format="html")
        if self.content:
            cap = nodes.container(classes=["dt-caption"])
            self.state.nested_parse(self.content, self.content_offset, cap)
            box += cap
        return [box]


class Placeholder(SphinxDirective):
    has_content = True
    required_arguments = 1
    final_argument_whitespace = True
    option_spec = {"kind": directives.unchanged}

    def run(self):
        kind = self.options.get("kind", "content")
        box = nodes.container(classes=["dt-placeholder"])
        head = nodes.raw("", f'<div class="dt-eyebrow">planned · {html.escape(kind)}</div>'
                             f'<div class="dt-placeholder-title">{html.escape(self.arguments[0])}</div>',
                         format="html")
        box += head
        if self.content:
            body = nodes.container(classes=["dt-placeholder-body"])
            self.state.nested_parse(self.content, self.content_offset, body)
            box += body
        return [box]


def setup(app):
    app.add_directive("media", Media)
    app.add_directive("placeholder", Placeholder)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
