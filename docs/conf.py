"""Sphinx configuration of the diffractom documentation.

Build:    make -C docs html          (output in docs/_build/html)
Preview:  bash docs/preview.sh       (rebuilds on every change, serves on 127.0.0.1)

The build does not need a GPU: the package is imported from ../src with its GPU dependencies mocked, and the
notebooks are shown with the outputs stored in them (they are executed on a GPU machine, not here).
Large media (animations) are not in git: docs/fetch_media.py copies them into docs/_static/media; missing ones
are shown as placeholders.
"""
import os
import sys
import tomllib
from datetime import date
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(DOCS / "_ext"))

with open(ROOT / "pyproject.toml", "rb") as f:
    _project = tomllib.load(f)["project"]

# -- Project ---------------------------------------------------------------------------------------------------------
project = "diffractom"
author = "Martin Sæbye Carøe"
copyright = f"2025–{date.today().year}, {author}"
import re  # noqa: E402
release = _project.get("version") or re.search(r'__version__ = "([^"]+)"',
                                               (ROOT / "src" / "diffractom" / "__init__.py").read_text()).group(1)
version = release

# -- General ---------------------------------------------------------------------------------------------------------
extensions = [
    "myst_nb",                    # Markdown pages (MyST) and notebooks
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_design",
    "sphinx_copybutton",
    "diffractom_docs",            # docs/_ext: media and placeholder directives
    "docs_sources",               # docs/_ext: API index and example notebooks, generated at every build
]

exclude_patterns = [
    "_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints",
    "DOCUMENTATION.md",           # the old single-file documentation, superseded by these pages
    "differentiable_model.md",    # included by user-guide/differentiable.md
    "README.md",
]
templates_path = ["_templates"]
# .rst first: autosummary writes its generated stubs with the first suffix
source_suffix = {".rst": "restructuredtext", ".md": "myst-nb", ".ipynb": "myst-nb"}

myst_enable_extensions = ["colon_fence", "dollarmath", "amsmath", "deflist", "attrs_inline", "attrs_block",
                          "html_image", "substitution"]
myst_heading_anchors = 3
myst_dmath_double_inline = True

# Notebooks are shown with their stored outputs (they need a GPU to run).
nb_execution_mode = "off"
nb_merge_streams = True
nb_output_stderr = "remove"           # compiler warnings of pyopencl (with local paths) stay out of the pages

# -- API reference -----------------------------------------------------------------------------------------------------
autosummary_generate = True
autosummary_imported_members = False
autodoc_mock_imports = ["pyopencl", "gratopy", "pyclblast", "pyvkfft", "h5py", "orix", "matplotlib", "pynvml"]

# Annotations such as `clarray.Array | None` and flags such as `cl.mem_flags.READ_ONLY | ...` are evaluated at
# import time; Sphinx's mock objects do not support `|`, so give them one.
try:  # Sphinx >= 9
    from sphinx.ext.autodoc._dynamic._mock import _MockObject  # noqa: E402
except ImportError:  # earlier versions
    from sphinx.ext.autodoc.mock import _MockObject  # noqa: E402

_MockObject.__or__ = lambda self, other: self
_MockObject.__ror__ = lambda self, other: self
autodoc_default_options = {"members": True, "undoc-members": False, "member-order": "bysource"}
autodoc_typehints = "description"
add_module_names = False             # the import line sits under the title (templates)
toc_object_entries_show_parents = "hide"
autodoc_typehints_format = "short"
autoclass_content = "both"       # the __init__ docstring (its Parameters) joins the class
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_rtype = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
}

# -- HTML --------------------------------------------------------------------------------------------------------------
html_theme = "pydata_sphinx_theme"
html_title = "diffractom"
html_static_path = ["_static"]
html_css_files = ["css/diffractom.css"]
html_js_files = ["widgets/dt_geom.js", "widgets/dt_canvas.js", "widgets/forward_model.js", "widgets/scan_explorer.js", "widgets/benchmarks.js"]
html_favicon = "_static/logo/disc_dark_64.png"
html_show_sourcelink = False
html_last_updated_fmt = ""

PREVIEW = os.environ.get("DIFFRACTOM_DOCS_PREVIEW", "") == "1"

html_theme_options = {
    "logo": {
        "image_light": "_static/logo/diffractom_light.svg",
        "image_dark": "_static/logo/diffractom_dark.svg",
        "alt_text": "diffractom - home",
    },
    "icon_links": [
        {"name": "GitHub", "url": "https://github.com/msaca-okse/diffractom", "icon": "fa-brands fa-github"},
    ],
    "header_links_before_dropdown": 6,
    "navbar_align": "left",
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "secondary_sidebar_items": ["page-toc", "edit-this-page"],
    "use_edit_page_button": True,
    "footer_start": ["copyright"],
    "footer_end": ["theme-version"],
    "announcement": ("Local preview of the documentation (not published)." if PREVIEW else ""),
}
html_context = {
    "github_user": "msaca-okse",
    "github_repo": "diffractom",
    "github_version": "main",
    "doc_path": "docs",
    "default_mode": os.environ.get("DIFFRACTOM_DOCS_MODE", "auto"),   # "dark" / "light": for screenshot checks
}
html_sidebars = {"index": []}


# -- Docstrings ----------------------------------------------------------------------------------------------------------
def _escape_pipes(app, what, name, obj, options, lines):
    """The docstrings are written as plain text: |F|^2 and |sin eta| would be read as reStructuredText substitutions.
    Render the bars literally (no docstring uses grid tables or substitutions)."""
    for i, line in enumerate(lines):
        if "|" in line:
            lines[i] = line.replace("|", r"\|")


_LAYOUT_ERRORS = ("Unexpected indentation", "without a blank line", "Unexpected section title")


def _layout_problems(lines):
    """Line indices (0-based) where docutils finds the indentation of a plain-text docstring ill-formed. Only the
    layout matters, so inline markup is blanked out and directives become comments before parsing (during a build
    Sphinx's roles and directives need its environment, which a standalone parse does not have)."""
    import io
    import re
    from docutils.core import publish_doctree
    text = []
    for line in lines:
        line = re.sub(r"`[^`]*`", lambda m: "x" * len(m.group()), line)          # roles, literals, references
        line = re.sub(r"^(\s*)\.\. ([\w:.-]+)::", r"\1.. \2  ", line)            # directive -> comment
        text.append(line)
    stream = io.StringIO()
    try:
        publish_doctree("\n".join(text), settings_overrides={"report_level": 2, "halt_level": 5,
                                                             "warning_stream": stream, "file_insertion_enabled": False,
                                                             "raw_enabled": False})
    except Exception:
        pass                        # keep what was reported before the failure
    bad = set()
    for m in re.finditer(r"<string>:(\d+): \((?:WARNING|ERROR|SEVERE)/\d\) (.*)", stream.getvalue()):
        if any(e in m.group(2) for e in _LAYOUT_ERRORS):
            bad.add(int(m.group(1)) - 1)
    return bad


def _preformat_ragged_paragraphs(app, what, name, obj, options, lines):
    """Many docstrings are plain text with argument lists indented by hand ("name : text" and indented continuation
    lines), which reStructuredText reads as broken block quotes and definition lists. Show every paragraph that
    docutils cannot parse as preformatted text, as it reads in the source; the other paragraphs are unchanged."""
    for _ in range(3):
        bad = _layout_problems(lines)
        if not bad:
            return
        blocks, start = [], None   # paragraphs: runs of non-blank lines
        for i, line in enumerate(lines + [""]):
            if line.strip() and start is None:
                start = i
            elif not line.strip() and start is not None:
                blocks.append((start, i))
                start = None
        for s, e in reversed(blocks):
            if not any(s <= b <= e for b in bad):
                continue
            base = min(len(l) - len(l.lstrip()) for l in lines[s:e])
            text = [l.replace(r"\|", "|") for l in lines[s:e]]   # literal text needs no escaped bars
            lines[s:e] = [" " * base + "::", ""] + ["    " + l for l in text] + [""]


def setup(app):
    app.connect("autodoc-process-docstring", _escape_pipes)
    app.connect("autodoc-process-docstring", _preformat_ragged_paragraphs)
