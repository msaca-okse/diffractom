"""Pages generated from the code at every build, so that the documentation follows the package:

- api/index.rst: every name of ``diffractom.__all__``, grouped by the module it is defined in, the public functions
  of the pipeline modules (evaluation, odf_basis), the experimental modules for developers, the deprecated names
  with their replacements, and the module docstrings (every module with a substantial one);
- tutorials/examples/<folder>/<name>.ipynb: the notebooks of the repository's examples/ folder (with their stored outputs).

Both are written only when their content changes (sphinx-autobuild would otherwise rebuild forever) and are not in
git (docs/.gitignore).
"""
import importlib
import inspect
import pkgutil
import shutil
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
ROOT = DOCS.parent

# (title, module prefixes): an exported object goes to the first section whose prefix starts its __module__
SECTIONS = [
    ("Materials and intensities", ["diffractom.crystallography"]),
    ("Orientations and bases", ["diffractom.utils.orientations", "diffractom.operators.local_support",
                                "diffractom.odf_basis"]),
    ("Forward operators", ["diffractom.operators"]),
    ("Losses", ["diffractom.optimization.losses"]),
    ("Regularizers", ["diffractom.optimization.regularizers"]),
    ("Solvers", ["diffractom.optimization.solvers"]),
    ("Other fitting tools", ["diffractom.optimization"]),
    ("Data helpers", ["diffractom.utils.counting", "diffractom.utils.support", "diffractom.utils.coverage"]),
    ("Reinterpolation", ["diffractom.utils.reinterpolation"]),
    ("Other", ["diffractom"]),
]
# modules whose public functions are part of the user API without being exported at the top level
PIPELINE_MODULES = [("Held-out evaluation", "diffractom.evaluation"),
                    ("Bulk ODF and bases from it", "diffractom.odf_basis")]
# experimental: for developers (APIs may change)
DEVELOPER_MODULES = [("Experimental", "diffractom.experimental"),
                     ("Differentiable forward model", "diffractom.differentiable"),
                     ("Orientation search in the residual", "diffractom.orientation_search")]


def _mock():
    try:  # Sphinx >= 9
        from sphinx.ext.autodoc._dynamic._mock import mock
    except ImportError:
        from sphinx.ext.autodoc.mock import mock
    return mock


def _public(module):
    names = getattr(module, "__all__", None)
    if names is None:
        names = [n for n, o in vars(module).items() if not n.startswith("_")
                 and (inspect.isfunction(o) or inspect.isclass(o)) and getattr(o, "__module__", "") == module.__name__]
    return [n for n in names if not n.startswith("_")]


def _path(obj, fallback):
    mod, qual = getattr(obj, "__module__", None), getattr(obj, "__qualname__", None)
    return f"{mod}.{qual}" if mod and qual and mod.startswith("diffractom") else fallback


def _autosummary(paths):
    return ["", ".. autosummary::", "   :toctree: generated", "   :nosignatures:", ""] + \
        [f"   ~{p}" for p in paths] + [""]


def _heading(title, ch="-"):
    return ["", title, ch * len(title)]


def api_index(mock_imports):
    with _mock()(mock_imports):
        import diffractom
        from diffractom.optimization._deprecated import REPLACEMENTS
        groups = {t: [] for t, _ in SECTIONS}
        for name in diffractom.__all__:
            if name in REPLACEMENTS:
                continue
            obj = getattr(diffractom, name)
            path = _path(obj, f"diffractom.{name}")
            for title, prefixes in SECTIONS:
                if any(path.startswith(p + ".") for p in prefixes):
                    groups[title].append(path)
                    break
        lines = ["API reference", "=============", "",
                 "Generated from the docstrings at every build. The names below are importable from ``diffractom``",
                 "directly; each entry links to its page with all parameters and its full import path. The theory",
                 "behind an operator or solver is often in its module's docstring (:ref:`api-modules`).", ""]
        for title, _ in SECTIONS:
            if groups[title]:
                lines += _heading(title) + _autosummary(groups[title])
        for title, modname in PIPELINE_MODULES:
            mod = importlib.import_module(modname)
            lines += _heading(f"{title} (``{modname}``)") + \
                _autosummary([_path(getattr(mod, n), f"{modname}.{n}") for n in _public(mod)])
        lines += ["", ".. _api-developers:", ""] + _heading("For developers (experimental)", "=") + [
            "", "Building blocks for new models and methods. These APIs are newer and may change between versions.", ""]
        for title, modname in DEVELOPER_MODULES:
            try:
                mod = importlib.import_module(modname)
            except ImportError:
                continue
            paths = [_path(getattr(mod, n), f"{modname}.{n}") for n in _public(mod) if hasattr(mod, n)]
            if paths:
                lines += _heading(f"{title} (``{modname}``)") + _autosummary(paths)
        lines += _heading("Deprecated names", "=") + [
            "", "The solver classes of version 0.3 and earlier still work and emit a ``DeprecationWarning``:", "",
            ".. list-table::", "   :header-rows: 1", "", "   * - Deprecated", "     - Use"]
        for old, new in REPLACEMENTS.items():
            lines += [f"   * - ``{old}``", f"     - ``{new}``"]
        modules = []
        for info in pkgutil.walk_packages(diffractom.__path__, "diffractom."):
            if any(part.startswith("_") for part in info.name.split(".")):
                continue
            try:
                mod = importlib.import_module(info.name)
            except Exception:
                continue
            if len((mod.__doc__ or "").strip()) > 400:
                modules.append(info.name)
        lines += ["", ".. _api-modules:", ""] + _heading("Modules", "=") + [
            "", "The module docstrings: the theory, the algorithms and the measured trade-offs behind the objects above.",
            "", ".. autosummary::", "   :toctree: generated", "   :template: autosummary/module_docstring.rst", ""]
        lines += [f"   {m}" for m in sorted(modules)] + [""]
    return "\n".join(lines)


def _write_if_changed(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def generate(app, config):
    _write_if_changed(DOCS / "api" / "index.rst", api_index(config.autodoc_mock_imports))
    out = DOCS / "tutorials" / "examples"
    out.mkdir(parents=True, exist_ok=True)
    wanted = set()
    for nb in sorted(ROOT.glob("examples/*/*.ipynb")):   # same folders, so relative links between notebooks work
        target = out / nb.parent.name / nb.name
        target.parent.mkdir(exist_ok=True)
        wanted.add(target)
        if not target.exists() or target.read_bytes() != nb.read_bytes():
            shutil.copyfile(nb, target)
    for old in out.glob("**/*.ipynb"):
        if old not in wanted:
            old.unlink()


def setup(app):
    app.connect("config-inited", generate)
    return {"parallel_read_safe": True}
