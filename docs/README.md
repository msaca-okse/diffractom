# The documentation

Sphinx with pydata-sphinx-theme, restyled with the diffractom theme (`_static/css/diffractom.css`, self-hosted Fira
fonts in `_static/fonts`, logos in `_static/logo`). Pages are Markdown (MyST); the API reference
(`api/index.rst`) is generated from the docstrings; notebooks are shown with their stored outputs.

## Preview locally

```bash
bash docs/preview.sh            # http://127.0.0.1:8901, rebuilds on every saved change
```

In VS Code (Remote-SSH) the port is forwarded to your browser (the pop-up, or the "Ports" panel). A one-off build:
`make -C docs html SPHINXBUILD=<docs env>/bin/sphinx-build`, output in `docs/_build/html`.

The build needs no GPU: `conf.py` imports the package from `src/` with pyopencl, gratopy, pyclblast and pyvkfft
mocked. The environment: `python -m venv <dir> && <dir>/bin/pip install -r docs/requirements.txt`.

## Large media

Animations are not in git. `media.json` lists them with checksums; `python docs/fetch_media.py --from <folder>`
(or `--url <address>`) copies them into `_static/media` (ignored by git). Missing files appear as placeholders, so
text edits do not need them. Use them in a page with

```
:::{media}
:light: odf_basis_light.webp
:dark: odf_basis_dark.webp
:alt: What it shows.
:width: 1280
:height: 640

Caption.
:::
```

(`:src:` for one file in both themes; a `<name>.poster.webp` next to an animation replaces it for readers who
ask for reduced motion.)

## Planned content

```
:::{placeholder} Title
:kind: interactive figure

What will be here.
:::
```

## Hosting

`.github/workflows/docs.yml` builds the pages at every push to `main` and publishes them on GitHub Pages
(https://msaca-okse.github.io/diffractom/). It downloads the media from the release `docs-media` of the repository
[diffractom-media](https://github.com/msaca-okse/diffractom-media) (a separate repository, so that Zenodo does not
archive the media with each diffractom release) and checks them against `media.json`; a new or changed medium needs
its file uploaded to that release (`gh release upload docs-media FILE --clobber -R msaca-okse/diffractom-media`)
and its sha256 in `media.json`. The API index (`api/index.rst`) and the tutorial notebooks (`tutorials/examples/`, copied
from `examples/`) are generated at every build (`_ext/docs_sources.py`); they are not in git.
