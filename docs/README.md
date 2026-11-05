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

`.readthedocs.yaml` is ready for Read the Docs (import the GitHub repository on readthedocs.org). Until the media
have a public address, the hosted pages show their placeholders.
