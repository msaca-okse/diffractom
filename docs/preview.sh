#!/bin/bash
# Local preview of the documentation: rebuilds on every saved change and serves the pages on this machine only
# (127.0.0.1). In VS Code (Remote-SSH) the port is forwarded to your own browser: open the "Ports" panel, or the
# pop-up that appears when the server starts.
#
#   bash docs/preview.sh              # port 8901
#   PORT=8910 bash docs/preview.sh
#
# Uses the docs environment in $DOCS_ENV (default: the one on the project disk); create one with
#   python -m venv <dir> && <dir>/bin/pip install -r docs/requirements.txt
set -e
DOCS="$(cd "$(dirname "$0")" && pwd)"
DOCS_ENV="${DOCS_ENV:-/dtu-compute/msaca/claude_scratch/docs_env}"
PORT="${PORT:-8901}"
if [ -n "$DIFFRACTOM_DOCS_MEDIA" ] || [ -d /dtu-compute/msaca/claude_scratch/docs_media ]; then
  "$DOCS_ENV/bin/python" "$DOCS/fetch_media.py" --from "${DIFFRACTOM_DOCS_MEDIA:-/dtu-compute/msaca/claude_scratch/docs_media}" || true
fi
export DIFFRACTOM_DOCS_PREVIEW=1
exec "$DOCS_ENV/bin/sphinx-autobuild" "$DOCS" "$DOCS/_build/preview" --host 127.0.0.1 --port "$PORT" \
  --watch "$DOCS/../src" --watch "$DOCS/../examples" --watch "$DOCS/../README.md" --ignore "*/api/generated/*" --ignore "*/api/index.rst" --ignore "*/tutorials/examples/*" --re-ignore '.*\.part$' -j auto
