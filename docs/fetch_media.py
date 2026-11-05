"""Copy the documentation's large media (docs/media.json) into docs/_static/media.

    python docs/fetch_media.py --from /path/to/docs_media    # a local folder holding the files
    python docs/fetch_media.py --url https://.../            # or a web address (files at <url><name>)

Without arguments the folder in $DIFFRACTOM_DOCS_MEDIA is used. Every file is checked against its sha256 in
media.json; files already present and correct are skipped. The pages build without the media (missing files are
shown as placeholders), so this step is optional for text edits.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.request
from pathlib import Path

DOCS = Path(__file__).resolve().parent
DEST = DOCS / "_static" / "media"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--from", dest="folder", help="local folder with the media files")
    src.add_argument("--url", help="base address of the media files")
    args = ap.parse_args()
    folder = args.folder or (None if args.url else os.environ.get("DIFFRACTOM_DOCS_MEDIA"))
    if not folder and not args.url:
        ap.error("give --from FOLDER or --url URL (or set DIFFRACTOM_DOCS_MEDIA)")

    files = json.loads((DOCS / "media.json").read_text())["files"]
    DEST.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, meta in files.items():
        out = DEST / name
        if out.is_file() and sha256(out) == meta["sha256"]:
            continue
        tmp = out.with_suffix(out.suffix + ".part")
        try:
            if folder:
                shutil.copyfile(Path(folder) / name, tmp)
            else:
                with urllib.request.urlopen(args.url.rstrip("/") + "/" + name) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f)
        except OSError as e:
            print(f"missing: {name} ({e})", file=sys.stderr)
            bad += 1
            continue
        if sha256(tmp) != meta["sha256"]:
            tmp.unlink()
            print(f"checksum mismatch: {name}", file=sys.stderr)
            bad += 1
            continue
        tmp.replace(out)
        print(f"copied {name} ({meta['bytes'] / 1e6:.1f} MB)")
    print(f"{len(files) - bad} of {len(files)} media files in {DEST}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
