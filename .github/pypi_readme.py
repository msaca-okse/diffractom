"""Rewrite README.md for PyPI before the build (run by publish.yml; the GitHub README stays as it is).

PyPI shows images through its own proxy, which refuses files above about 5 MB, and it has no heading anchors:
the large animations are swapped for smaller copies (readme/pypi/ in diffractom-media) and #anchors point to the
README on GitHub.
"""
import pathlib
import re

path = pathlib.Path(__file__).resolve().parents[1] / "README.md"
text = path.read_text(encoding="utf-8")
media = "https://raw.githubusercontent.com/msaca-okse/diffractom-media/main/readme/"
for name in ("acquisition", "fitting_odfs", "odf_basis_dark", "odf_basis_light"):
    text = text.replace(media + name + ".webp", media + "pypi/" + name + ".webp")
text = re.sub(r'(href="|\]\()#', r"\1https://github.com/msaca-okse/diffractom#", text)
path.write_text(text, encoding="utf-8")
print("README.md rewritten for PyPI")
