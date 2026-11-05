# make -C docs html     build into docs/_build/html
# make -C docs clean    remove the build (and the generated API pages)
SPHINXBUILD ?= sphinx-build
SOURCEDIR    = .
BUILDDIR     = _build

html:
	$(SPHINXBUILD) -b html -j auto "$(SOURCEDIR)" "$(BUILDDIR)/html" $(SPHINXOPTS)

clean:
	rm -rf "$(BUILDDIR)" api/generated

.PHONY: html clean
