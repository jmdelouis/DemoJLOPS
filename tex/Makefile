# Makefile — build the ENSO latent attractor note
# Usage:
#   make          build PDF (pdflatex + bibtex + 2 passes)
#   make figs     extract Phase 0 figures from executed notebook
#   make clean    remove auxiliary files
#   make distclean  also remove the PDF

MAIN   = note_latent_attractors_qubo_enso
BIB    = refs_latent_attractors_enso
LATEX  = pdflatex
BIBTEX = bibtex
PYTHON = python

.PHONY: all figs clean distclean

all: $(MAIN).pdf

# Full build: latex → bibtex → latex → latex
$(MAIN).pdf: $(MAIN).tex $(BIB).bib
	$(LATEX) -interaction=nonstopmode $(MAIN)
	$(BIBTEX) $(MAIN)
	$(LATEX) -interaction=nonstopmode $(MAIN)
	$(LATEX) -interaction=nonstopmode $(MAIN)

# Extract Phase 0 notebook figures into figs/
figs:
	$(PYTHON) extract_figs_phase0.py

# Extract Phase 1 notebook figures into figs/
figs1:
	$(PYTHON) extract_figs_phase1.py

# Extract Phase 2 notebook figures into figs/
figs2:
	$(PYTHON) extract_figs_phase2.py

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg \
	       $(MAIN).log $(MAIN).out $(MAIN).toc \
	       $(MAIN).lof $(MAIN).lot $(MAIN).fls \
	       $(MAIN).fdb_latexmk texput.log

distclean: clean
	rm -f $(MAIN).pdf
