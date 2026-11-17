# Build the experimental-record report.
#
#   make          -> main.pdf
#   make clean    -> remove build artifacts (keeps main.pdf)
#   make distclean-> also remove main.pdf
#
# Requires a LaTeX installation with IEEEtran. If none is present, TinyTeX
# installs into the user's home without root:
#
#   wget -qO- "https://yihui.org/tinytex/install-bin-unix.sh" | sh
#   export PATH="$$HOME/.TinyTeX/bin/x86_64-linux:$$PATH"
#   tlmgr install ieeetran booktabs hyperref xcolor url graphics tools \
#                 amsmath amsfonts geometry caption etoolbox microtype \
#                 psnfss urw-base35 courier times helvetic symbol zapfding
#
# The psnfss/urw-base35 group is not optional: IEEEtran needs the URW Times
# and Courier metrics, which the minimal TinyTeX scheme omits.

LATEX   := pdflatex
FLAGS   := -interaction=nonstopmode
CHAPTERS := $(wildcard ch*.tex)
FIGS := ../01_training/plots/capability_vs_steps.pdf \
        ../03_results/j50_ladder/plots/survival_curves.pdf \
        ../03_results/rudin_ladder/plots/survival_three_arm.pdf

main.pdf: main.tex $(CHAPTERS) $(FIGS)
	$(LATEX) $(FLAGS) main.tex > /dev/null
	$(LATEX) $(FLAGS) main.tex > /dev/null
	@$(LATEX) $(FLAGS) main.tex | grep -E "^!|Rerun to get" || true
	@echo "built main.pdf ($$(pdfinfo main.pdf 2>/dev/null | awk '/Pages/{print $$2}') pages)"

# Figures are generated from the raw evaluation data, not stored by hand.
figures:
	cd .. && python3 scripts/make_plots.py && python3 scripts/rudin_analyze.py

clean:
	rm -f main.aux main.log main.out main.toc *.log pg*.png

distclean: clean
	rm -f main.pdf

.PHONY: figures clean distclean
