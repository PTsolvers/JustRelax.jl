# Build every tikz/<name>.tex into ../src/assets/<name>.svg.
# Requires lualatex and dvisvgm.

ASSETS := ../src/assets
SVGS   := $(patsubst tikz/%.tex,$(ASSETS)/%.svg,$(filter-out tikz/jrstyle.tex,$(wildcard tikz/*.tex)))

all: $(SVGS)

$(ASSETS)/%.svg: tikz/%.tex tikz/jrstyle.tex
	cd tikz && lualatex --interaction=nonstopmode --halt-on-error --output-format=dvi $*.tex
	dvisvgm --no-fonts --exact-bbox --output=$@ tikz/$*.dvi

clean:
	rm -f tikz/*.aux tikz/*.log tikz/*.dvi

.PHONY: all clean
