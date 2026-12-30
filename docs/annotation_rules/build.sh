#!/bin/sh
# Build rules.pdf from rules.md (needs pandoc and tectonic).
cd "$(dirname "$0")" || exit 1
pandoc rules.md -o rules.pdf --pdf-engine=tectonic -H style.tex \
  -V geometry:margin=1.7cm -V papersize=a4 -V fontsize=10pt -V documentclass=article -V colorlinks=false
[ -s rules.pdf ] && shasum -a 256 rules.md > rules.pdf.source
