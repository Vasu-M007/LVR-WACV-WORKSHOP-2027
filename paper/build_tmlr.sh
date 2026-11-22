#!/bin/bash
# Build the TMLR submission (main text + references + appendix in one PDF): paper/main.pdf -> paper/LVR_TMLR_SUBMISSION.pdf
set -e
cd "$(dirname "$0")"
rm -f main.aux main.bbl main.blg main.out
pdflatex -interaction=nonstopmode main > build_tmlr.log
bibtex main >> build_tmlr.log
pdflatex -interaction=nonstopmode main >> build_tmlr.log
pdflatex -interaction=nonstopmode main >> build_tmlr.log
if grep -q "^!" main.log; then grep "^!" main.log; exit 1; fi
if grep -q "Warning.*undefined" main.log; then grep "Warning.*undefined" main.log; exit 1; fi
cp main.pdf LVR_TMLR_SUBMISSION.pdf
pdfinfo LVR_TMLR_SUBMISSION.pdf | grep Pages
