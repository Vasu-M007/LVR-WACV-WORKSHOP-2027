#!/bin/bash
# Builds main.pdf and supplementary.pdf, then the single submission PDF the CFP asks for: the 8-page body, the
# references, then the supplement ("supplementary material, if any, should be placed after the references").
# The separate PDFs are kept as build artifacts. Run from the repository root; then run paper/check_submission.py.
set -e
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode main > /dev/null; bibtex main > /dev/null; pdflatex -interaction=nonstopmode main > /dev/null
pdflatex -interaction=nonstopmode main > /dev/null
pdflatex -interaction=nonstopmode supplementary > /dev/null; bibtex supplementary > /dev/null
pdflatex -interaction=nonstopmode supplementary > /dev/null; pdflatex -interaction=nonstopmode supplementary > /dev/null
pdfunite main.pdf supplementary.pdf LVR_WACV_SUBMISSION_2027.pdf
echo "built main.pdf ($(pdfinfo main.pdf | awk '/^Pages/{print $2}') pages), supplementary.pdf ($(pdfinfo supplementary.pdf | awk '/^Pages/{print $2}') pages), LVR_WACV_SUBMISSION_2027.pdf ($(pdfinfo LVR_WACV_SUBMISSION_2027.pdf | awk '/^Pages/{print $2}') pages, $(du -h LVR_WACV_SUBMISSION_2027.pdf | cut -f1))"
