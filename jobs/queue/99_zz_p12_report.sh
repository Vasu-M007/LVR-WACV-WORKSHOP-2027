#!/bin/bash
# After the 32B P12 run (amendment 23): all registered analyses (results/phase2_report.txt, results/p12_summary.json), P12 figures and tables.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD
PY=.venv/bin/python
echo "== analysis $(date -u)"
$PY analysis/analyse_phase2.py > logs/analysis_full_last.txt 2>&1; echo "EXIT analysis $?"
sed -n '/^P12:/,$p' results/phase2_report.txt | grep -E "^## |\[|=> |positive control|layer-0" > logs/p12_decisions.txt
cat logs/p12_decisions.txt
echo "== figures $(date -u)"
$PY figures/make_figures.py p12 p12colour 2>&1 | tail -3
$PY figures/make_tables.py > /dev/null 2>&1; echo "EXIT tables $?"
cp figures/fig_p12_code.pdf figures/fig_p12_colour.pdf paper/figs/
sed -E 's/& -([0-9])/\& $-$\1/g' figures/table_p12.tex > paper/table_p12.tex
sed -E 's/& -([0-9])/\& $-$\1/g' figures/table_summary.tex > paper/table_summary.tex
echo "== paper $(date -u)"
(cd paper && for f in main supplementary; do pdflatex -interaction=nonstopmode $f.tex > /dev/null; bibtex $f > /dev/null 2>&1; pdflatex -interaction=nonstopmode $f.tex > /dev/null; pdflatex -interaction=nonstopmode $f.tex > /dev/null; pdfinfo $f.pdf | grep Pages; done)
PYTHONPATH=$PWD timeout 1500 $PY paper/verify_paper.py 2>&1 | tail -6
echo "EXIT 0 $(date -u)"
