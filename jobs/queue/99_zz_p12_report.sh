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
echo "EXIT 0 $(date -u)"
