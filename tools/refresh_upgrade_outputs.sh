#!/bin/bash
# Regenerates every output of the 11-12 Oct upgrade (P22, P23, P24) from the committed result files, copies figures and
# tables into paper/, rebuilds the PDFs and runs the verifier and the submission checker. CPU only; run from the
# repository root after a confirmation job has finished and its validator passed. Registered analyses are run without
# --dry, so results/*_report.txt and *_registered.json are rewritten (deterministic: bootstrap seed 0).
set -e
cd "$(dirname "$0")/.."
# never analyse a result file that a running job is still writing (that would also be an unplanned interim look)
if [ -n "$(ls -A jobs/running 2>/dev/null)" ]; then echo "a job is running ($(ls jobs/running)); refusing"; exit 1; fi
export PYTHONPATH=$PWD
PY=.venv/bin/python
$PY analysis/p22_analysis.py p22_conf
$PY analysis/p23_analysis.py conf
$PY analysis/p23_addendum.py conf
$PY analysis/p24_analysis.py p24_conf
$PY analysis/p23_posthoc.py > /dev/null
$PY figures/make_figures_upgrade.py joint where
cp figures/fig_joint.pdf figures/fig_where.pdf paper/figs/
$PY figures/make_teaser_c.py > /dev/null
(cd paper/figs && pdflatex -interaction=nonstopmode fig1_teaser > /dev/null)
$PY figures/make_table_s_p22_p23.py
$PY figures/make_table_p15.py > /dev/null
$PY - <<'EOF'
import re
t = open("figures/table_p15.tex").read()
open("paper/table_p15.tex", "w").write(re.sub(r'(?<=[ /&(])-(?=\.\d)', '$-$', t))
EOF
bash paper/build_submission.sh
$PY paper/verify_paper.py | tail -4
$PY paper/check_submission.py | tail -1
