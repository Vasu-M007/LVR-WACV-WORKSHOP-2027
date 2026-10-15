#!/bin/bash
# Regenerates every output of the 11-12 Oct upgrade (P22, P23, P24) from the committed result files, copies figures and
# tables into paper/, rebuilds the PDFs and runs the verifier and the submission checker. CPU only; run from the
# repository root after a confirmation job has finished and its validator passed. Registered analyses are run without
# --dry, so results/*_report.txt and *_registered.json are rewritten (deterministic: bootstrap seed 0).
set -e
cd "$(dirname "$0")/.."
# Usage: tools/refresh_upgrade_outputs.sh MODEL [MODEL ...]   (the models whose confirmation runs are complete)
# Never analyse a file that a running job is still writing (that would also be an unplanned interim look): refuse if a
# listed model has a job in jobs/running/. Figure scripts that read raw rows use only models in the registered outputs.
MODELS="$*"
[ -n "$MODELS" ] || { echo "usage: $0 MODEL [MODEL ...]"; exit 1; }
for m in $MODELS; do
  if ls jobs/running 2>/dev/null | grep -q -- "$m"; then echo "a job for $m is running ($(ls jobs/running)); refusing"; exit 1; fi
done
export PYTHONPATH=$PWD
PY="nice -n 19 .venv/bin/python"   # low priority: a GPU job may be preprocessing on the CPU
$PY analysis/p22_analysis.py p22_conf $MODELS
$PY analysis/p23_analysis.py conf $MODELS
$PY analysis/p23_addendum.py conf $MODELS
P24M="$MODELS"   # job 186 writes the 7B's and the 32B's P24 files; leave them out while it runs
if ls jobs/running 2>/dev/null | grep -q p24_secondary; then P24M=$(echo $MODELS | tr ' ' '\n' | grep -v -E 'qwen2.5-vl-(7b|32b-4bit)' | tr '\n' ' '); fi
$PY analysis/p24_analysis.py p24_conf $P24M
$PY analysis/p23_posthoc.py $MODELS > /dev/null
$PY figures/make_figures_upgrade.py joint where
cp figures/fig_joint.pdf figures/fig_where.pdf paper/figs/
$PY figures/make_figures_supp.py p16 p23obj p24 knockmap > /dev/null   # supplement figures that read result files
for f in figS_p16 figS_p23obj figS_p24 figS_knockmap; do cp figures/$f.pdf paper/figs/; done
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
