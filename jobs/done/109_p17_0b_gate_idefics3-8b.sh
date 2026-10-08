#!/bin/bash
# P17 competence gate (docs/RETHINK_2026_10_08.md section 5) for a further candidate model: idefics3-8b (Llama-3.1 LM).
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python

echo "== smoke $(date -u)"
$PY experiments/escape/p17_split.py --model idefics3-8b --prefix 'Answer: **' --grids 0-1 --sets 0-1 --limit 2 --exp p17_gate 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT smoke $S"
[ "$S" -eq 0 ] || exit 1; rm -f results/idefics3-8b/p17_gate_smoke.jsonl
$PY experiments/escape/feature_swap.py --model idefics3-8b --prefix Answer: --grids 0-19 --conds L --exp p17_gate_prefix1 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT gate 1 $S"
[ "$S" -eq 0 ] || exit 1
$PY experiments/escape/feature_swap.py --model idefics3-8b --prefix 'Answer: **' --grids 0-19 --conds L --exp p17_gate_prefix2 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT gate 2 $S"
[ "$S" -eq 0 ] || exit 1
echo "EXIT 0 $(date -u)"
