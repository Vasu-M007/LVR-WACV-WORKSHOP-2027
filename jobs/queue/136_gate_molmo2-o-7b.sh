#!/bin/bash
# New-model competence gate (the P17 new-model gate, analysis/p17_gate.py --newmodel) for Molmo2-O-7B (OLMo-3 language
# model; bf16 local copy of allenai/Molmo2-O-7B rev 78441065). Practice grids 0-19, P15 task, labelled text, both prefills.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv-molmo/bin/python
echo "== smoke $(date -u)"
$PY experiments/escape/feature_swap.py --model molmo2-o-7b --prefix 'Answer:' --grids 0-0 --conds L --exp p17_gate_smoke 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT smoke $S"
[ "$S" -eq 0 ] || exit 1
echo "== gate prefix 1 $(date -u)"
$PY experiments/escape/feature_swap.py --model molmo2-o-7b --prefix 'Answer:' --grids 0-19 --conds L --exp p17_gate_prefix1 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT gate prefix 1 $S"
[ "$S" -eq 0 ] || exit 1
echo "== gate prefix 2 $(date -u)"
$PY experiments/escape/feature_swap.py --model molmo2-o-7b --prefix 'Answer: **' --grids 0-19 --conds L --exp p17_gate_prefix2 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT gate prefix 2 $S"
[ "$S" -eq 0 ] || exit 1
echo "== gate 1 $(date -u)"
.venv/bin/python analysis/p17_gate.py --newmodel results/molmo2-o-7b/p17_gate_prefix1.jsonl 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT gate 1 $S"
[ "$S" -eq 0 ] || exit 1
echo "== gate 2 $(date -u)"
.venv/bin/python analysis/p17_gate.py --newmodel results/molmo2-o-7b/p17_gate_prefix2.jsonl 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT gate 2 $S"
[ "$S" -eq 0 ] || exit 1
echo "EXIT 0 $(date -u)"
