#!/bin/bash
# P12 (PREREG amendment 22): address interchange at the question, gemma3-27b-4bit. Smoke test on practice grids 0-1 first, then the registered run.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
PY=.venv/bin/python
echo "== smoke $(date -u)"
$PY experiments/mechanism/p12_address.py --model gemma3-27b-4bit --prefix "Answer: **" --modes code --conds L_txt_labelled A_img_grid --grids 0-1 --limit 2 --bs 2 --check 2>&1 | filt | tail -30; S=${PIPESTATUS[0]}
[ "$S" -eq 0 ] || { echo "SMOKE EXIT $S"; exit 1; }
rm -f results/gemma3-27b-4bit/p12_address_smoke.jsonl
echo "== P12 $(date -u)"
$PY experiments/mechanism/p12_address.py --model gemma3-27b-4bit --prefix "Answer: **" --modes code --conds L_txt_labelled A_img_grid --bs 8 2>&1 | filt; echo "EXIT P12 ${PIPESTATUS[0]}"
echo "EXIT 0 $(date -u)"
