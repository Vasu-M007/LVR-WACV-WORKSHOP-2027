#!/bin/bash
# P12 in the 32B (PREREG amendment 23): labelled text, code answers. Smoke test on practice grids 0-1 first.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
PY=.venv/bin/python
echo "== smoke $(date -u)"
$PY experiments/mechanism/p12_address.py --model qwen2.5-vl-32b-4bit --prefix "Answer: **" --modes code --conds L_txt_labelled --grids 0-1 --limit 2 --bs 2 --check 2>&1 | filt | tail -30; S=${PIPESTATUS[0]}
[ "$S" -eq 0 ] || { echo "SMOKE EXIT $S"; exit 1; }
rm -f results/qwen2.5-vl-32b-4bit/p12_address_smoke.jsonl
echo "== P12 $(date -u)"
$PY experiments/mechanism/p12_address.py --model qwen2.5-vl-32b-4bit --prefix "Answer: **" --modes code --conds L_txt_labelled --bs 8 2>&1 | filt; echo "EXIT P12 ${PIPESTATUS[0]}"
echo "EXIT 0 $(date -u)"
