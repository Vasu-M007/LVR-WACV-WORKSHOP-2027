#!/bin/bash
# P16 (PREREG amendment 28): does the over-update ride on the question's address? qwen2.5-vl-32b-4bit. Smoke test first.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python

echo "== smoke $(date -u)"
$PY experiments/escape/p16_interchange.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --grids 0-19 --limit 4 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT smoke $S"
[ "$S" -eq 0 ] || exit 1; rm -f results/qwen2.5-vl-32b-4bit/esc_p16_smoke.jsonl
echo "== p16 $(date -u)"
$PY experiments/escape/p16_interchange.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --grids 680-719 --tag conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p16 $S"
echo "EXIT 0 $(date -u)"
