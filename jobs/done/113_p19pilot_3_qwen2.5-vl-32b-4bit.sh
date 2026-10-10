#!/bin/bash
# P19 pilot (amendment 30, practice grids only): qwen2.5-vl-32b-4bit
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python
echo "== smoke $(date -u)"
$PY experiments/escape/p19_image_routes.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --grids 1920-1939 --pilot --limit 2 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT smoke $S"
[ "$S" -eq 0 ] || exit 1
rm -f results/qwen2.5-vl-32b-4bit/p19_routes_smoke.jsonl
echo "== gate $(date -u)"
$PY experiments/escape/p17_split.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --grids 1900-1919 --conds A --families S --exp p19_gate 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT gate $S"
[ "$S" -eq 0 ] || exit 1
echo "== calibration $(date -u)"
$PY experiments/escape/p19_image_routes.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --grids 1920-1939 --pilot --tag pilot 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT calibration $S"
[ "$S" -eq 0 ] || exit 1
echo "EXIT 0 $(date -u)"
