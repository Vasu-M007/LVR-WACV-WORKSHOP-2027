#!/bin/bash
# P22/P23 development (development pairs / practice-style grids 2300-2319): qwen2.5-vl-32b-4bit
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python
echo "== p23 behaviour dev $(date -u)"
$PY experiments/transfer/p23_scene_routes.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --split dev --mode behaviour 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23 behaviour dev $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23 routes dev $(date -u)"
$PY experiments/transfer/p23_scene_routes.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --split dev --mode routes --layers 45,51,58 --lstar 51 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23 routes dev $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23 gate $(date -u)"
$PY analysis/p23_gate.py qwen2.5-vl-32b-4bit dev 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23 gate $S"
[ "$S" -eq 0 ] || exit 1
echo "== p22 dev $(date -u)"
$PY experiments/escape/p22_fields.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --grids 2300-2319 --exp p22_dev 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p22 dev $S"
[ "$S" -eq 0 ] || exit 1
echo "EXIT 0 $(date -u)"
