#!/bin/bash
# P22 (amendment 33) and P23 (amendment 34) confirmation: gemma3-27b-4bit
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python
echo "== p23 behaviour conf $(date -u)"
$PY experiments/transfer/p23_scene_routes.py --model gemma3-27b-4bit --prefix 'Answer: **' --split conf --mode behaviour 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23 behaviour conf $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23 routes conf $(date -u)"
$PY experiments/transfer/p23_scene_routes.py --model gemma3-27b-4bit --prefix 'Answer: **' --split conf --mode routes --layers 31,37,43 --lstar 37 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23 routes conf $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23 validate $(date -u)"
$PY analysis/p23_validate.py gemma3-27b-4bit conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23 validate $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23g behaviour conf $(date -u)"
$PY experiments/escape/p23_tagged_grid.py --model gemma3-27b-4bit --prefix 'Answer: **' --grids 2600-2759 --mode behaviour --tag conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23g behaviour conf $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23g routes conf $(date -u)"
$PY experiments/escape/p23_tagged_grid.py --model gemma3-27b-4bit --prefix 'Answer: **' --grids 2600-2759 --mode routes --layers 31,37,43 --lstar 37 --tag conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23g routes conf $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23g validate $(date -u)"
$PY analysis/p23g_validate.py gemma3-27b-4bit 2600-2759 conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23g validate $S"
[ "$S" -eq 0 ] || exit 1
echo "== p22 conf $(date -u)"
$PY experiments/escape/p22_fields.py --model gemma3-27b-4bit --prefix 'Answer: **' --grids 2400-2559 --exp p22_conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p22 conf $S"
[ "$S" -eq 0 ] || exit 1
echo "== p22 validate $(date -u)"
$PY analysis/p22_validate.py results/gemma3-27b-4bit/p22_conf.jsonl 2400-2559 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p22 validate $S"
[ "$S" -eq 0 ] || exit 1
echo "EXIT 0 $(date -u)"
