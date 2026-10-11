#!/bin/bash
# P23 (amendment 34) confirmation: qwen2.5-vl-32b-4bit (P22 not run: development gate failed, addendum 34c)
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python
echo "== p23 behaviour conf $(date -u)"
$PY experiments/transfer/p23_scene_routes.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --split conf --mode behaviour 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23 behaviour conf $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23 routes conf $(date -u)"
$PY experiments/transfer/p23_scene_routes.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --split conf --mode routes --layers 45,51,58 --lstar 51 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23 routes conf $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23 validate $(date -u)"
$PY analysis/p23_validate.py qwen2.5-vl-32b-4bit conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23 validate $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23g behaviour conf $(date -u)"
$PY experiments/escape/p23_tagged_grid.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --grids 2600-2759 --mode behaviour --tag conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23g behaviour conf $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23g routes conf $(date -u)"
$PY experiments/escape/p23_tagged_grid.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --grids 2600-2759 --mode routes --layers 45,51,58 --lstar 51 --tag conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23g routes conf $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23g validate $(date -u)"
$PY analysis/p23g_validate.py qwen2.5-vl-32b-4bit 2600-2759 conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23g validate $S"
[ "$S" -eq 0 ] || exit 1
echo "EXIT 0 $(date -u)"
