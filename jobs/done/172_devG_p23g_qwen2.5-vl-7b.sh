#!/bin/bash
# P23 arm G development (tagged grids 2560-2599): qwen2.5-vl-7b
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python
echo "== p23g smoke $(date -u)"
$PY experiments/escape/p23_tagged_grid.py --model qwen2.5-vl-7b --prefix 'Answer:' --grids 2560-2599 --mode routes --layers 20,22,25 --lstar 22 --limit 2 --bs 2 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23g smoke $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23g behaviour dev $(date -u)"
$PY experiments/escape/p23_tagged_grid.py --model qwen2.5-vl-7b --prefix 'Answer:' --grids 2560-2599 --mode behaviour --tag dev 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23g behaviour dev $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23g routes dev $(date -u)"
$PY experiments/escape/p23_tagged_grid.py --model qwen2.5-vl-7b --prefix 'Answer:' --grids 2560-2599 --mode routes --layers 20,22,25 --lstar 22 --tag dev 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23g routes dev $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23g gate $(date -u)"
$PY analysis/p23g_gate.py qwen2.5-vl-7b dev 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23g gate $S"
[ "$S" -eq 0 ] || exit 1
echo "EXIT 0 $(date -u)"
