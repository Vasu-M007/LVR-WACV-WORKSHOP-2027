#!/bin/bash
# P23 arm G development (tagged grids 2560-2599): gemma3-27b-4bit
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python
echo "== p23g smoke $(date -u)"
$PY experiments/escape/p23_tagged_grid.py --model gemma3-27b-4bit --prefix 'Answer: **' --grids 2560-2599 --mode routes --layers 31,37,43 --lstar 37 --limit 2 --bs 2 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23g smoke $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23g behaviour dev $(date -u)"
$PY experiments/escape/p23_tagged_grid.py --model gemma3-27b-4bit --prefix 'Answer: **' --grids 2560-2599 --mode behaviour --tag dev 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23g behaviour dev $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23g routes dev $(date -u)"
$PY experiments/escape/p23_tagged_grid.py --model gemma3-27b-4bit --prefix 'Answer: **' --grids 2560-2599 --mode routes --layers 31,37,43 --lstar 37 --tag dev 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23g routes dev $S"
[ "$S" -eq 0 ] || exit 1
echo "== p23g gate $(date -u)"
$PY analysis/p23g_gate.py gemma3-27b-4bit dev 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p23g gate $S"
[ "$S" -eq 0 ] || exit 1
echo "EXIT 0 $(date -u)"
