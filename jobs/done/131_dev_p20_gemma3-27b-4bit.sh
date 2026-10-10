#!/bin/bash
# P20a/P20b development (practice grids 1800-1839): gemma3-27b-4bit
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python
echo "== smoke p20a $(date -u)"
$PY experiments/escape/p20_joint.py --model gemma3-27b-4bit --prefix 'Answer: **' --grids 1800-1801 --limit 6 --exp p20a_dev 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT smoke p20a $S"
[ "$S" -eq 0 ] || exit 1
echo "== p20a $(date -u)"
$PY experiments/escape/p20_joint.py --model gemma3-27b-4bit --prefix 'Answer: **' --grids 1800-1819 --exp p20a_dev 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p20a $S"
[ "$S" -eq 0 ] || exit 1
echo "== smoke p20b $(date -u)"
$PY experiments/escape/p20_ledger.py --model gemma3-27b-4bit --prefix 'Answer: **' --grids 1820-1821 --limit 2 --exp p20b_dev 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT smoke p20b $S"
[ "$S" -eq 0 ] || exit 1
echo "== p20b $(date -u)"
$PY experiments/escape/p20_ledger.py --model gemma3-27b-4bit --prefix 'Answer: **' --grids 1820-1839 --exp p20b_dev 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p20b $S"
[ "$S" -eq 0 ] || exit 1
echo "EXIT 0 $(date -u)"
