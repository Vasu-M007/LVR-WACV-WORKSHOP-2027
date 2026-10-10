#!/bin/bash
# P20b development rerun (practice grids 1820-1839): InternVL with the revised defaults (1024 new tokens for every
# generating arm; image condition; 3-operation histories; arms silent, cot, ledger, oracle). The 256-token run is kept
# as results/internvl3.5-8b/p20b_dev.jsonl (every generating arm hit the limit).
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python
echo "== p20b $(date -u)"
$PY experiments/escape/p20_ledger.py --model internvl3.5-8b --prefix 'Answer: **' --grids 1820-1839 --exp p20b_dev2 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p20b $S"
[ "$S" -eq 0 ] || exit 1
echo "EXIT 0 $(date -u)"
