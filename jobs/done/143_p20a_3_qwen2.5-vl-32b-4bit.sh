#!/bin/bash
# P20a confirmation (PREREG amendment 31; fresh grids 2200-2259): qwen2.5-vl-32b-4bit
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python
echo "== smoke $(date -u)"
$PY experiments/escape/p20_joint.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --grids 1840-1841 --limit 6 --exp p20a_conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT smoke $S"
[ "$S" -eq 0 ] || exit 1
echo "== confirmation $(date -u)"
$PY experiments/escape/p20_joint.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --grids 2200-2259 --exp p20a_conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT confirmation $S"
[ "$S" -eq 0 ] || exit 1
echo "== validate $(date -u)"
$PY analysis/p20a_validate.py results/qwen2.5-vl-32b-4bit/p20a_conf.jsonl 2200-2259 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT validate $S"
[ "$S" -eq 0 ] || exit 1
echo "EXIT 0 $(date -u)"
