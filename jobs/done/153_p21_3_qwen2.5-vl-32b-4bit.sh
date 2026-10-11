#!/bin/bash
# P21 confirmation (PREREG amendment 32; 120 CLEVR confirmation scenes): qwen2.5-vl-32b-4bit
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python
echo "== confirmation $(date -u)"
$PY experiments/transfer/p21_clevr.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --split conf --exp p21_conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT confirmation $S"
[ "$S" -eq 0 ] || exit 1
echo "== validate $(date -u)"
$PY analysis/p21_validate.py results/qwen2.5-vl-32b-4bit/p21_conf.jsonl conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT validate $S"
[ "$S" -eq 0 ] || exit 1
echo "EXIT 0 $(date -u)"
