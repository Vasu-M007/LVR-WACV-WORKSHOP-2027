#!/bin/bash
# P21 CLEVR development (30 development scenes): qwen2.5-vl-32b-4bit
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python
echo "== smoke p21 $(date -u)"
$PY experiments/transfer/p21_clevr.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --split dev --limit 4 --exp p21_dev 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT smoke p21 $S"
[ "$S" -eq 0 ] || exit 1
echo "== p21 $(date -u)"
$PY experiments/transfer/p21_clevr.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --split dev --exp p21_dev 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p21 $S"
[ "$S" -eq 0 ] || exit 1
echo "EXIT 0 $(date -u)"
