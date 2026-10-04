#!/bin/bash
# EXPLORATORY (PREREG amendment 20): 32B, colour-chosen top-256 heads on photo grids.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
M=qwen2.5-vl-32b-4bit
echo "== P10 dose (k=256) $M $(date -u)"
.venv/bin/python experiments/phase2/p10_objects.py --model $M --prefix "Answer: **" --stage knockout --conds A_img_grid --hk 256 2>&1 | filt; echo "EXIT P10dose $M ${PIPESTATUS[0]}"
echo "EXIT 0 $(date -u)"
