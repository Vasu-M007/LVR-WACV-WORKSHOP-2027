#!/bin/bash
# P10h (PREREG amendment 19): 32B head selection on colour grids 220-249, then colour-selected heads on photo grids.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
M=qwen2.5-vl-32b-4bit
echo "== P3e selection $M $(date -u)"
.venv/bin/python experiments/mechanism/p3e_heads.py --model $M --prefix "Answer: **" --grids 220-249 --sel-max 249 --ks 16 64 --bs 8 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT P3e-sel $M $S"
[ "$S" -eq 0 ] || exit 1
echo "== P10 head runs $M $(date -u)"
.venv/bin/python experiments/phase2/p10_objects.py --model $M --prefix "Answer: **" --stage knockout --conds A_img_grid 2>&1 | filt; echo "EXIT P10h $M ${PIPESTATUS[0]}"
echo "EXIT 0 $(date -u)"
