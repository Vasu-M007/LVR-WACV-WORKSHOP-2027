#!/bin/bash
# P9b (PREREG amendment 17): the P9 prefaces at the other position (text arm: after the state; image arm: before the image)
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
for spec in "internvl3.5-8b|Answer: **" "qwen2.5-vl-7b|Answer:" "gemma3-27b-4bit|Answer: **" "qwen2.5-vl-32b-4bit|Answer: **"; do
  M="${spec%%|*}"; P="${spec#*|}"
  echo "== P9b smoke $M $(date -u)"
  .venv/bin/python experiments/phase2/p9b_position.py --model $M --prefix "$P" --grids 0-1 --limit 4 2>&1 | filt | tail -40; S=${PIPESTATUS[0]}
  [ "$S" -eq 0 ] || { echo "SMOKE EXIT $S"; exit 1; }
  echo "== P9b full $M $(date -u)"
  .venv/bin/python experiments/phase2/p9b_position.py --model $M --prefix "$P" 2>&1 | filt; echo "EXIT P9b $M ${PIPESTATUS[0]}"
done
echo "EXIT 0 $(date -u)"
