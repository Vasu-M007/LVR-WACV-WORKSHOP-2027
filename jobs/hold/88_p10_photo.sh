#!/bin/bash
# P10 photo grids, REGISTERED (PREREG amendment 18): fresh grids 400-459. Mechanism models first.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
for spec in "internvl3.5-8b|Answer: **|ko" "gemma3-27b-4bit|Answer: **|ko" "qwen2.5-vl-7b|Answer:|" "qwen2.5-vl-32b-4bit|Answer: **|"; do
  IFS='|' read -r M P KO <<< "$spec"
  echo "== P10 behaviour $M $(date -u)"
  .venv/bin/python experiments/phase2/p10_objects.py --model $M --prefix "$P" --stage behaviour 2>&1 | filt; echo "EXIT P10 behaviour $M ${PIPESTATUS[0]}"
  if [ "$KO" = "ko" ]; then
    echo "== P10 knockout $M $(date -u)"
    .venv/bin/python experiments/phase2/p10_objects.py --model $M --prefix "$P" --stage knockout 2>&1 | filt; echo "EXIT P10 knockout $M ${PIPESTATUS[0]}"
  fi
done
echo "EXIT 0 $(date -u)"
