#!/bin/bash
# P10 photo grids on fresh grids 400-459 (PREREG amendment 18): the 32B is REGISTERED (passed the pilot rules);
# Gemma, InternVL and the 7B are EXPLORATORY (excluded by the pilot rules), same design and analysis.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
echo "== P10 knockout smoke qwen2.5-vl-32b-4bit (practice grids) $(date -u)"
.venv/bin/python experiments/phase2/p10_objects.py --model qwen2.5-vl-32b-4bit --stage knockout --grids 900-901 --limit 2 2>&1 | filt | grep -v "^<\|^Answer\|^[A-Z0-9a-z]" | tail -30; S=${PIPESTATUS[0]}
[ "$S" -eq 0 ] || { echo "SMOKE EXIT $S"; exit 1; }
for spec in "qwen2.5-vl-32b-4bit|Answer: **|ko" "gemma3-27b-4bit|Answer: **|ko" "internvl3.5-8b|Answer: **|ko" "qwen2.5-vl-7b|Answer:|"; do
  IFS='|' read -r M P KO <<< "$spec"
  echo "== P10 behaviour $M $(date -u)"
  .venv/bin/python experiments/phase2/p10_objects.py --model $M --prefix "$P" --stage behaviour 2>&1 | filt; echo "EXIT P10 behaviour $M ${PIPESTATUS[0]}"
  if [ "$KO" = "ko" ]; then
    echo "== P10 knockout $M $(date -u)"
    .venv/bin/python experiments/phase2/p10_objects.py --model $M --prefix "$P" --stage knockout 2>&1 | filt; echo "EXIT P10 knockout $M ${PIPESTATUS[0]}"
  fi
done
echo "EXIT 0 $(date -u)"
