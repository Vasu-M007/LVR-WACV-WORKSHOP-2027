#!/bin/bash
# P10 photo-grid PILOT on practice grids 900-919 (not registered; go/no-go rules in docs/PROGRESS.md, 4 Oct ~02:30 IST)
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
for spec in "internvl3.5-8b|Answer: **" "qwen2.5-vl-7b|Answer:" "gemma3-27b-4bit|Answer: **" "qwen2.5-vl-32b-4bit|Answer: **"; do
  M="${spec%%|*}"; P="${spec#*|}"
  echo "== P10 pilot $M $(date -u)"
  .venv/bin/python experiments/phase2/p10_objects.py --model $M --prefix "$P" --stage behaviour --grids 900-919 --tag pilot 2>&1 | filt; echo "EXIT P10 pilot $M ${PIPESTATUS[0]}"
  case $M in internvl3.5-8b|gemma3-27b-4bit)
    echo "== P10 knockout smoke $M $(date -u)"
    .venv/bin/python experiments/phase2/p10_objects.py --model $M --prefix "$P" --stage knockout --grids 900-901 --limit 2 2>&1 | filt | tail -40; echo "EXIT P10 ko-smoke $M ${PIPESTATUS[0]}";;
  esac
done
echo "EXIT 0 $(date -u)"
