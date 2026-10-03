# P8 stated vs traced updates (PREREG amendment 15): four models, smoke test on pilot grids first, then the full run.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
for spec in "internvl3.5-8b|Answer: **" "qwen2.5-vl-7b|Answer:" "gemma3-27b-4bit|Answer: **" "qwen2.5-vl-32b-4bit|Answer: **"; do
  M="${spec%%|*}"; P="${spec#*|}"
  echo "== P8 smoke $M $(date -u)"
  .venv/bin/python experiments/phase2/p8_paint.py --model $M --prefix "$P" --grids 0-1 --limit 10 2>&1 | filt | tail -4; S=${PIPESTATUS[0]}
  [ "$S" -eq 0 ] || { echo "SMOKE EXIT $S"; exit 1; }
  echo "== P8 full $M $(date -u)"
  .venv/bin/python experiments/phase2/p8_paint.py --model $M --prefix "$P" 2>&1 | filt; echo "EXIT P8 $M ${PIPESTATUS[0]}"
done
echo "EXIT 0 $(date -u)"
