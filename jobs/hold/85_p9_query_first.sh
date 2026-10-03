# P9 question known before the swaps (PREREG amendment 16): four models, smoke on pilot grids first.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
for spec in "internvl3.5-8b|Answer: **" "qwen2.5-vl-7b|Answer:" "gemma3-27b-4bit|Answer: **" "qwen2.5-vl-32b-4bit|Answer: **"; do
  M="${spec%%|*}"; P="${spec#*|}"
  echo "== P9 smoke $M $(date -u)"
  .venv/bin/python experiments/phase2/p9_query_first.py --model $M --prefix "$P" --grids 0-1 --limit 4 2>&1 | filt | tail -3; S=${PIPESTATUS[0]}
  [ "$S" -eq 0 ] || { echo "SMOKE EXIT $S"; exit 1; }
  echo "== P9 full $M $(date -u)"
  .venv/bin/python experiments/phase2/p9_query_first.py --model $M --prefix "$P" 2>&1 | filt; echo "EXIT P9 $M ${PIPESTATUS[0]}"
done
echo "EXIT 0 $(date -u)"
