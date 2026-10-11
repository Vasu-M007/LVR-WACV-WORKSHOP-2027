#!/bin/bash
# P24 development (candidate; grids 2880-2899): internvl3.5-8b and gemma3-27b-4bit
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python
for spec in "internvl3.5-8b|Answer: **" "gemma3-27b-4bit|Answer: **"; do
  m="${spec%%|*}"; p="${spec#*|}"
  echo "== p24 dev $m $(date -u)"
  $PY experiments/escape/p24_exchange_fields.py --model "$m" --prefix "$p" --grids 2880-2899 --exp p24_dev 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p24 dev $m $S"
  [ "$S" -eq 0 ] || exit 1
  $PY analysis/p24_gate.py "$m" 2>&1 | filt
done
echo "EXIT 0 $(date -u)"
