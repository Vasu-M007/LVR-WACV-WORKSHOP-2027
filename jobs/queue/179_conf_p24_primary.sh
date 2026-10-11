#!/bin/bash
# P24 confirmation (amendment 35; grids 2760-2879): InternVL3.5-8B and Gemma-3-27B (primary)
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python
for spec in "internvl3.5-8b|Answer: **" "gemma3-27b-4bit|Answer: **"; do
  m="${spec%%|*}"; p="${spec#*|}"
  echo "== p24 conf $m $(date -u)"
  $PY experiments/escape/p24_exchange_fields.py --model "$m" --prefix "$p" --grids 2760-2879 --exp p24_conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p24 conf $m $S"
  [ "$S" -eq 0 ] || exit 1
  $PY analysis/p24_validate.py results/$m/p24_conf.jsonl 2760-2879 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p24 validate $m $S"
  [ "$S" -eq 0 ] || exit 1
done
echo "EXIT 0 $(date -u)"
