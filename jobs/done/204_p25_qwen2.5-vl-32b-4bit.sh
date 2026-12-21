#!/bin/bash
# P25 (amendment 36): development gate, then confirmation: qwen2.5-vl-32b-4bit (L* = 51, frozen from P19)
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python
for SPLIT in dev conf; do
  echo "== p25 behaviour $SPLIT $(date -u)"
  $PY experiments/transfer/p25_factorial.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --split $SPLIT --mode behaviour 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p25 behaviour $SPLIT $S"
  [ "$S" -eq 0 ] || exit 1
  echo "== p25 routes $SPLIT $(date -u)"
  $PY experiments/transfer/p25_factorial.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --split $SPLIT --mode routes --lstar 51 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p25 routes $SPLIT $S"
  [ "$S" -eq 0 ] || exit 1
  echo "== p25 validate $SPLIT $(date -u)"
  $PY analysis/p25_validate.py qwen2.5-vl-32b-4bit $SPLIT 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p25 validate $SPLIT $S"
  [ "$S" -eq 0 ] || exit 1
  if [ "$SPLIT" = dev ]; then
    echo "== p25 gate $(date -u)"
    $PY analysis/p25_analysis.py qwen2.5-vl-32b-4bit gate 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p25 gate $S"
    [ "$S" -eq 0 ] || exit 1
  fi
done
echo "EXIT 0 $(date -u)"
