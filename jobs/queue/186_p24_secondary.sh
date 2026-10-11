#!/bin/bash
# P24 secondary models (amendment 35): development gate, then confirmation only if the labelled-text gate passes
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python
for spec in "qwen2.5-vl-7b|Answer:" "qwen2.5-vl-32b-4bit|Answer: **"; do
  m="${spec%%|*}"; p="${spec#*|}"
  echo "== p24 dev $m $(date -u)"
  $PY experiments/escape/p24_exchange_fields.py --model "$m" --prefix "$p" --grids 2880-2899 --exp p24_dev 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p24 dev $m $S"
  [ "$S" -eq 0 ] || exit 1
  $PY analysis/p24_gate.py "$m" 2>&1 | tee logs/p24_gate_$m.txt | filt
  if grep -q "GATE L: PASS" logs/p24_gate_$m.txt; then
    echo "== p24 conf $m $(date -u)"
    $PY experiments/escape/p24_exchange_fields.py --model "$m" --prefix "$p" --grids 2760-2879 --exp p24_conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p24 conf $m $S"
    [ "$S" -eq 0 ] || exit 1
    $PY analysis/p24_validate.py results/$m/p24_conf.jsonl 2760-2879 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT p24 validate $m $S"
    [ "$S" -eq 0 ] || exit 1
  else
    echo "GATE FAILED for $m: no P24 confirmation (amendment 35)"
  fi
done
echo "EXIT 0 $(date -u)"
