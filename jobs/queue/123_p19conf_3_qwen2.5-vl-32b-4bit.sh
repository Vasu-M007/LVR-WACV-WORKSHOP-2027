#!/bin/bash
# P19 confirmation (amendment 30; fresh grids 2000-2159): qwen2.5-vl-32b-4bit, layer 51
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python
echo "== smoke $(date -u)"
$PY experiments/escape/p19_image_routes.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --grids 1960-1999 --layers 45,51,58 --self_layers 0,51 --limit 8 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT smoke $S"
[ "$S" -eq 0 ] || exit 1
echo "== validate smoke $(date -u)"
$PY analysis/p19_validate.py results/qwen2.5-vl-32b-4bit/p19_routes_smoke.jsonl --grids 1960-1999 --partial 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT validate smoke $S"
[ "$S" -eq 0 ] || exit 1
echo "== confirmation $(date -u)"
$PY experiments/escape/p19_image_routes.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --grids 2000-2159 --layers 45,51,58 --self_layers 0,51 --tag conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT confirmation $S"
[ "$S" -eq 0 ] || exit 1
echo "== validate $(date -u)"
$PY analysis/p19_validate.py results/qwen2.5-vl-32b-4bit/p19_routes_conf.jsonl --grids 2000-2159 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT validate $S"
[ "$S" -eq 0 ] || exit 1
echo "EXIT 0 $(date -u)"
