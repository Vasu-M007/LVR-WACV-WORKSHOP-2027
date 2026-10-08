#!/bin/bash
# P17 (PREREG amendment 29): one source per object, or one per feature? qwen2.5-vl-32b-4bit. Smoke tests first.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python

echo "== smoke $(date -u)"
$PY experiments/escape/p17_split.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --grids 0-1 --sets 0-1 --limit 3 --exp p17_conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT smoke $S"
[ "$S" -eq 0 ] || exit 1; rm -f results/qwen2.5-vl-32b-4bit/p17_conf_smoke.jsonl
$PY experiments/escape/p17_interchange.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --grids 0-19 --limit 2 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT smoke interchange $S"
[ "$S" -eq 0 ] || exit 1; rm -f results/qwen2.5-vl-32b-4bit/p17_interchange_smoke.jsonl
echo "== behaviour $(date -u)"
$PY experiments/escape/p17_split.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --grids 720-759 --sets 1120-1239 --exp p17_conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT behaviour $S"
[ "$S" -eq 0 ] || exit 1
echo "== interchange $(date -u)"
$PY experiments/escape/p17_interchange.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --grids 720-759 --tag conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT interchange $S"
[ "$S" -eq 0 ] || exit 1
echo "== written $(date -u)"
$PY experiments/escape/p17_split.py --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' --grids 720-759 --written 40 --exp p17_conf 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT written $S"
[ "$S" -eq 0 ] || exit 1
echo "EXIT 0 $(date -u)"
