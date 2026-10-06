#!/bin/bash
# P15 (PREREG amendment 27): feature-blind updates; qwen2.5-vl-32b-4bit. Smoke test on practice grid 0 first.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }
PY=.venv/bin/python

echo "== smoke $(date -u)"
$PY experiments/escape/feature_swap.py --grids 0-0 --conds L --no_readback --exp esc_feature_smoke --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT smoke $S"
[ "$S" -eq 0 ] || exit 1; rm -f results/qwen2.5-vl-32b-4bit/esc_feature_smoke.jsonl
echo "== feature $(date -u)"
$PY experiments/escape/feature_swap.py --grids 580-619 --exp esc_feature_conf --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT feature $S"
echo "== feature_word $(date -u)"
$PY experiments/escape/feature_swap.py --grids 580-619 --mode word --conds L --exp esc_feature_word_conf --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT feature_word $S"
echo "== ctl $(date -u)"
$PY experiments/escape/feature_controls.py --grids 580-619 --conds L --parts probe ko --exp esc_featctl_conf --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT ctl $S"
echo "== wording $(date -u)"
$PY experiments/escape/feature_controls.py --grids 580-619 --conds L --parts wording --exp esc_featwording_conf --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT wording $S"
echo "== novel $(date -u)"
$PY experiments/escape/feature_controls.py --grids 580-619 --conds L --parts novel --exp esc_featnovel_conf --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT novel $S"
echo "== mention $(date -u)"
$PY experiments/escape/feature_controls.py --grids 580-619 --conds L --parts mention --exp esc_featmention_conf --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT mention $S"
echo "== conj $(date -u)"
$PY experiments/escape/feature_controls.py --grids 580-619 --conds L --parts conj --exp esc_featconj_conf --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT conj $S"
echo "== boxes $(date -u)"
$PY experiments/escape/boxes_swap.py --sets 1000-1119 --exp esc_boxes_conf --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT boxes $S"
echo "== people $(date -u)"
$PY experiments/escape/people_swap.py --sets 1000-1119 --exp esc_people_conf --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT people $S"
echo "== photoframe $(date -u)"
$PY experiments/escape/photoframe_swap.py --grids 640-679 --exp esc_photoframe_conf --model qwen2.5-vl-32b-4bit --prefix 'Answer: **' 2>&1 | filt; S=${PIPESTATUS[0]}; echo "EXIT photoframe $S"
echo "EXIT 0 $(date -u)"
