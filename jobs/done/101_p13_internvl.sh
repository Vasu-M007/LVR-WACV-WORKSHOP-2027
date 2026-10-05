#!/bin/bash
# P13 (PREREG amendment 24): one global operation, internvl3.5-8b. Smoke test on practice grid 0 first.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
PY=.venv/bin/python
echo "== smoke $(date -u)"
$PY experiments/phase2/p13_transforms.py --model internvl3.5-8b --prefix "Answer: **" --stage knockout --grids 0-0 --limit 4 --bs 4 2>&1 | filt | tail -12; S=${PIPESTATUS[0]}
[ "$S" -eq 0 ] || { echo "SMOKE EXIT $S"; exit 1; }
rm -f results/internvl3.5-8b/p13_knockout_smoke.jsonl
echo "== P13 behaviour $(date -u)"
$PY experiments/phase2/p13_transforms.py --model internvl3.5-8b --prefix "Answer: **" --stage behaviour --modes code colour --conds L_txt_labelled A_img_grid 2>&1 | filt; echo "EXIT P13b ${PIPESTATUS[0]}"
echo "== P13 knockout $(date -u)"
$PY experiments/phase2/p13_transforms.py --model internvl3.5-8b --prefix "Answer: **" --stage knockout --modes code --conds L_txt_labelled A_img_grid --bs 16 2>&1 | filt; echo "EXIT P13k ${PIPESTATUS[0]}"
echo "EXIT 0 $(date -u)"
