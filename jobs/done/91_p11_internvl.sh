#!/bin/bash
# P11a / P11b / P9c (PREREG amendment 21): internvl3.5-8b. Smoke tests on practice grid 0 first, then the registered runs.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
PY=.venv/bin/python
echo "== smoke $(date -u)"
$PY experiments/mechanism/p11_readout.py --model internvl3.5-8b --prefix "Answer: **" --stage split --conds L_txt_labelled A_img_grid --grids 0-0 --limit 2 2>&1 | filt | tail -30; S=${PIPESTATUS[0]}
[ "$S" -eq 0 ] || { echo "SMOKE EXIT $S"; exit 1; }
rm -f results/internvl3.5-8b/p11_split_smoke.jsonl
echo "== P11a split $(date -u)"
$PY experiments/mechanism/p11_readout.py --model internvl3.5-8b --prefix "Answer: **" --stage split --conds L_txt_labelled A_img_grid 2>&1 | filt; echo "EXIT P11a ${PIPESTATUS[0]}"
echo "== P11a record $(date -u)"
$PY experiments/mechanism/p11_readout.py --model internvl3.5-8b --prefix "Answer: **" --stage record --conds L_txt_labelled A_img_grid 2>&1 | filt; echo "EXIT P11rec ${PIPESTATUS[0]}"
echo "== P11b colour steps $(date -u)"
$PY experiments/mechanism/p3f_pointer.py --model internvl3.5-8b --prefix "Answer: **" --mode colour --conds L_txt_labelled 2>&1 | filt; echo "EXIT P11b ${PIPESTATUS[0]}"
echo "== P9c $(date -u)"
$PY experiments/phase2/p9c_anchor.py --model internvl3.5-8b --prefix "Answer: **" --conds A_img_grid 2>&1 | filt; echo "EXIT P9c ${PIPESTATUS[0]}"
echo "EXIT 0 $(date -u)"
