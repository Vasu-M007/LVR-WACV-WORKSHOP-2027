#!/bin/bash
# Resume of 93_p11_gemma after the VM stopped (4 Oct ~16:07 UTC): same commands; scripts skip items already written.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
PY=.venv/bin/python
echo "== P11a split $(date -u)"
$PY experiments/mechanism/p11_readout.py --model gemma3-27b-4bit --prefix "Answer: **" --stage split --conds L_txt_labelled A_img_grid 2>&1 | filt; echo "EXIT P11a ${PIPESTATUS[0]}"
echo "== P11a record $(date -u)"
$PY experiments/mechanism/p11_readout.py --model gemma3-27b-4bit --prefix "Answer: **" --stage record --conds L_txt_labelled A_img_grid 2>&1 | filt; echo "EXIT P11rec ${PIPESTATUS[0]}"
echo "== P9c $(date -u)"
$PY experiments/phase2/p9c_anchor.py --model gemma3-27b-4bit --prefix "Answer: **" --conds L_txt_labelled 2>&1 | filt; echo "EXIT P9c ${PIPESTATUS[0]}"
echo "EXIT 0 $(date -u)"
