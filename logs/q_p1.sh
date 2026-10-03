# P1 (PREREG amendment 5): labelled-text baseline on fresh grids 160-219.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
C="A_img_grid B_txt_rows L_txt_labelled L2_txt_labelled_shuf"
for spec in "qwen2.5-vl-32b-4bit|Answer: **" "internvl3.5-8b|Answer: **" "qwen2.5-vl-7b|Answer:"; do
  M=${spec%%|*}; P=${spec#*|}
  echo "== P1 $M prefix '$P' $(date -u)"
  .venv/bin/python swap_confirm.py --model $M --prefix "$P" --grids 160-219 --exp p1_labelled \
      --conds $C --modes colour code --code-conds $C 2>&1 | filt
  echo "EXIT ${PIPESTATUS[0]} $(date -u)"
done
echo "ALLDONE $(date -u)"
