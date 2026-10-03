# P3c extension (PREREG amendment 11): gemma3-27b-4bit, code mode, arms L_txt_labelled A_img_grid, layer fractions 0 0.5. Smoke test first, then the full run.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
echo "== smoke $(date -u)"
.venv/bin/python experiments/mechanism/p3c_knockout.py --model gemma3-27b-4bit --mode code --prefix "Answer: **" --conds L_txt_labelled A_img_grid --fracs 0 --limit 8 2>&1 | filt; S=${PIPESTATUS[0]}
echo "SMOKE EXIT $S"
[ "$S" -eq 0 ] || exit 1
echo "== full run $(date -u)"
.venv/bin/python experiments/mechanism/p3c_knockout.py --model gemma3-27b-4bit --mode code --prefix "Answer: **" --conds L_txt_labelled A_img_grid --fracs 0 0.5 2>&1 | filt
echo "EXIT ${PIPESTATUS[0]} $(date -u)"
