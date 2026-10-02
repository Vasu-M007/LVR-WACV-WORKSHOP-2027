# Codebook confound control (added control, decided before seeing its data): G/H/E in code mode, confirmatory grids.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
while tmux has-session -t step3 2>/dev/null; do sleep 20; done
echo "step3 finished $(date -u)"
echo "== 32B $(date -u)"
.venv/bin/python swap_confirm.py --model qwen2.5-vl-32b-4bit --prefix "Answer: **" --modes code --code-conds G_pix_rows H_txt_ascii E_txt_padded 2>&1 | filt
echo "EXIT ${PIPESTATUS[0]}"
echo "== InternVL $(date -u)"
.venv/bin/python swap_confirm.py --model internvl3.5-8b --prefix "Answer: **" --modes code --code-conds G_pix_rows H_txt_ascii E_txt_padded 2>&1 | filt
echo "EXIT ${PIPESTATUS[0]}"
echo "ALLDONE $(date -u)"
