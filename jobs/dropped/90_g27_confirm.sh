cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
G=$(bash jobs/gemma27_gate.sh); OK=${G%%|*}; P=${G#*|}
echo "== 90_g27_confirm: competence $OK, prefix '$P' $(date -u)"
[ "$OK" = "1" ] || { echo "Gemma-27B not admitted: skipping"; exit 0; }
.venv/bin/python experiments/swaps/swap_confirm.py --model gemma3-27b-4bit --prefix "$P" --grids 100-159 --exp swap_confirm --modes colour code --code-conds A_img_grid B_txt_rows G_pix_rows H_txt_ascii E_txt_padded 2>&1 | grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'
echo "EXIT ${PIPESTATUS[0]} $(date -u)"
