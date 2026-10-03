cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
G=$(bash jobs/gemma27_gate.sh); AB=${G%%|*}; R=${G#*|}; AL=${R%%|*}; P=${R#*|}; OK=$(( AB | AL ))
echo "== 15_g27_p1: competence A/B $AB, image/labelled $AL (admitted $OK), prefix '$P' $(date -u)"
[ "$OK" = "1" ] || { echo "Gemma-27B not admitted: skipping"; exit 0; }
.venv/bin/python experiments/swaps/swap_confirm.py --model gemma3-27b-4bit --prefix "$P" --grids 160-219 --exp p1_labelled --conds A_img_grid B_txt_rows L_txt_labelled L2_txt_labelled_shuf --modes colour code --code-conds A_img_grid B_txt_rows L_txt_labelled L2_txt_labelled_shuf 2>&1 | grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'
echo "EXIT ${PIPESTATUS[0]} $(date -u)"
