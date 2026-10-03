cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
echo "== P5' CoT InternVL code mode, image vs labelled text $(date -u)"
.venv/bin/python experiments/phase2/p5_cot.py --model internvl3.5-8b --conds A_img_grid L_txt_labelled --exp p5b_cot_labelled 2>&1 | grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'
echo "EXIT ${PIPESTATUS[0]} $(date -u)"
