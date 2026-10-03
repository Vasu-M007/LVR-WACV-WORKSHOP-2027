# P5' chain-of-thought (PREREG amendment 12): qwen2.5-vl-7b, arms A and L, the same 40 + 40 items as InternVL's P5'.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
echo "== P5' CoT qwen2.5-vl-7b $(date -u)"
.venv/bin/python experiments/phase2/p5_cot.py --model qwen2.5-vl-7b --conds A_img_grid L_txt_labelled --exp p5b_cot_labelled --bs 20 2>&1 | grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'
echo "EXIT ${PIPESTATUS[0]} $(date -u)"
