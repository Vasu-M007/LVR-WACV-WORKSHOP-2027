# P3e lookup heads + P3f move information (PREREG amendment 13): qwen2.5-vl-7b.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
echo "== P3e $(date -u)"
.venv/bin/python experiments/mechanism/p3e_heads.py --model qwen2.5-vl-7b --prefix "Answer:" --conds L_txt_labelled 2>&1 | filt; echo "EXIT P3E ${PIPESTATUS[0]}"
echo "== P3f $(date -u)"
.venv/bin/python experiments/mechanism/p3f_pointer.py --model qwen2.5-vl-7b --prefix "Answer:" --conds L_txt_labelled 2>&1 | filt; echo "EXIT P3F ${PIPESTATUS[0]}"
echo "EXIT 0 $(date -u)"
