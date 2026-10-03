cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
echo "== P3a masking, 32B, code mode $(date -u)"
.venv/bin/python experiments/mechanism/h8_mask.py --model qwen2.5-vl-32b-4bit --prefix "Answer: **" --grids 160-219 --mode code \
    --families minimal noncancel3 --layers 0 16 32 40 48 56 --primary 32 --exp p3_mask 2>&1 | grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'
echo "EXIT ${PIPESTATUS[0]} $(date -u)"
