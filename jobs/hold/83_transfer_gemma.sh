# P3e-transfer (PREREG amendment 14): gemma3-27b-4bit, heads selected on one arm hide the queried entry in the other arm.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
echo "== P3e-transfer gemma3-27b-4bit $(date -u)"
.venv/bin/python experiments/mechanism/p3e_transfer.py --model gemma3-27b-4bit --prefix "Answer: **" 2>&1 | grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'
echo "EXIT ${PIPESTATUS[0]} $(date -u)"
