cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
echo "== P3b hidden-state dump, InternVL, code mode $(date -u)"
.venv/bin/python experiments/mechanism/p3_probe_dump.py --model internvl3.5-8b --prefix "Answer: **" 2>&1 | grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'
echo "EXIT ${PIPESTATUS[0]} $(date -u)"
