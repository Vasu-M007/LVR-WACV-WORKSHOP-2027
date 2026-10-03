cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
echo "== P3a' smoke test (8 items per arm) $(date -u)"
.venv/bin/python experiments/mechanism/p3_line_mask.py --limit 8 --layers 18 2>&1 | filt; S=${PIPESTATUS[0]}
echo "SMOKE EXIT $S"
[ "$S" = "0" ] || { echo "smoke test failed: full run skipped"; exit 1; }
echo "== P3a' full run $(date -u)"
.venv/bin/python experiments/mechanism/p3_line_mask.py 2>&1 | filt
echo "EXIT ${PIPESTATUS[0]} $(date -u)"
