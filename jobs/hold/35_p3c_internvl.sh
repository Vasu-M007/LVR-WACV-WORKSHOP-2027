# P3c attention knockout, InternVL3.5-8B (PREREG amendment 10): smoke test (8 items per arm), then the full run.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
echo "== P3c smoke test $(date -u)"
.venv/bin/python experiments/mechanism/p3c_knockout.py --model internvl3.5-8b --limit 8 --fracs 0 2>&1 | filt; S=${PIPESTATUS[0]}
echo "SMOKE EXIT $S"
[ "$S" -eq 0 ] || exit 1
echo "== P3c full run $(date -u)"
.venv/bin/python experiments/mechanism/p3c_knockout.py --model internvl3.5-8b 2>&1 | filt
echo "EXIT ${PIPESTATUS[0]} $(date -u)"
