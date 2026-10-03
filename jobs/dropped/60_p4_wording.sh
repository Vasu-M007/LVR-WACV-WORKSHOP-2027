cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
for spec in "qwen2.5-vl-32b-4bit|Answer: **" "internvl3.5-8b|Answer: **"; do
  M=${spec%%|*}; P=${spec#*|}; echo "== P4 $M $(date -u)"
  .venv/bin/python experiments/phase2/p4_wording.py --model $M --prefix "$P" 2>&1 | grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'
  echo "EXIT ${PIPESTATUS[0]}"
done
echo "ALLDONE $(date -u)"
