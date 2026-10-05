#!/bin/bash
# P14 (PREREG amendment 26): where vs what, explicit source, interface position; qwen2.5-vl-32b-4bit. Smoke test on practice grid 960 first.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() { grep --line-buffered -v -E 'Loading weights|Warning|prebuilt'; }
PY=.venv/bin/python
echo "== smoke $(date -u)"
$PY experiments/phase2/p14_compose.py --model qwen2.5-vl-32b-4bit --prefix "Answer: analysis data docs experiments explog.jsonl figures gemma_token gridsim gridsim.egg-info hf_cache jobs logs paper pyproject.toml README.md results tests" --grids 960-960 --limit 4 --bs 4 2>&1 | filt | grep -E "items|DONE|Error|error" | tail -30; S=${PIPESTATUS[0]}
[ "$S" -eq 0 ] || { echo "SMOKE EXIT $S"; exit 1; }
rm -f results/qwen2.5-vl-32b-4bit/p14_compose_smoke.jsonl
echo "== P14 $(date -u)"
$PY experiments/phase2/p14_compose.py --model qwen2.5-vl-32b-4bit --prefix "Answer: analysis data docs experiments explog.jsonl figures gemma_token gridsim gridsim.egg-info hf_cache jobs logs paper pyproject.toml README.md results tests" --grids 520-579 --bs 16 2>&1 | filt; echo "EXIT P14 ${PIPESTATUS[0]}"
echo "EXIT 0 $(date -u)"
