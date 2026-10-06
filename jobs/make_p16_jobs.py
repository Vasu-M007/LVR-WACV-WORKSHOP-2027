"""Writes the P16 (PREREG amendment 28) job scripts from Python (the prefill "Answer: **" is never glob-expanded)."""
import shlex

MODELS = [("internvl3.5-8b", "Answer: **"), ("qwen2.5-vl-7b", "Answer:"), ("gemma3-27b-4bit", "Answer: **"),
          ("qwen2.5-vl-32b-4bit", "Answer: **")]
HEAD = """#!/bin/bash
# P16 (PREREG amendment 28): does the over-update ride on the question's address? {m}. Smoke test first.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() {{ grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }}
PY=.venv/bin/python
"""
for i, (m, pre) in enumerate(MODELS):
    q = shlex.quote(pre)
    lines = [HEAD.format(m=m),
             'echo "== smoke $(date -u)"',
             f"$PY experiments/escape/p16_interchange.py --model {m} --prefix {q} --grids 0-19 --limit 4 2>&1 | filt; "
             'S=${PIPESTATUS[0]}; echo "EXIT smoke $S"',
             f'[ "$S" -eq 0 ] || exit 1; rm -f results/{m}/esc_p16_smoke.jsonl',
             'echo "== p16 $(date -u)"',
             f"$PY experiments/escape/p16_interchange.py --model {m} --prefix {q} --grids 680-719 --tag conf 2>&1 | filt; "
             'S=${PIPESTATUS[0]}; echo "EXIT p16 $S"',
             'echo "EXIT 0 $(date -u)"']
    path = f"jobs/queue/108_p16_{i}_{m}.sh"
    open(path, "w").write("\n".join(lines) + "\n")
    print("wrote", path)
