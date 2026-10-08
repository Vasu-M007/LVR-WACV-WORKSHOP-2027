"""Writes the P17 (PREREG amendment 29) job scripts from Python (the prefill "Answer: **" is never glob-expanded).
Per model: smoke tests, behaviour (grids 720-759, boxes sets 1120-1239), written reasoning (40 S2 items), interchange.
Usage: python jobs/make_p17_jobs.py "<ministral prefill>"   (the Ministral prefill is fixed by its gate run)"""
import shlex
import sys

MIN_PREFIX = sys.argv[1] if len(sys.argv) > 1 else None
MODELS = [("internvl3.5-8b", "Answer: **"), ("qwen2.5-vl-7b", "Answer:"), ("gemma3-27b-4bit", "Answer: **"),
          ("qwen2.5-vl-32b-4bit", "Answer: **")] + ([("ministral3-14b", MIN_PREFIX)] if MIN_PREFIX else [])
HEAD = """#!/bin/bash
# P17 (PREREG amendment 29): one source per object, or one per feature? {m}. Smoke tests first.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() {{ grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }}
PY=.venv/bin/python
"""
for i, (m, pre) in enumerate(MODELS):
    q = shlex.quote(pre)
    beh = f"$PY experiments/escape/p17_split.py --model {m} --prefix {q}"
    itc = f"$PY experiments/escape/p17_interchange.py --model {m} --prefix {q}"
    lines = [HEAD.format(m=m),
             'echo "== smoke $(date -u)"',
             f"{beh} --grids 0-1 --sets 0-1 --limit 3 --exp p17_conf 2>&1 | filt; S=${{PIPESTATUS[0]}}; echo \"EXIT smoke $S\"",
             f'[ "$S" -eq 0 ] || exit 1; rm -f results/{m}/p17_conf_smoke.jsonl',
             f"{itc} --grids 0-19 --limit 2 2>&1 | filt; S=${{PIPESTATUS[0]}}; echo \"EXIT smoke interchange $S\"",
             f'[ "$S" -eq 0 ] || exit 1; rm -f results/{m}/p17_interchange_smoke.jsonl',
             'echo "== behaviour $(date -u)"',
             f"{beh} --grids 720-759 --sets 1120-1239 --exp p17_conf 2>&1 | filt; S=${{PIPESTATUS[0]}}; echo \"EXIT behaviour $S\"",
             '[ "$S" -eq 0 ] || exit 1',
             'echo "== interchange $(date -u)"',
             f"{itc} --grids 720-759 --tag conf 2>&1 | filt; S=${{PIPESTATUS[0]}}; echo \"EXIT interchange $S\"",
             '[ "$S" -eq 0 ] || exit 1',
             'echo "== written $(date -u)"',
             f"{beh} --grids 720-759 --written 40 --exp p17_conf 2>&1 | filt; S=${{PIPESTATUS[0]}}; echo \"EXIT written $S\"",
             '[ "$S" -eq 0 ] || exit 1',
             'echo "EXIT 0 $(date -u)"']
    path = f"jobs/queue/109_p17_{i}_{m}.sh"
    open(path, "w").write("\n".join(lines) + "\n")
    print("wrote", path)
