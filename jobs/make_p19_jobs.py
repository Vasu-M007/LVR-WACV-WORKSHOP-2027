"""Writes the P19 job files (amendment 30). Pilot: competence gate on practice grids 1900-1919 (P17 image items:
readback, S0/S1/S2, other-image readback) and the positive-control layer calibration on practice grids 1920-1939
(10 disjoint pairs; s0, sf and identity sources only). Usage: python jobs/make_p19_jobs.py pilot|conf"""
import sys

MODELS = [("internvl3.5-8b", "Answer: **"), ("qwen2.5-vl-7b", "Answer:"), ("gemma3-27b-4bit", "Answer: **"),
          ("qwen2.5-vl-32b-4bit", "Answer: **")]
HEAD = """#!/bin/bash
# {desc}
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() {{ grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }}
PY=.venv/bin/python
"""


def step(name, cmd):
    return f'echo "== {name} $(date -u)"\n{cmd} 2>&1 | filt; S=${{PIPESTATUS[0]}}; echo "EXIT {name} $S"\n[ "$S" -eq 0 ] || exit 1\n'


def pilot(i, m, p):
    s = HEAD.format(desc=f"P19 pilot (amendment 30, practice grids only): {m}")
    s += step("smoke", f"$PY experiments/escape/p19_image_routes.py --model {m} --prefix '{p}' --grids 1920-1939 --pilot --limit 2")
    s += f"rm -f results/{m}/p19_routes_smoke.jsonl\n"
    s += step("gate", f"$PY experiments/escape/p17_split.py --model {m} --prefix '{p}' --grids 1900-1919 --conds A --families S --exp p19_gate")
    s += step("calibration", f"$PY experiments/escape/p19_image_routes.py --model {m} --prefix '{p}' --grids 1920-1939 --pilot --tag pilot")
    s += 'echo "EXIT 0 $(date -u)"\n'
    open(f"jobs/queue/{110 + i}_p19pilot_{i}_{m}.sh", "w").write(s)


if __name__ == "__main__":
    if sys.argv[1] == "pilot":
        for i, (m, p) in enumerate(MODELS):
            pilot(i, m, p)
