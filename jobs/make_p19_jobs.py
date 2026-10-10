"""Writes the P19 job files (amendment 30). Pilot: competence gate on practice grids 1900-1919 (P17 image items:
readback, S0/S1/S2, other-image readback) and the positive-control layer calibration on practice grids 1920-1939
(10 disjoint pairs; s0, sf and identity sources only).
Confirmation: fresh grids 2000-2159 (80 disjoint pairs), all sources, the registered layer L* of each model and its two
neighbouring window layers, identity at layers 0 and L*. A smoke test with all sources on practice grids 1960-1999 is
validated (analysis/p19_validate.py) before the main run; the main file is validated after it.
Usage: python jobs/make_p19_jobs.py pilot|conf"""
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


# fixed from the practice-grid pilot by the positive-control rule (amendment 30): (L*, patched layers)
CONF_LAYERS = {"internvl3.5-8b": (22, [18, 22, 25]), "qwen2.5-vl-7b": (22, [20, 22, 25]),
               "gemma3-27b-4bit": (37, [31, 37, 43]), "qwen2.5-vl-32b-4bit": (51, [45, 51, 58])}


def conf(i, m, p):
    L, layers = CONF_LAYERS[m]
    lay = ",".join(map(str, layers))
    s = HEAD.format(desc=f"P19 confirmation (amendment 30; fresh grids 2000-2159): {m}, layer {L}")
    s += step("smoke", f"$PY experiments/escape/p19_image_routes.py --model {m} --prefix '{p}' --grids 1960-1999 --layers {lay} --self_layers 0,{L} --limit 8")
    s += step("validate smoke", f"$PY analysis/p19_validate.py results/{m}/p19_routes_smoke.jsonl --grids 1960-1999 --partial")
    s += step("confirmation", f"$PY experiments/escape/p19_image_routes.py --model {m} --prefix '{p}' --grids 2000-2159 --layers {lay} --self_layers 0,{L} --tag conf")
    s += step("validate", f"$PY analysis/p19_validate.py results/{m}/p19_routes_conf.jsonl --grids 2000-2159")
    s += 'echo "EXIT 0 $(date -u)"\n'
    open(f"jobs/queue/{120 + i}_p19conf_{i}_{m}.sh", "w").write(s)


if __name__ == "__main__":
    if sys.argv[1] == "pilot":
        for i, (m, p) in enumerate(MODELS):
            pilot(i, m, p)
    elif sys.argv[1] == "conf":
        for i, (m, p) in enumerate(MODELS):
            conf(i, m, p)
