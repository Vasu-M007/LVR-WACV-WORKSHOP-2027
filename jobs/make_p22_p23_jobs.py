"""Writes P22/P23 job files into jobs/queue/ (from Python, never through a shell loop: see HANDOFF pitfalls).
Usage: python jobs/make_p22_p23_jobs.py dev            # development runs (P23 dev pairs, P22 grids 2300-2319)
       python jobs/make_p22_p23_jobs.py conf <grids>   # confirmation (after registration)"""
import os
import sys

MODELS = [  # model, prefix, P19 layers (L* in the middle), L*
    ("internvl3.5-8b", "Answer: **", "18,22,25", 22),
    ("gemma3-27b-4bit", "Answer: **", "31,37,43", 37),
    ("qwen2.5-vl-7b", "Answer:", "20,22,25", 22),
    ("qwen2.5-vl-32b-4bit", "Answer: **", "45,51,58", 51),
]
HEAD = """#!/bin/bash
# {title}: {model}
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() {{ grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }}
PY=.venv/bin/python
"""
STEP = """echo "== {name} $(date -u)"
{cmd} 2>&1 | filt; S=${{PIPESTATUS[0]}}; echo "EXIT {name} $S"
[ "$S" -eq 0 ] || exit 1
"""


def write(num, slug, title, model, steps):
    txt = HEAD.format(title=title, model=model) + "".join(STEP.format(name=n, cmd=c) for n, c in steps)
    txt += 'echo "EXIT 0 $(date -u)"\n'
    path = f"jobs/queue/{num}_{slug}.sh"
    open(path, "w").write(txt)
    print("wrote", path)


mode = sys.argv[1]
os.makedirs("jobs/queue", exist_ok=True)
if mode == "dev":
    for k, (m, pre, layers, ls) in enumerate(MODELS):
        q = "'" + pre + "'"
        steps = [
            ("p23 behaviour dev", f"$PY experiments/transfer/p23_scene_routes.py --model {m} --prefix {q} --split dev --mode behaviour"),
            ("p23 routes dev", f"$PY experiments/transfer/p23_scene_routes.py --model {m} --prefix {q} --split dev --mode routes --layers {layers} --lstar {ls}"),
            ("p23 gate", f"$PY analysis/p23_gate.py {m} dev"),
            ("p22 dev", f"$PY experiments/escape/p22_fields.py --model {m} --prefix {q} --grids 2300-2319 --exp p22_dev"),
        ]
        write(160 + k, f"dev_p22p23_{m}", "P22/P23 development (development pairs / practice-style grids 2300-2319)", m, steps)

if mode == "devG":
    for k, (m, pre, layers, ls) in enumerate(MODELS):
        q = "'" + pre + "'"
        steps = []
        if m == "internvl3.5-8b":   # its first development job stopped at the gate script before the P22 step
            steps.append(("p22 dev", f"$PY experiments/escape/p22_fields.py --model {m} --prefix {q} --grids 2300-2319 --exp p22_dev"))
        steps += [
            ("p23g smoke", f"$PY experiments/escape/p23_tagged_grid.py --model {m} --prefix {q} --grids 2560-2599 --mode routes --layers {layers} --lstar {ls} --limit 2 --bs 2"),
            ("p23g behaviour dev", f"$PY experiments/escape/p23_tagged_grid.py --model {m} --prefix {q} --grids 2560-2599 --mode behaviour --tag dev"),
            ("p23g routes dev", f"$PY experiments/escape/p23_tagged_grid.py --model {m} --prefix {q} --grids 2560-2599 --mode routes --layers {layers} --lstar {ls} --tag dev"),
            ("p23g gate", f"$PY analysis/p23g_gate.py {m} dev"),
        ]
        write(170 + k, f"devG_p23g_{m}", "P23 arm G development (tagged grids 2560-2599)", m, steps)

if mode == "conf":
    # P22 (amendment 33): grids 2400-2559; P23 (amendment 34): CLEVR confirmation pairs, tagged grids 2600-2759
    for k, (m, pre, layers, ls) in enumerate(MODELS):
        q = "'" + pre + "'"
        steps = [
            ("p23 behaviour conf", f"$PY experiments/transfer/p23_scene_routes.py --model {m} --prefix {q} --split conf --mode behaviour"),
            ("p23 routes conf", f"$PY experiments/transfer/p23_scene_routes.py --model {m} --prefix {q} --split conf --mode routes --layers {layers} --lstar {ls}"),
            ("p23 validate", f"$PY analysis/p23_validate.py {m} conf"),
            ("p23g behaviour conf", f"$PY experiments/escape/p23_tagged_grid.py --model {m} --prefix {q} --grids 2600-2759 --mode behaviour --tag conf"),
            ("p23g routes conf", f"$PY experiments/escape/p23_tagged_grid.py --model {m} --prefix {q} --grids 2600-2759 --mode routes --layers {layers} --lstar {ls} --tag conf"),
            ("p23g validate", f"$PY analysis/p23g_validate.py {m} 2600-2759 conf"),
            ("p22 conf", f"$PY experiments/escape/p22_fields.py --model {m} --prefix {q} --grids 2400-2559 --exp p22_conf"),
            ("p22 validate", f"$PY analysis/p22_validate.py results/{m}/p22_conf.jsonl 2400-2559"),
        ]
        write(180 + k, f"conf_p22p23_{m}", "P22 (amendment 33) and P23 (amendment 34) confirmation", m, steps)
