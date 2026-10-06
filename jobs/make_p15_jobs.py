"""Writes the P15 (PREREG amendment 27) job scripts. Generated from Python so the prefill "Answer: **" is never
glob-expanded by a shell (see the P14 integrity note)."""
import shlex

MODELS = [("internvl3.5-8b", "Answer: **"), ("qwen2.5-vl-7b", "Answer:"), ("gemma3-27b-4bit", "Answer: **"),
          ("qwen2.5-vl-32b-4bit", "Answer: **")]
HEAD = """#!/bin/bash
# P15 (PREREG amendment 27): feature-blind updates; {m}. Smoke test on practice grid 0 first.
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
filt() {{ grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }}
PY=.venv/bin/python
"""
RUNS = [
    ("smoke", "experiments/escape/feature_swap.py --grids 0-0 --conds L --no_readback --exp esc_feature_smoke"),
    ("feature", "experiments/escape/feature_swap.py --grids 580-619 --exp esc_feature_conf"),
    ("feature_word", "experiments/escape/feature_swap.py --grids 580-619 --mode word --conds L --exp esc_feature_word_conf"),
    ("ctl", "experiments/escape/feature_controls.py --grids 580-619 --conds L --parts probe ko --exp esc_featctl_conf"),
    ("wording", "experiments/escape/feature_controls.py --grids 580-619 --conds L --parts wording --exp esc_featwording_conf"),
    ("novel", "experiments/escape/feature_controls.py --grids 580-619 --conds L --parts novel --exp esc_featnovel_conf"),
    ("mention", "experiments/escape/feature_controls.py --grids 580-619 --conds L --parts mention --exp esc_featmention_conf"),
    ("conj", "experiments/escape/feature_controls.py --grids 580-619 --conds L --parts conj --exp esc_featconj_conf"),
    ("boxes", "experiments/escape/boxes_swap.py --sets 1000-1119 --exp esc_boxes_conf"),
    ("people", "experiments/escape/people_swap.py --sets 1000-1119 --exp esc_people_conf"),
    ("photoframe", "experiments/escape/photoframe_swap.py --grids 640-679 --exp esc_photoframe_conf"),
]
for i, (m, pre) in enumerate(MODELS):
    lines = [HEAD.format(m=m)]
    for name, cmd in RUNS:
        lines.append(f'echo "== {name} $(date -u)"')
        lines.append(f"$PY {cmd} --model {m} --prefix {shlex.quote(pre)} 2>&1 | filt; S=${{PIPESTATUS[0]}}; echo \"EXIT {name} $S\"")
        if name == "smoke":
            lines.append(f'[ "$S" -eq 0 ] || exit 1; rm -f results/{m}/esc_feature_smoke.jsonl')
    lines.append('echo "EXIT 0 $(date -u)"')
    path = f"jobs/queue/107_p15_{i}_{m}.sh"
    open(path, "w").write("\n".join(lines) + "\n")
    print("wrote", path)
