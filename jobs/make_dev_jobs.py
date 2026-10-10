"""Writes the 10-11 Oct development jobs (practice / development data only; not used for any claim):
P20a joint-interface development (grids 1800-1819), P20b ledger development (grids 1820-1839), P21 CLEVR development
(30 development scenes). Usage: python jobs/make_dev_jobs.py"""
MODELS = {"internvl3.5-8b": "Answer: **", "qwen2.5-vl-7b": "Answer:", "gemma3-27b-4bit": "Answer: **",
          "qwen2.5-vl-32b-4bit": "Answer: **"}
HEAD = """#!/bin/bash
# {desc}
cd /home/vasu/Desktop/lvr
export HF_HOME=$PWD/hf_cache PYTHONPATH=$PWD TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
filt() {{ grep --line-buffered -v -E 'Loading weights|Warning|warn|prebuilt'; }}
PY=.venv/bin/python
"""


def step(name, cmd):
    return f'echo "== {name} $(date -u)"\n{cmd} 2>&1 | filt; S=${{PIPESTATUS[0]}}; echo "EXIT {name} $S"\n[ "$S" -eq 0 ] || exit 1\n'


def job(n, name, desc, steps):
    s = HEAD.format(desc=desc) + "".join(step(a, b) for a, b in steps) + 'echo "EXIT 0 $(date -u)"\n'
    open(f"jobs/queue/{n}_{name}.sh", "w").write(s)


n = 130
for m in ("internvl3.5-8b", "gemma3-27b-4bit"):
    p = MODELS[m]
    job(n, f"dev_p20_{m}", f"P20a/P20b development (practice grids 1800-1839): {m}", [
        ("smoke p20a", f"$PY experiments/escape/p20_joint.py --model {m} --prefix '{p}' --grids 1800-1801 --limit 6 --exp p20a_dev"),
        ("p20a", f"$PY experiments/escape/p20_joint.py --model {m} --prefix '{p}' --grids 1800-1819 --exp p20a_dev"),
        ("smoke p20b", f"$PY experiments/escape/p20_ledger.py --model {m} --prefix '{p}' --grids 1820-1821 --limit 2 --exp p20b_dev"),
        ("p20b", f"$PY experiments/escape/p20_ledger.py --model {m} --prefix '{p}' --grids 1820-1839 --exp p20b_dev")])
    n += 1
for m, p in MODELS.items():
    job(n, f"dev_p21_{m}", f"P21 CLEVR development (30 development scenes): {m}", [
        ("smoke p21", f"$PY experiments/transfer/p21_clevr.py --model {m} --prefix '{p}' --split dev --limit 4 --exp p21_dev"),
        ("p21", f"$PY experiments/transfer/p21_clevr.py --model {m} --prefix '{p}' --split dev --exp p21_dev")])
    n += 1
