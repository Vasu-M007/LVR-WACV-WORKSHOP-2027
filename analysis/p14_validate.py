"""Independent validity checks for P14 (does not use analysis/p14_analysis.py).

For every model: completeness (11 tasks x 2 formats x 1440 items, 60 grids, unique ids), the correct answer of every row
rebuilt from the grid generator and the operations (source cell, inverse cell, colours), `correct` / `ident` / `inverse`
/ `follows_hint` re-scored from `pred`, answer-option mass, readback sanity, the prefill in the job file, and the
registered point estimates recomputed by plain means and compared with results/p14_registered.json.

Usage: PYTHONPATH=$PWD .venv/bin/python analysis/p14_validate.py"""
import json
import os
import random
import re
import sys

import numpy as np
import pandas as pd

from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, noncancel
from gridsim.transforms import OPS

MODELS = {"internvl3.5-8b": ("106_p14_a_internvl", "Answer: **"), "qwen2.5-vl-7b": ("105_p14_b_7b", "Answer:"),
          "gemma3-27b-4bit": ("106_p14_c_gemma", "Answer: **"), "qwen2.5-vl-32b-4bit": ("106_p14_d_32b", "Answer: **")}
TASKS = ["payload", "coord", "hint", "wronghint", "qfirst", "cbfirst", "colour", "readback", "hint_koq", "hint_koctl", "hint_kosrc"]
problems = []


def base_items(g):   # copy of the generator in experiments/phase2/p14_compose.py (checked against it below)
    rng = random.Random(f"p14-{g}")
    out = []
    for net in rng.sample(PAIRS, 2):
        s3 = noncancel(net, 3, rng)
        for q in net:
            out += [("swap1", [net], q), ("swap3", s3, q)]
    for op in OPS:
        perm = OPS[op][1]
        for q in sorted(rng.sample([c for c in range(9) if perm[c] != c], 2)):
            out.append(("global", [op], q))
    return out


src_code = open("experiments/phase2/p14_compose.py").read()
assert 'rng = random.Random(f"p14-{g}")' in src_code and "for net in rng.sample(PAIRS, 2):" in src_code
truth = {}
for g in range(520, 580):
    names = grid_colours(g)
    hrng = random.Random(f"p14hint-{g}")
    for fam, seq, q in base_items(g):
        st = apply(seq)[-1]
        src, inv = st[q], st.index(q)
        wrong = hrng.choice([c for c in range(9) if c not in (src, q)])
        key = (fam, g, json.dumps([list(p) if isinstance(p, tuple) else p for p in seq]), q)
        truth[key] = dict(src=src, inv=inv, wrong=wrong, names=names)

REG = {(r["model"], r["cond"]): r for r in json.load(open("results/p14_registered.json"))} if os.path.exists("results/p14_registered.json") else {}
for m, (job, prefix) in MODELS.items():
    p = f"results/{m}/p14_compose.jsonl"
    if not os.path.exists(p):
        problems.append(f"{m}: no result file"); continue
    jf = next((f"jobs/{d}/{job}.sh" for d in ("done", "queue") if os.path.exists(f"jobs/{d}/{job}.sh")), None)
    pref = re.findall(r'--prefix "([^"]*)"', open(jf).read()) if jf else []
    if not pref or any(x != prefix for x in pref):
        problems.append(f"{m}: job prefill {pref} != {prefix!r}")
    rows = [json.loads(l) for l in open(p)]
    d = pd.DataFrame(rows)
    n_dup = d.id.duplicated().sum()
    cnt = d.groupby(["task", "cond"]).size()
    print(f"\n## {m}: {len(d)} rows, {n_dup} duplicate ids, grids {d.grid.min()}-{d.grid.max()} ({d.grid.nunique()}), prefill {pref[:1]}")
    if n_dup or len(d) != 11 * 2 * 1440 or d.grid.nunique() != 60 or set(cnt.values) != {1440}:
        problems.append(f"{m}: incomplete or duplicated ({len(d)} rows, counts {sorted(set(cnt.values))})")
    bad = 0
    for r in rows:
        t = truth[(r["fam"], r["grid"], json.dumps(r["seq"]), r["q"])]
        nm = t["names"]
        if (r["src"], r["inv_cell"]) != (t["src"], t["inv"]):
            bad += 1; continue
        if r["task"] == "coord":
            tgt, ident, inv, hinted = t["src"], r["q"], t["inv"], None
        elif r["task"] == "readback":
            tgt, ident, inv, hinted = nm[t["src"]], nm[r["q"]], nm[t["inv"]], None
        else:
            tgt, ident, inv = nm[t["src"]], nm[r["q"]], nm[t["inv"]]
            hinted = nm[t["wrong"]] if r["task"] == "wronghint" else None
        ok = (r["correct"] == (r["pred"] == tgt) and r["ident"] == (r["pred"] == ident)
              and r["inverse"] == (inv != tgt and r["pred"] == inv) and r["follows_hint"] == (hinted is not None and r["pred"] == hinted))
        if r["task"] == "wronghint" and r["wrong_cell"] != t["wrong"]:
            ok = False
        bad += not ok
    if bad:
        problems.append(f"{m}: {bad} rows whose stored scoring disagrees with the rebuilt answer")
    om = d.groupby(["task", "cond"]).option_mass.median()
    low = om[om < 0.8]
    print(f"   rows re-scored: {len(rows) - bad} ok, {bad} bad; option mass median min {om.min():.3f} ({om.idxmin()})")
    if len(low):
        problems.append(f"{m}: option mass median < 0.8 in {list(low.index)}")
    for cond in ("L_txt_labelled", "A_img_grid"):
        x = d[d.cond == cond]
        acc = x.groupby("task").correct.mean()
        print(f"   [{cond}] " + ", ".join(f"{t} {acc.get(t, np.nan):.3f}" for t in TASKS))
        if any(t not in acc for t in TASKS):
            continue   # incomplete arm (already reported above)
        if acc["readback"] < 0.8:
            problems.append(f"{m} {cond}: readback accuracy {acc['readback']:.3f} < 0.8 (prompt or model problem?)")
        if not acc["hint"] > acc["hint_kosrc"]:
            problems.append(f"{m} {cond}: positive control fails (hint {acc['hint']:.3f} <= kosrc {acc['hint_kosrc']:.3f})")
        r = REG.get((m, cond))
        if r:   # registered point estimates vs plain paired means
            w = x.pivot_table(index=["fam", "grid", x.seq.astype(str), "q"], columns="task", values="correct", aggfunc="first").astype(float)
            for k, v in (("H14a", w.coord - w.payload), ("H14c_acc", w.hint - w.payload), ("H14e", w.hint_koq - w.hint_koctl)):
                if k in r and abs(r[k]["est"] - float(v.mean())) > 1e-9:
                    problems.append(f"{m} {cond}: {k} registered {r[k]['est']:.4f} vs recomputed {float(v.mean()):.4f}")
print("\nPROBLEMS:" if problems else "\nALL CHECKS PASS")
for x in problems:
    print("  -", x)
sys.exit(1 if problems else 0)
