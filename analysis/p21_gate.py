"""P21 development gate (CLEVR; 30 development scenes). Prints ONLY competence numbers, never a split-copy outcome.
Gate (from the 10 Oct extension plan, fixed before any CLEVR output): readback (image) >= 0.80 for each attribute;
valid answers (answer-option mass >= 0.5) >= 0.95; reported: whole-object copy (S0) accuracy per attribute, readback
without the image (chance: colour 1/8, shape 1/3, material 1/2) and readback with another scene's image (AO: the
answer should follow the image shown). Scene bootstrap, 95%.
Usage: PYTHONPATH=$PWD python analysis/p21_gate.py [models...]"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

MODELS = sys.argv[1:] or ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit", "qwen2.5-vl-32b-4bit"]


def boot(rows, fn, nb=2000):
    d = defaultdict(list)
    for r in rows:
        d[r["scene"]].append(float(fn(r)))
    if not d:
        return None
    cl = sorted(d)
    s = np.array([sum(d[c]) for c in cl])
    n = np.array([len(d[c]) for c in cl])
    rng = np.random.default_rng(0)
    bs = [s[p].sum() / n[p].sum() for p in (rng.integers(0, len(cl), len(cl)) for _ in range(nb))]
    return round(float(s.sum() / n.sum()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)


for m in MODELS:
    p = f"results/{m}/p21_dev.jsonl"
    if not os.path.exists(p):
        continue
    R = [json.loads(l) for l in open(p)]
    print(f"== {m} ({len(R)} rows)")
    ok = True
    for attr in ("color", "shape", "material"):
        rb = boot([r for r in R if r["cond"] == "A" and r["seq"] == "RB" and r["attr"] == attr], lambda r: r["correct"])
        rbn = boot([r for r in R if r["cond"] == "N" and r["seq"] == "RB" and r["attr"] == attr], lambda r: r["correct"])
        s0 = boot([r for r in R if r["cond"] == "A" and r["seq"] == "S0" and r["attr"] == attr], lambda r: r["correct"])
        ok &= rb[0] >= 0.80
        print(f"  {attr:8}: readback {rb}  no image {rbn}  S0 copy {s0}")
    val = boot([r for r in R if r["cond"] == "A"], lambda r: r["option_mass"] >= 0.5)
    ao = boot([r for r in R if r["seq"] == "AO"], lambda r: r["correct"])
    ok &= val[0] >= 0.95
    print(f"  valid {val}  another scene's image (AO) {ao}  gate {'PASS' if ok else 'FAIL'}")
