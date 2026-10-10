"""P20a (PREREG amendment 31) registered analysis: is the joint-answer failure a property of the answer interface?

Rows: results/<model>/p20a_conf.jsonl (experiments/escape/p20_joint.py). An item = (condition, grid, triple, sequence)
with three questions on ONE candidate set: J (the tile: nine colour-shape combinations), C (colour: three values), S
(shape: three values). Grid bootstrap (4000 resamples), 95% intervals.
  G   = P(C and S right on the item) - P(J right), over split-copy items (S2cs, S2sc), labelled text      [primary]
  G_E = the same over E2 items (the new combination stated explicitly: no retrieval)
  Verdict per model: COMPOSITION BOUNDARY if G's and (G - G_E)'s lower bounds are > 0; INTERFACE if G's interval lies
  inside [-0.05, +0.05]; otherwise INCONCLUSIVE. "General" = the same verdict in at least three of the four models.
Reported, not tested: the same in images and for S0, S1c, S1s, X2cs, X2sc, O2, RB; P(J right | C and S right); among
wrong joint answers to a new combination, the share naming an original tile of q, b or c; option mass.
Usage: PYTHONPATH=$PWD python analysis/p20a_analysis.py [--tag conf] [--models ...] [--dry]"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

MODELS = ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit", "qwen2.5-vl-32b-4bit"]
SEQS = ["RB", "E2", "S0", "S1c", "S1s", "S2", "X2", "O2"]
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="conf")
ap.add_argument("--models", nargs="+", default=MODELS)
ap.add_argument("--dry", action="store_true")
ap.add_argument("--out", default="results/p20a_report.txt")
ap.add_argument("--json", default="results/p20a_registered.json")
a = ap.parse_args()


def items(R):
    by = defaultdict(dict)
    for r in R:
        by[(r["cond"], r["grid"], r["t"], r["seq"])][r["qtype"]] = r
    return {k: v for k, v in by.items() if len(v) == 3}


def boot(rows_by_grid_terms, grids, nb=4000):
    """terms: [(sign, {grid: [values]})] -> estimate and 95% interval of the signed sum of means."""
    rng = np.random.default_rng(0)
    S = [np.array([sum(t.get(g, [])) for g in grids], float) for _, t in rows_by_grid_terms]
    N = [np.array([len(t.get(g, [])) for g in grids], float) for _, t in rows_by_grid_terms]
    est = sum(sg * s.sum() / n.sum() for (sg, _), s, n in zip(rows_by_grid_terms, S, N))
    bs = []
    for _ in range(nb):
        p = rng.integers(0, len(grids), len(grids))
        if min(n[p].sum() for n in N) == 0:   # a resample without items for a term (conditional measures)
            continue
        bs.append(sum(sg * s[p].sum() / n[p].sum() for (sg, _), s, n in zip(rows_by_grid_terms, S, N)))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return round(float(est), 4), round(float(lo), 4), round(float(hi), 4)


def per_grid(its, fn):
    d = defaultdict(list)
    for k, v in its:
        x = fn(v)
        if x is not None:
            d[k[1]].append(float(x))
    return d


summary, report = {}, []
for m in a.models:
    path = f"results/{m}/p20a_{a.tag}.jsonl"
    if not os.path.exists(path):
        continue
    I = items([json.loads(l) for l in open(path)])
    grids = sorted({k[1] for k in I})
    out = {}
    both = lambda v: v["C"]["correct"] and v["S"]["correct"]
    gap = lambda v: float(both(v)) - float(v["J"]["correct"])
    origs = lambda v: {(v["J"]["cvals"][i], v["J"]["svals"][i]) for i in range(3)}
    novel = lambda v: tuple(v["J"]["final"]) not in origs(v)
    for cond in ("L", "A"):
        sel = lambda seq: [(k, v) for k, v in I.items() if k[0] == cond and k[3].startswith(seq)]
        for seq in SEQS:
            its = sel(seq)
            if not its:
                continue
            out[f"{cond} {seq}"] = dict(
                n=len(its), J=boot([(1, per_grid(its, lambda v: v["J"]["correct"]))], grids),
                C=boot([(1, per_grid(its, lambda v: v["C"]["correct"]))], grids),
                S=boot([(1, per_grid(its, lambda v: v["S"]["correct"]))], grids),
                both=boot([(1, per_grid(its, both))], grids), G=boot([(1, per_grid(its, gap))], grids),
                J_given_both=boot([(1, per_grid(its, lambda v: v["J"]["correct"] if both(v) else None))], grids)
                if any(both(v) for _, v in its) else None,
                original_tile_when_wrong=boot([(1, per_grid(its, lambda v: (tuple(v["J"]["pred"].split(" ")) in origs(v))
                                                         if novel(v) and not v["J"]["correct"] else None))], grids)
                if any(novel(v) and not v["J"]["correct"] for _, v in its) else None,
                min_option_mass=round(min(min(v[q]["option_mass"] for q in "JCS") for _, v in its), 3))
        s2, e2 = sel("S2"), sel("E2")
        out[f"{cond} G - G_E"] = boot([(1, per_grid(s2, gap)), (-1, per_grid(e2, gap))], grids)
    g, d = out["L S2"]["G"], out["L G - G_E"]
    if g[1] > 0 and d[1] > 0:
        v = "COMPOSITION BOUNDARY"
    elif g[1] >= -0.05 and g[2] <= 0.05:
        v = "INTERFACE"
    else:
        v = "INCONCLUSIVE"
    out["verdict"] = v
    summary[m] = out
    report.append(f"== {m}: H31a {v if not a.dry else 'computed'} ({len(grids)} grids)")
    if not a.dry:
        for k, x in out.items():
            report.append(f"  {k}: {x}")
txt = "\n".join(report)
print(txt)
if not a.dry:
    open(a.out, "w").write(txt + "\n")
    json.dump(summary, open(a.json, "w"), indent=1)
