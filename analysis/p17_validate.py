"""P17 (PREREG amendment 29) independent validator. Rebuilds every behaviour item and every interchange group from the
generators' seeds and checks the result files against them:
  behaviour: completeness (every expected id exactly once), target and original values (vals) as rebuilt, correct ==
             (pred == target), ans_cell consistent with pred; option mass < 0.5 reported as warnings
  written:   items are S2 labelled-text items whose targets match the rebuild; parse rate reported
  interchange: completeness (none + 4 source types x all layers per group, 4 source rows), targets and vals as rebuilt,
             at_b / at_c / at_m / at_o recomputed from pred, layer 0 changes no answer (identity), option mass warnings
Exit status 1 on any structural error (warnings do not fail).
Usage: PYTHONPATH=$PWD python analysis/p17_validate.py [--tag conf] [--grids 720-759] [--sets 1120-1239]"""
import argparse
import json
import os
import sys
from collections import Counter

from experiments.escape.p17_split import FEATS, build, grid, grid_item, triples

MODELS = ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit", "qwen2.5-vl-32b-4bit", "ministral3-14b"]
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="conf")
ap.add_argument("--grids", default="720-759")
ap.add_argument("--sets", default="1120-1239")
ap.add_argument("--models", nargs="+", default=MODELS)
a = ap.parse_args()

spec = argparse.Namespace(grids=a.grids, sets=a.sets, families=["S", "X", "M"], conds=["L", "A", "LQ", "LJ"],
                          no_readback=False)
expected = {it["id"]: it for it in build(spec)}
errors, warnings = [], []
lo, hi = map(int, a.grids.split("-"))
N = hi - lo + 1
for m in a.models:
    path = f"results/{m}/p17_{a.tag}.jsonl"
    if not os.path.exists(path):
        print(f"{m}: no behaviour file ({path})")
        continue
    rows = [json.loads(l) for l in open(path)]
    ids = Counter(r["id"] for r in rows)
    dup = [k for k, v in ids.items() if v > 1]
    miss = set(expected) - set(ids)
    extra = set(ids) - set(expected)
    if dup or miss or extra:
        errors.append(f"{m}: {len(dup)} duplicate, {len(miss)} missing, {len(extra)} unexpected ids")
    n_bad = 0
    for r in rows:
        it = expected.get(r["id"])
        if it is None:
            continue
        if r["target"] != it["target"] or r["vals"] != it["vals"] or r["correct"] != (r["pred"] == it["target"]):
            n_bad += 1
        if it["vals"] and r["pred"] in it["vals"] and r["ans_cell"] != it["vals"].index(r["pred"]):
            n_bad += 1
        if r["pred"] not in set(it["opts"].values()):
            n_bad += 1
        if r["option_mass"] < 0.5:
            warnings.append(f"{m} {r['id']} option mass {r['option_mass']:.2f}")
    if n_bad:
        errors.append(f"{m}: {n_bad} rows disagree with the rebuilt items")
    print(f"{m}: behaviour {len(rows)} rows ({len(expected)} expected), mismatches {n_bad}, "
          f"low option mass {sum(1 for w in warnings if w.startswith(m + ' '))}")
    wp = f"results/{m}/p17_{a.tag}_written.jsonl"
    if os.path.exists(wp):
        W = [json.loads(l) for l in open(wp)]
        wb = 0
        for r in W:
            it = grid_item(grid(r["grid"]), r["t"], triples(r["grid"])[r["t"]], r["seq"], r["feat"], "L")
            if it["target"] != r["target"] or r["seq"] not in ("S2cs", "S2sc") or (r["pred"] is not None and r["correct"] != (r["pred"] == r["target"])):
                wb += 1
        if wb:
            errors.append(f"{m}: {wb} written rows disagree with the rebuilt items")
        print(f"{m}: written {len(W)} rows, parsed {sum(r['parsed'] for r in W)}, mismatches {wb}")
    ip = f"results/{m}/p17_interchange_{a.tag}.jsonl"
    if not os.path.exists(ip):
        print(f"{m}: no interchange file")
        continue
    I = [json.loads(l) for l in open(ip)]
    NL = I[0]["n_layers"]
    layers = sorted({r["layer"] for r in I if r.get("layer") is not None})
    exp_ids = set()
    tgt = {}
    for g in range(lo, hi + 1):
        G = grid(g)
        for t, tri in enumerate(triples(g)):
            q, b, c, d, e = tri
            for f in FEATS:
                key = f"{g}|{t}|{f}"
                tgt[key] = grid_item(G, t, tri, f"W_{min(d, e)}_{max(d, e)}", f, "L")
                exp_ids |= {f"{key}|none|None"} | {f"{key}|{st}|{l}" for st in ("s2cs", "s2sc", "s0", "sf") for l in layers}
                exp_ids |= {f"{key}|source:{st}" for st in ("s2cs", "s2sc", "s0", "sf")}
    ids = Counter(r["id"] for r in I)
    if set(ids) != exp_ids or any(v > 1 for v in ids.values()):
        errors.append(f"{m}: interchange ids incomplete or duplicated ({len(exp_ids - set(ids))} missing, "
                      f"{len(set(ids) - exp_ids)} unexpected, {sum(v > 1 for v in ids.values())} duplicated)")
    bad, none = 0, {}
    for r in I:
        if r["stype"] == "none":
            none[(r["grid"], r["t"], r["feat"])] = r["pred"]
    for r in I:
        if r["stype"].startswith("source:"):
            continue
        it = tgt[f"{r['grid']}|{r['t']}|{r['feat']}"]
        v = it["vals"]
        ok = (r["target"] == it["target"] and r["vals"] == v and r["correct"] == (r["pred"] == it["target"])
              and r["at_b"] == (r["pred"] == v[r["b"]]) and r["at_c"] == (r["pred"] == v[r["c"]])
              and r["at_m"] == (r["pred"] == v[r["m"]]) and r["at_o"] == (r["pred"] == v[r["o"]])
              and r["m"] == (r["b"] if r["feat"] == "color" else r["c"]))
        bad += not ok
        if r["option_mass"] < 0.5:
            warnings.append(f"{m} interchange {r['id']} option mass {r['option_mass']:.2f}")
    l0 = sum(1 for r in I if r.get("layer") == 0 and r["pred"] != none[(r["grid"], r["t"], r["feat"])])
    if bad:
        errors.append(f"{m}: {bad} interchange rows disagree with the rebuild")
    if l0:
        errors.append(f"{m}: layer-0 patch changed {l0} answers (must be 0)")
    print(f"{m}: interchange {len(I)} rows, {NL} layers, patched layers {layers}, mismatches {bad}, layer-0 changes {l0}")
print(f"warnings (option mass < 0.5): {len(warnings)}")
for w in warnings[:20]:
    print("  ", w)
if errors:
    print("ERRORS:")
    for e in errors:
        print("  ", e)
    sys.exit(1)
print("ALL STRUCTURAL CHECKS PASS")
