"""Independent validator for P16 (PREREG amendment 28). Rebuilds every grid, operation and answer from the seeds
without the experiment script, and checks every target and source row, completeness, and the layer-0 identity.
Usage: PYTHONPATH=$PWD python analysis/p16_validate.py [--tag conf] [--grids 680-719]"""
import argparse
import sys
import json
import random
from collections import Counter

from experiments.escape.feature_swap import COLS, SHAPES
from gridsim.grid import CODE_POOL
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS

MODELS = ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit", "qwen2.5-vl-32b-4bit"]
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="conf")
ap.add_argument("--grids", default="680-719")
ap.add_argument("--out", default="results/p16_validation.txt")
a = ap.parse_args()
lo, hi = map(int, a.grids.split("-"))
N = hi - lo + 1


def feats(g):
    sh = SHAPES[:]
    random.Random(f"fshape-{g}").shuffle(sh)
    rng = random.Random(f"fcode-{g}")
    codes = rng.sample(CODE_POOL, 18)
    return {"color": grid_colours(g), "shape": sh}, {"color": dict(zip(COLS, codes[:9])), "shape": dict(zip(SHAPES, codes[9:]))}


def expected():
    exp = {}
    for g in range(lo, hi + 1):
        s = lo + ((g - lo + N // 2) % N)
        for net in random.Random(f"p16pairs-{g}").sample(PAIRS, 3):
            for q in net:
                p = net[1] if q == net[0] else net[0]
                rest = [k for k in range(9) if k not in (q, p)]
                for f in ("color", "shape"):
                    rng = random.Random(f"p16-{g}-{q}-{p}-{f}")
                    tpair = sorted(rng.sample(rest, 2))
                    spair = sorted(rng.sample(rest, 2))
                    exp[f"{g}|{q}|{p}|{f}"] = dict(g=g, s=s, q=q, p=p, f=f, tpair=tpair, spair=spair)
    return exp


EXP = expected()
lines, bad = [], 0
for m in MODELS:
    try:
        rows = [json.loads(l) for l in open(f"results/{m}/esc_p16_{a.tag}.jsonl")]
    except FileNotFoundError:
        lines.append(f"{m}: no file")
        continue
    errs = Counter()
    tgt = [r for r in rows if not r["stype"].startswith("source")]
    src = [r for r in rows if r["stype"].startswith("source")]
    layers = sorted({r["layer"] for r in tgt if r["layer"] is not None})
    ids = Counter(r["id"] for r in rows)
    dup = sum(v > 1 for v in ids.values())
    if dup:
        errs["duplicate ids"] += dup
    want = len(EXP) * (1 + 4 * len(layers)) + 4 * len(EXP)
    if len(rows) != want:
        errs[f"row count {len(rows)} != {want}"] += 1
    none = {}
    for r in tgt:
        key = r["id"].rsplit("|", 2)[0]
        e = EXP.get(key)
        if e is None:
            errs["unknown target"] += 1
            continue
        V, _ = feats(e["g"])
        VS, CS = feats(e["s"])
        v = V[e["f"]]
        if r["target"] != v[e["q"]] or r["partner_val"] != v[e["p"]] or r["tpair"] != e["tpair"]:
            errs["target/partner/pair"] += 1
        if r["correct"] != (r["pred"] == v[e["q"]]) or r["partner"] != (r["pred"] == v[e["p"]]):
            errs["target flags"] += 1
        if r["stype"] == "none":
            none[key] = r["pred"]
            continue
        vs = VS[e["f"]]
        cell = vs.index(r["s_pred"])
        if r["s_cell"] != cell or r["address"] != v[cell] or r["content"] != r["s_pred"]:
            errs["address/content"] += 1
        if r["s_leak"] != (r["s_pred"] == vs[e["p"]]):
            errs["source leak flag"] += 1
        want_src = vs[e["q"]] if r["stype"] in ("lk", "sf") else vs[e["p"]]
        if r["s_correct"] != (r["s_pred"] == want_src):
            errs["source correct flag"] += 1
        if r["s_letter"] != CS[e["f"]][r["s_pred"]]:
            errs["source letter"] += 1
    for r in tgt:
        if r["layer"] == 0 and r["pred"] != none.get(r["id"].rsplit("|", 2)[0]):
            errs["layer-0 patch changed the answer"] += 1
    opmap = {"lk": {"color": "shp", "shape": "col"}, "mv": {"color": "col", "shape": "shp"}}
    for r in src:
        key = r["id"].rsplit("|", 1)[0]
        e = EXP[key]
        st = r["stype"].split(":")[1]
        op = opmap[st][e["f"]] if st in opmap else "obj"
        pair = e["spair"] if st == "sf" else sorted((e["q"], e["p"]))
        VS, _ = feats(e["s"])
        vs = VS[e["f"]]
        if r["grid"] != e["s"] or r["op"] != op or sorted(r["pair"]) != pair:
            errs["source op/pair/grid"] += 1
        if r["target"] != (vs[e["q"]] if st in ("lk", "sf") else vs[e["p"]]):
            errs["source answer"] += 1
    low = sum(r["option_mass"] < 0.5 for r in rows)
    bad += sum(errs.values())
    lines.append(f"{m}: {len(rows)} rows, layers {layers}; errors: {dict(errs) if errs else 'none'}; "
                 f"option mass < 0.5 in {low} rows (flag only)")
lines.append("ALL CHECKS PASSED" if bad == 0 else f"CHECKS FAILED ({bad})")
print("\n".join(lines))
if a.tag == "conf":
    open(a.out, "w").write("\n".join(lines) + "\n")
sys.exit(1 if bad else 0)
