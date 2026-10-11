"""P23 arm G independent validator (tagged grids). Exit status 1 on any error.
Groups are rebuilt from the seeds (experiments/escape/p23_tagged_grid.groups, as the run did); every target is recomputed
from the prompt TEXT and the overlay's tag arrangement: the operation sentence is parsed (tags), the queried tag and
feature are parsed from the question, tags are mapped to positions through the arrangement drawn in that image, and
values come from the grid metadata. Checks: arrangement is a permutation of 1..9; the permuted overlay is a derangement
of the aligned one (every tag moves); question tokens name the same tag in source and target; target text identical
across overlays; per row: target, correct flag, the position and name predictions (value at the source's addressed
position vs the value of the tile carrying the addressed tag in this overlay), completeness, identity exact.
Usage: PYTHONPATH=$PWD python analysis/p23g_validate.py <model> <lo-hi> [<tag>]"""
import json
import re
import sys
from collections import Counter

from experiments.escape.p17_split import grid
from experiments.escape.p23_tagged_grid import behaviour_items, groups

model, gr = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else "dev"
lo, hi = map(int, gr.split("-"))
errors = []
err = lambda m: errors.append(m) if len(errors) < 60 else None
VAL = lambda G, pos, f: G["cols"][pos] if f == "color" else G["shapes"][pos]


def derive(prompt, G, arr):
    """Target from the text: execute 'Tile X takes the color [and the shape] of tile Y [and the shape of tile Z]'."""
    pos = {v: k for k, v in arr.items()}
    q = re.search(r"code of the (color|shape) of tile (\d)\? Answer with one letter\.$", prompt)
    f, Q = q[1], int(q[2])
    val = {k: {"color": G["cols"][k], "shape": G["shapes"][k]} for k in range(9)}
    op = re.search(r"^1\. (.*)$", prompt, re.M)
    if op:
        s = op[1]
        m = re.fullmatch(r"Tile (\d) takes the color and the shape of tile (\d)\.", s)
        if m:
            dst, srcs = int(m[1]), {"color": int(m[2]), "shape": int(m[2])}
        else:
            m = re.fullmatch(r"Tile (\d) takes the (color|shape) of tile (\d) and the (color|shape) of tile (\d)\.", s)
            assert m and m[2] != m[4], s
            dst, srcs = int(m[1]), {m[2]: int(m[3]), m[4]: int(m[5])}
        snap = {k: dict(v) for k, v in val.items()}
        for ff, t in srcs.items():
            val[pos[dst]][ff] = snap[pos[t]][ff]
    return val[pos[Q]][f], f, Q


G_all = {g["key"]: g for g in groups(lo, hi)}
for key, g in G_all.items():
    a, p = g["target"]["aligned"], g["target"]["permuted"]
    if sorted(a["arr"].values()) != list(range(1, 10)) or sorted(p["arr"].values()) != list(range(1, 10)):
        err(f"{key}: arrangement not a permutation")
    pa, pp = {v: k for k, v in a["arr"].items()}, {v: k for k, v in p["arr"].items()}
    if any(pa[t] == pp[t] for t in range(1, 10)):
        err(f"{key}: permuted overlay leaves a tag in place")
    if a["prompt"] != p["prompt"]:
        err(f"{key}: target text differs between overlays")
    qa = a["prompt"].rsplit("\n", 1)[1]
    for st, s in g["src"].items():
        if s["prompt"].rsplit("\n", 1)[1] != qa:
            err(f"{key}: question differs for {st}")
R = [json.loads(l) for l in open(f"results/{model}/p23g_routes_{tag}.jsonl")]
for k, n in Counter(r["id"] for r in R).items():
    if n > 1:
        err(f"duplicate {k}")
lstar = R[0]["lstar"]
layers = sorted({r["layer"] for r in R if r["overlay"] == "aligned" and r["stype"] == "s0"})
want = set()
for key in G_all:
    want |= {f"{key}|aligned|none|None", f"{key}|permuted|none|None", f"{key}|aligned|self|{lstar}",
             f"{key}|permuted|self|{lstar}"}
    want |= {f"{key}|aligned|{st}|{l}" for st in ("s2cs", "s2sc", "s0", "sf") for l in layers}
    want |= {f"{key}|permuted|{st}|{lstar}" for st in ("s2cs", "s2sc", "s0", "sf")}
if {r["id"] for r in R} != want:
    err(f"row set differs ({len({r['id'] for r in R} ^ want)})")
for r in R:
    g = G_all["|".join(r["id"].split("|")[:4])]
    x = g["target"][r["overlay"]]
    T = grid(g["T"])
    tgt, f, Q = derive(x["prompt"], T, x["arr"])
    if r["target"] != tgt or r["correct"] != (r["pred"] == tgt):
        err(f"{r['id']}: target / correct")
    if r["stype"] in ("s2cs", "s2sc", "s0", "sf"):
        S = grid(g["S"])
        stgt, _, _ = derive(g["src"][r["stype"]]["prompt"], S, g["src"][r["stype"]]["arr"])
        if r["s_correct"] != (r["s_pred"] == stgt):
            err(f"{r['id']}: source correct flag")
        # addressed tag in the source text: q's tag for sf, b's tag for s0, the asked feature's source tag for s2
        op = re.search(r"^1\. (.*)$", g["src"][r["stype"]]["prompt"], re.M)[1]
        if r["stype"] == "sf":
            atag = Q
        elif r["stype"] == "s0":
            atag = int(re.fullmatch(r"Tile \d takes the color and the shape of tile (\d)\.", op)[1])
        else:
            atag = int(re.search(rf"the {f} of tile (\d)", op)[1])
        spos = {v: k for k, v in g["src"][r["stype"]]["arr"].items()}[atag]
        npos = {v: k for k, v in x["arr"].items()}[atag]
        if r["at_src_pos"] != (r["pred"] == VAL(T, spos, f)) or r["at_name_pos"] != (r["pred"] == VAL(T, npos, f)):
            err(f"{r['id']}: position / name predictions")
        if r["overlay"] == "aligned" and spos != npos:
            err(f"{r['id']}: aligned overlay separates position and name")
        if r["overlay"] == "permuted" and spos == npos:
            err(f"{r['id']}: permuted overlay does not separate position and name")
    if r["stype"] == "self" and not (r["same_as_none"] and r["max_abs_score_diff"] <= 1e-3):
        err(f"{r['id']}: identity not exact")
B = [json.loads(l) for l in open(f"results/{model}/p23g_behaviour_{tag}.jsonl")]
items = {x["id"]: x for x in behaviour_items(lo, hi)}
if {r["id"] for r in B} != set(items):
    err("behaviour item set differs")
for r in B:
    x = items.get(r["id"])
    if x is None:
        continue
    tgt, _, _ = derive(x["prompt"], grid(x["grid"]), x["arr"])
    if r["target"] != tgt or r["correct"] != (r["pred"] == tgt):
        err(f"{r['id']}: readback target")
print(f"{model} arm G {tag}: {len(R)} route rows, {len(B)} behaviour rows, {len(errors)} errors")
for e in errors:
    print("  ", e)
sys.exit(1 if errors else 0)
