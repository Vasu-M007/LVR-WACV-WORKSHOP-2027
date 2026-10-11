"""P23 post hoc analyses (exploratory; not registered). Writes results/p23_posthoc.txt.
  1. Pairing-induced shape correspondence: for each direction of each confirmation pair, which target role sits nearest
     the source's q, b and c (location coincidences), and the shape identities S.q = T.c, S.b = T.b, S.c = T.q that the
     pairing rule of tools/p23_select.py implies.
  2. Per-object answer rates under each patch (colour questions, original overlay, L*): target objects whose colour is
     unique in the scene and is not the correct answer, split by whether they share the shape of the source's addressed
     object (q for sf, b for s0 / s2), and whether they are the role the registered address test expects (c for sf,
     b otherwise). If the tagged object were addressed, it would beat other objects of the same shape.
  3. P19 grids: answers at the target instruction's objects (d or e) and at b under each patch (cf. addendum 34b).
Usage: python analysis/p23_posthoc.py [models...]"""
import json
import math
import sys
from collections import Counter, defaultdict

from experiments.escape.p17_split import triples

MODELS = sys.argv[1:] or ["internvl3.5-8b", "gemma3-27b-4bit", "qwen2.5-vl-7b", "qwen2.5-vl-32b-4bit"]
LSTAR19 = {"internvl3.5-8b": 22, "qwen2.5-vl-7b": 22, "gemma3-27b-4bit": 37, "qwen2.5-vl-32b-4bit": 51}
P = {p["pair"]: p for p in json.load(open("data/clevr/p23_pairs.json"))["pairs"]}
out = []
cnt = {r: Counter() for r in "qbc"}
for p in P.values():
    if p["split"] != "conf":
        continue
    for si, ti in ((0, 1), (1, 0)):
        S, T = p["members"][si], p["members"][ti]
        for r in "qbc":
            xy = S["objects"][S["roles"][r]]["pixel_coords"][:2]
            j = min(range(len(T["objects"])), key=lambda i: math.dist(T["objects"][i]["pixel_coords"][:2], xy))
            cnt[r][next((k for k, v in T["roles"].items() if v == j), "other")] += 1
out.append("1. Nearest target object to the source's role object (316 directions): " +
           "; ".join(f"source {r}: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt[r].items())) for r in "qbc"))
ADDR = {"sf": "q", "s0": "b", "s2cs": "b", "s2sc": "b"}
for M in MODELS:
    try:
        R = [json.loads(l) for l in open(f"results/{M}/p23_routes_conf.jsonl")]
    except FileNotFoundError:
        continue
    R = [r for r in R if r.get("overlay") == "orig" and r.get("feat") == "color" and r.get("layer") == r.get("lstar")]
    out.append(f"== {M}")
    for st in ("sf", "s0", "s2cs", "s2sc"):
        agg = defaultdict(list)
        for r in [x for x in R if x["stype"] == st]:
            p = P[r["pair"]]
            T = next(m for m in p["members"] if m["image_index"] == r["scene"])
            S = next(m for m in p["members"] if m["image_index"] == r["s_scene"])
            so = S["objects"][S["roles"][ADDR[st]]]
            role_of = {v: k for k, v in T["roles"].items()}
            expected = "c" if st == "sf" else "b"
            cols = [o["color"] for o in T["objects"]]
            for i, o in enumerate(T["objects"]):
                if cols.count(o["color"]) != 1 or o["color"] == r["target"]:
                    continue
                key = ("same shape" if o["shape"] == so["shape"] else "other shape",
                       f"role {expected}" if role_of.get(i) == expected else "other object")
                agg[key].append(r["pred"] == o["color"])
        out.append(f"  2. {st}: " + "; ".join(f"{a}, {b}: {sum(v) / len(v):.3f} (n = {len(v)})" for (a, b), v in sorted(agg.items())))
    try:
        R19 = [json.loads(l) for l in open(f"results/{M}/p19_routes_conf.jsonl")]
    except FileNotFoundError:
        continue
    parts = []
    for st in ("none", "sf", "s0", "s2cs", "x1u"):
        rr = [r for r in R19 if r["stype"] == st and (st == "none" or r["layer"] == LSTAR19[M])]
        de = b = 0
        for r in rr:
            q, bb, c, d, e = triples(r["grid"])[r["t"]]
            de += r["pred"] in (r["vals"][d], r["vals"][e])
            b += r["pred"] == r["vals"][bb]
        parts.append(f"{st}: d/e {de / len(rr):.3f}, b {b / len(rr):.3f}")
    out.append("  3. P19 grids: " + "; ".join(parts))
open("results/p23_posthoc.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
