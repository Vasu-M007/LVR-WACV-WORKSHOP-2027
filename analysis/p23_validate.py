"""P23 independent validator. Exit status 1 on any error.
Prompts are rebuilt from the frozen selection (experiments/transfer/p23_scene_routes builders, as the run did); every
target is recomputed from the prompt TEXT: the operation sentence is parsed and executed by analysis/provenance.py, the
queried tag and feature are parsed from the question, tags are mapped to objects through the scene's tag table (with
b/c exchanged on the swapped overlay) and values come from the official CLEVR metadata; code lines are parsed from the
text. Checks: selection (scenes disjoint from P21, pairs disjoint, role tags equal across a pair, six distinct q/b/c
colours, the shape constraint, colour code books giving five distinct predictions); per row: target, target values at
q/b/c/d/e, options, prediction among options, correct flag; routes: completeness of every group (sources, layers,
overlays, source rows), identical question tokens are asserted by the run itself; identity patches exact.
Usage: PYTHONPATH=$PWD python analysis/p23_validate.py <model> <split> [behaviour|routes ...]"""
import json
import re
import sys
from collections import Counter, defaultdict

from analysis.provenance import parse_ops, run
from experiments.transfer import p23_scene_routes as G

model, split = sys.argv[1], sys.argv[2]
modes = sys.argv[3:] or ["behaviour", "routes"]
errors = []
err = lambda m: errors.append(m) if len(errors) < 60 else None
D = json.load(open("data/clevr/p23_pairs.json"))
P21 = {s["image_index"] for s in json.load(open("data/clevr/p21_scenes.json"))}

# ------------------------------------------------------------------ selection
seen = Counter()
for p in D["pairs"]:
    m0, m1 = p["members"]
    for m in (m0, m1):
        seen[m["image_index"]] += 1
        if m["image_index"] in P21:
            err(f"pair {p['pair']}: scene {m['image_index']} was used by P21")
    for r in "qbcde":
        if m0["tags"][str(m0["roles"][r])] != m1["tags"][str(m1["roles"][r])]:
            err(f"pair {p['pair']}: role {r} tags differ")
    col = lambda m, r: m["objects"][m["roles"][r]]["color"]
    shp = lambda m, r: m["objects"][m["roles"][r]]["shape"]
    if len({col(m, r) for m in (m0, m1) for r in "qbc"}) != 6:
        err(f"pair {p['pair']}: q/b/c colours not six distinct")
    if not (shp(m0, "c") == shp(m1, "q") and shp(m1, "c") == shp(m0, "q")):
        err(f"pair {p['pair']}: shape constraint")
    for d, (si, ti) in (("01", (0, 1)), ("10", (1, 0))):
        S, T = p["members"][si], p["members"][ti]
        sb, tb = p["colour_books"][d]["source_color"], p["colour_books"][d]["target_color"]
        tdec = {l: c for c, l in tb.items()}
        for r in "qbc":
            v = col(S, r)
            preds = {col(T, "b"), col(T, "c"), col(T, "q"), v, tdec.get(sb[v])}   # address, other, stale, content, letter
            if len(preds) != 5:
                err(f"pair {p['pair']} dir {d}: predictions not distinct for source role {r}")
for k, n in seen.items():
    if n > 1:
        err(f"scene {k} in {n} pairs")


def code_line(prompt, f):
    m = re.search(rf"^{f.capitalize()} codes: (.*)\.$", prompt, re.M)
    return {l: v for v, l in (x.split(" = ") for x in m[1].split(", "))}


def derive(prompt, member, overlay):
    """Target of a prompt, from its text and the scene metadata."""
    tags = {int(k): v for k, v in member["tags"].items()}
    if overlay == "swap":
        b, c = member["roles"]["b"], member["roles"]["c"]
        tags[b], tags[c] = tags[c], tags[b]
    obj_of = {str(v): k for k, v in tags.items()}
    init = {str(v): {"color": member["objects"][k]["color"], "shape": member["objects"][k]["shape"]} for k, v in tags.items()}
    op = re.search(r"^1\. (.*)$", prompt, re.M)
    ops = parse_ops(op[1], list(init)) if op else []
    q = re.search(r"what is the code of the (color|shape) of object (\d+)\? Answer with one letter\.$", prompt)
    fin = run(init, ops, ("color", "shape"))[0]
    return fin[q[2]][q[1]], q[1], obj_of


by_scene = {m["image_index"]: m for p in D["pairs"] for m in p["members"]}
# ------------------------------------------------------------------ behaviour
if "behaviour" in modes:
    R = [json.loads(l) for l in open(f"results/{model}/p23_behaviour_{split}.jsonl")]
    rows = {r["id"]: r for r in R}
    want = G.behaviour_items(split)
    if Counter(r["id"] for r in R).most_common(1)[0][1] > 1:
        err("behaviour: duplicate ids")
    if set(rows) != {x["id"] for x in want}:
        err(f"behaviour: item set differs ({len(set(rows) ^ {x['id'] for x in want})})")
    for x in want:
        r = rows.get(x["id"])
        if r is None:
            continue
        tgt, f, _ = derive(x["prompt"], by_scene[x["scene"]], x["overlay"])
        book = code_line(x["prompt"], f)
        if tgt != r["target"]:
            err(f"{x['id']}: target {r['target']} != {tgt}")
        if book != r["opts"]:
            err(f"{x['id']}: options")
        if r["pred"] not in book.values() or r["correct"] != (r["pred"] == tgt):
            err(f"{x['id']}: prediction / correct flag")
    print(f"behaviour: {len(R)} rows checked")
# ------------------------------------------------------------------ routes
if "routes" in modes:
    R = [json.loads(l) for l in open(f"results/{model}/p23_routes_{split}.jsonl")]
    R = [r for r in R if r.get("stype") != "marker"]
    if Counter(r["id"] for r in R).most_common(1)[0][1] > 1:
        err("routes: duplicate ids")
    groups = {g["key"]: g for g in G.routes_groups(split)}
    per = defaultdict(list)
    for r in R:
        per[r["id"].split("|")[0] + "|" + r["id"].split("|")[1] + "|" + r["id"].split("|")[2]].append(r)
    if set(per) != set(groups):
        err(f"routes: group set differs ({len(set(per) ^ set(groups))})")
    layers = sorted({r["layer"] for r in R if r["stype"] in ("s2cs", "s0") and r["overlay"] == "orig"})
    lstar = R[0]["lstar"]
    for key, g in groups.items():
        rr = per.get(key, [])
        ids = {r["id"] for r in rr}
        need = {f"{key}|orig|none|None", f"{key}|swap|none|None", f"{key}|orig|self|0", f"{key}|orig|self|{lstar}",
                f"{key}|swap|self|{lstar}"}
        need |= {f"{key}|orig|{st}|{l}" for st in ("s2cs", "s2sc", "s0", "sf", "x1u") for l in layers}
        need |= {f"{key}|swap|{st}|{lstar}" for st in ("s0", "s2cs", "s2sc", "sf", "x1u")}
        need |= {f"{key}|source:{st}" for st in ("s2cs", "s2sc", "s0", "sf", "x1u")}
        if ids != need:
            err(f"{key}: rows differ ({len(ids ^ need)})")
        T = g["T"]
        for ov in ("orig", "swap"):
            tgt, f, obj_of = derive(g["target"]["prompt"], T, ov)
            book = code_line(g["target"]["prompt"], f)
            tv = {r_: T["objects"][T["roles"][r_]][f] for r_ in "qbcde"}
            for r in rr:
                if r.get("overlay") != ov:
                    continue
                if r["target"] != tgt or r["tvals"] != tv:
                    err(f"{r['id']}: target/values")
                if r["pred"] not in book.values() or r["correct"] != (r["pred"] == tgt):
                    err(f"{r['id']}: prediction / correct flag")
                # tag-indexed shares: on the swapped overlay the tag of b sits on the object c
                tb = tv["c"] if ov == "swap" else tv["b"]
                if r["tag_b"] != (r["pred"] == tb):
                    err(f"{r['id']}: tag_b")
                if r["stype"] == "self":
                    # recomputed from the stored rows: same in-book prediction and the same scores as the unpatched
                    # run. (The generator's same_as_none flag compared the row's in-book prediction with the
                    # scorer's argmax over all scored letters, off-book "x:" letters included, so it is False
                    # whenever an off-book letter scores highest; fixed 12 Oct, see docs/PREREG.md, note 34d.)
                    n_ = next(x for x in rr if x["id"] == f"{key}|{ov}|none|None")
                    diff = max(abs(r["scores"][k] - n_["scores"][k]) for k in n_["scores"])
                    if r["pred"] != n_["pred"] or set(r["scores"]) != set(n_["scores"]) or diff > 1e-3:
                        err(f"{r['id']}: identity patch not exact")
        for st, seq in (("s2cs", "S2cs"), ("s2sc", "S2sc"), ("s0", "S0"), ("sf", "W"), ("x1u", "X1u")):
            S = g["S"]
            tgt, f, _ = derive(g["src"][st]["prompt"], S, "orig")
            src_row = next((r for r in rr if r["id"] == f"{key}|source:{st}"), None)
            if src_row and (src_row["target"] != tgt or src_row["correct"] != (src_row["pred"] == tgt)):
                err(f"{key}|source:{st}: target")
    print(f"routes: {len(R)} rows checked, {len(groups)} groups, layers {layers}, L* {lstar}")
print(f"{model} {split}: {len(errors)} errors")
for e in errors:
    print("  ", e)
sys.exit(1 if errors else 0)
