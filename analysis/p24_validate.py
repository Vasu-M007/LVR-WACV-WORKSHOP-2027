"""P24 independent validator (adapted from analysis/p22_validate.py). Exit status 1 on any error.
Prompts are rebuilt from the seeds (experiments/escape/p22_fields.build, as the run did); every target, option set and
field order is recomputed from the prompt TEXT (labelled lines or, for images, the grid metadata; operation sentences
parsed and executed by analysis/provenance.py; code lines and the answer form parsed), never from the generator's
labels. Checks: completeness (grid x triple x sequence x condition x interface once), duplicates, targets, options,
field order, shared colour/shape code books across C, S and the two-field interfaces of one context, predictions among
the options, correct flags (two-field: both fields), forced arm present exactly for TFcs/TFsc on RB, E2, S2cs, S2sc and
consistent with the greedy answer.
Usage: PYTHONPATH=$PWD python analysis/p24_validate.py results/<model>/p24_<tag>.jsonl lo-hi [L A]"""
import json
import re
import sys
from collections import Counter, defaultdict

from analysis.provenance import GRID_CELLS, parse_ops, run
from experiments.escape.p17_split import grid
from experiments.escape.p24_exchange_fields import build

path, gr = sys.argv[1], sys.argv[2]
conds = sys.argv[3:] or ["L", "A"]
lo, hi = map(int, gr.split("-"))
R = [json.loads(l) for l in open(path)]
errors = []
err = lambda m: errors.append(m) if len(errors) < 60 else None
for k, n in Counter(r["id"] for r in R).items():
    if n > 1:
        err(f"duplicate {k}")
rows = {r["id"]: r for r in R}
want = build(lo, hi, conds)
if set(rows) != {it["id"] for it in want}:
    err(f"item set differs: {len(set(rows) ^ {it['id'] for it in want})}")


def codes(p, name):
    m = re.search(rf"^{name} codes: (.*)\.$", p, re.M)
    return {l: v for v, l in (x.rsplit(" = ", 1) for x in m[1].split(", "))} if m else None


books = defaultdict(dict)
for it in want:
    r = rows.get(it["id"])
    if r is None:
        continue
    p = it["prompt"]
    G = grid(it["grid"])
    lines = {m[0]: (m[1], m[2]) for m in re.findall(r"^([a-z-]+): (\w+) (\w+)$", p, re.M)}
    if it["cond"] == "L":
        init = {c: {"color": lines[c][0], "shape": lines[c][1]} for c in GRID_CELLS}
    else:
        if lines:
            err(f"{it['id']}: image prompt lists the grid")
        init = {GRID_CELLS[k]: {"color": G["cols"][k], "shape": G["shapes"][k]} for k in range(9)}
    ops = parse_ops("\n".join(l for l in p.split("\n") if re.match(r"^\d+\. ", l)), GRID_CELLS)
    qline = p.rsplit("\n", 1)[1]   # the question is the last line; operation sentences also mention cells
    cell = re.search(r"the tile in the ([a-z-]+) cell", qline)[1]
    fin = run(init, ops, ("color", "shape"))[0][cell]
    ctx = (it["cond"], it["grid"], it["t"], it["seq"])
    cb, sb, tb = codes(p, "Color"), codes(p, "Shape"), codes(p, "Tile")
    if tb is not None:   # J9
        if r["target"] != f"{fin['color']} {fin['shape']}" or r["opts"] != tb or len(tb) != 9:
            err(f"{it['id']}: J9 target/options")
        if not p.endswith("Answer in the form: Tile code: <letter>."):
            err(f"{it['id']}: J9 answer form")
        if r["pred"] not in tb.values() or r["correct"] != (r["pred"] == r["target"]):
            err(f"{it['id']}: J9 prediction")
        continue
    books[ctx].setdefault("color", cb)
    books[ctx].setdefault("shape", sb)
    if books[ctx]["color"] != cb or books[ctx]["shape"] != sb:
        err(f"{it['id']}: code books differ within the context")
    one = re.search(r"Answer in the form: (Color|Shape) code: <letter>\.$", p)
    two = re.search(r"Answer in the form: (Color|Shape) code: <letter>\. (Color|Shape) code: <letter>\.$", p)
    if two:
        order = [two[1].lower(), two[2].lower()]
        if order != r["order"] or set(order) != {"color", "shape"}:
            err(f"{it['id']}: field order")
        bk = {"color": cb, "shape": sb}
        if r["opts1"] != bk[order[0]] or r["opts2"] != bk[order[1]]:
            err(f"{it['id']}: field options")
        if r["target1"] != fin[order[0]] or r["target2"] != fin[order[1]]:
            err(f"{it['id']}: field targets")
        if r["pred1"] not in bk[order[0]].values() or r["pred2"] not in bk[order[1]].values():
            err(f"{it['id']}: predictions outside options")
        if r["correct"] != (r["pred1"] == fin[order[0]] and r["pred2"] == fin[order[1]]):
            err(f"{it['id']}: correct flag")
        want_forced = it["iface"].startswith("TF")
        if want_forced != ("forced2" in r):
            err(f"{it['id']}: forced arm presence")
        if "forced2" in r:
            if set(r["forced2"]) != set(bk[order[0]].values()):
                err(f"{it['id']}: forced arm values")
            elif r["forced2"][r["pred1"]]["pred"] != r["pred2"]:
                err(f"{it['id']}: forced arm disagrees with the greedy answer")
    elif one:
        f = one[1].lower()
        if r["target"] != fin[f] or r["opts"] != (cb if f == "color" else sb):
            err(f"{it['id']}: single-field target/options")
        if r["pred"] not in r["opts"].values() or r["correct"] != (r["pred"] == fin[f]):
            err(f"{it['id']}: single-field prediction")
    else:
        err(f"{it['id']}: unknown answer form")
print(f"{path}: {len(R)} rows, {len(errors)} errors")
for e in errors:
    print("  ", e)
sys.exit(1 if errors else 0)
