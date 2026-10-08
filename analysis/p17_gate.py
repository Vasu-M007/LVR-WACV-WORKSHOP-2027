"""P17 pilot gate (fixed in docs/RETHINK_2026_10_08.md, section 6.1, before any P17 data). Prints ONLY competence and
validity numbers; it never computes which source a split-source answer came from (the registered contrast).
  1 readback >= 0.90 (labelled text) and >= 0.80 (image)
  2 S0 (whole copy) accuracy >= 0.50 (labelled text)
  3 S2 any-source rate P(answer in {b's value, c's value}) >= 0.50 (labelled text)
  4 median option mass >= 0.90 in every condition x family
  5 the X family enters a model only if O2 accuracy >= 0.25 (labelled text)
New-model competence gate (section 5), with --newmodel and a P15-style run (feature_swap.py, practice grids):
  readback >= 0.90 per feature; whole-tile one-swap accuracy >= 0.50; one-feature exchange, moved feature >= 0.25;
  median option mass >= 0.90 per condition; top token outside the code letters <= 10%.
Usage: python analysis/p17_gate.py results/<model>/p17_pilot.jsonl  |  --newmodel results/<model>/<feature run>.jsonl"""
import json
import statistics
import sys
from collections import defaultdict

from gridsim.grid import CODE_POOL


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def invalid(top):
    t = top.strip().strip("*").strip()
    return not (len(t) == 1 and t.upper() in CODE_POOL)


if sys.argv[1] == "--newmodel":
    rows = [json.loads(l) for l in open(sys.argv[2])]
    L = [r for r in rows if r["cond"] == "L"]
    rb = {f: mean([r["correct"] for r in L if r["depth"] == "readback" and r["feat"] == f]) for f in ("color", "shape")}
    obj = mean([r["correct"] for r in L if r["depth"] == "n1" and r["op"] == "obj"])
    moved = mean([r["correct"] for r in L if r["depth"] == "n1" and r["op"] in ("col", "shp") and r["changed"]])
    om = defaultdict(list)
    for r in L:
        om[(r["depth"], r["op"])].append(r["option_mass"])
    med = {k: statistics.median(v) for k, v in om.items()}
    inv = mean([invalid(r["top_token"]) for r in L]) if "top_token" in L[0] else float("nan")
    ok = min(rb.values()) >= 0.90 and obj >= 0.50 and moved >= 0.25 and min(med.values()) >= 0.90 and not inv > 0.10
    print(f"readback {rb}; one whole swap {obj:.3f}; one-feature moved {moved:.3f}; "
          f"min median option mass {min(med.values()):.3f}; invalid top token {inv:.3f}; GATE {'PASS' if ok else 'FAIL'}")
    raise SystemExit

rows = [json.loads(l) for l in open(sys.argv[1])]
G = [r for r in rows if r["task"] == "grid"]
B = [r for r in rows if r["task"] == "boxes"]
out, ok = {}, True
for c in ("L", "A"):
    out[f"readback {c}"] = mean([r["correct"] for r in G if r["cond"] == c and r["family"] == "RB"])
    out[f"S0 accuracy {c}"] = mean([r["correct"] for r in G if r["cond"] == c and r["family"] == "S0"])
    out[f"S2 any-source {c}"] = mean([r["ans_cell"] in (r["b"], r["c"]) for r in G if r["cond"] == c and r["family"] == "S2"])
    out[f"O2 accuracy {c}"] = mean([r["correct"] for r in G if r["cond"] == c and r["family"] == "O2"])
out["image follows the shown grid (AO readback)"] = mean([r["correct"] for r in G if r["cond"] == "AO"])
if B:
    out["boxes readback"] = mean([r["correct"] for r in B if r["family"] == "RB"])
    out["boxes S0 accuracy"] = mean([r["correct"] for r in B if r["family"] == "S0"])
    out["boxes S2 any-source"] = mean([r["ans_cell"] in (r["b"], r["c"]) for r in B if r["family"] == "S2"])
om = defaultdict(list)
for r in rows:
    if "option_mass" in r:
        om[(r["task"], r["cond"], r["family"])].append(r["option_mass"])
med = {k: statistics.median(v) for k, v in om.items()}
inv = mean([invalid(r["top_token"]) for r in rows if "top_token" in r])
for k, v in out.items():
    print(f"{k:45s} {v:.3f}")
low = {k: round(v, 3) for k, v in med.items() if v < 0.90}
print(f"{'min median option mass':45s} {min(med.values()):.3f}  below 0.90: {low or 'none'}")
print(f"{'top token outside the code letters':45s} {inv:.3f}")
gate = dict(g1=out["readback L"] >= 0.90 and not out["readback A"] < 0.80, g2=out["S0 accuracy L"] >= 0.50,
            g3=out["S2 any-source L"] >= 0.50,
            g4=min(v for k, v in med.items() if k[:2] == ("grid", "L")) >= 0.90)   # "in text": the primary labelled arm
print("GATE (text, items 1-4):", gate, "->", "GO" if all(gate.values()) else "NO-GO")
print("X family included (O2 accuracy L >= 0.25):", out["O2 accuracy L"] >= 0.25)
