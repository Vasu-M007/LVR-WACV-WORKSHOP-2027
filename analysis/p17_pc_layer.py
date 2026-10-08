"""P17: fixes Ministral's interchange layer from its practice-grid pilot (rule fixed in Amendment 29 before its data):
the window layer (0.5-0.9 of depth) with the largest positive-control effect (s0 sources, whole copy from b: share of
target answers at b, patched minus unpatched). Prints ONLY the positive-control profile, never the s2 contrast.
Usage: PYTHONPATH=$PWD python analysis/p17_pc_layer.py results/ministral3-14b/p17_interchange_pilot.jsonl"""
import json
import sys

rows = [json.loads(l) for l in open(sys.argv[1])]
NL = rows[0]["n_layers"]
none = {(r["grid"], r["t"], r["feat"]): r["at_b"] for r in rows if r["stype"] == "none"}
base = sum(none.values()) / len(none)
W = sorted({round(f * NL) for f in (0.5, 0.6, 0.7, 0.8, 0.9)})
prof = {}
for layer in sorted({r["layer"] for r in rows if r["stype"] == "s0"}):
    s0 = [r["at_b"] for r in rows if r["stype"] == "s0" and r["layer"] == layer]
    prof[layer] = sum(s0) / len(s0) - base
    print(f"layer {layer:3d} ({layer / NL:.2f}){' W' if layer in W else '  '}: PC b-share effect {prof[layer]:+.3f}")
best = max(W, key=lambda l: prof.get(l, -9))
print(f"chosen layer: {best} (depth {best / NL:.2f}), PC {prof[best]:+.3f}")
