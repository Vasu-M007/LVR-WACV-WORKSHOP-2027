"""P19 pilot gate (amendment 30). Prints ONLY competence numbers and the positive-control layer profile; the s2 and x1u
sources are not run in the pilot, so no target-effect number exists to look at.

Competence (practice grids 1900-1919, P17 image items, results/<model>/p19_gate.jsonl), grid bootstrap, 95% intervals:
  readback >= 0.80 for each feature; whole-tile copy (S0) accuracy >= 0.50 for each feature; valid answers (the
  answer-option probability mass >= 0.5) >= 0.95 over all gate items.
Layer (practice grids 1920-1939, results/<model>/p19_routes_pilot.jsonl): the layer in the 0.5-0.9 depth window with the
  largest positive-control effect (s0 sources: share of target answers at b, patched minus unpatched); it must be
  >= 0.10. Identity: every self-patch must reproduce the unpatched answer.
Usage: PYTHONPATH=$PWD python analysis/p19_gate.py [models...]"""
import json
import sys
from collections import defaultdict

import numpy as np

MODELS = sys.argv[1:] or ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit", "qwen2.5-vl-32b-4bit"]


def boot(rows, fn, key="grid", nb=2000):
    d = defaultdict(list)
    for r in rows:
        d[r[key]].append(float(fn(r)))
    cl = sorted(d)
    s = np.array([sum(d[c]) for c in cl])
    n = np.array([len(d[c]) for c in cl])
    rng = np.random.default_rng(0)
    bs = [s[p].sum() / n[p].sum() for p in (rng.integers(0, len(cl), len(cl)) for _ in range(nb))]
    return round(float(s.sum() / n.sum()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)


for m in MODELS:
    print(f"== {m}")
    try:
        G = [json.loads(l) for l in open(f"results/{m}/p19_gate.jsonl")]
    except FileNotFoundError:
        print("  no gate file")
        continue
    ok = True
    for f in ("color", "shape"):
        rb = boot([r for r in G if r["family"] == "RB" and r["cond"] == "A" and r["feat"] == f], lambda r: r["correct"])
        s0 = boot([r for r in G if r["family"] == "S0" and r["cond"] == "A" and r["feat"] == f], lambda r: r["correct"])
        ok &= rb[0] >= 0.80 and s0[0] >= 0.50
        print(f"  {f}: readback {rb}  S0 copy accuracy {s0}")
    val = boot(G, lambda r: r["option_mass"] >= 0.5)
    ao = boot([r for r in G if r["cond"] == "AO"], lambda r: r["correct"])
    ok &= val[0] >= 0.95
    print(f"  valid answers {val}  readback follows the image shown (AO) {ao}")
    try:
        R = [json.loads(l) for l in open(f"results/{m}/p19_routes_pilot.jsonl")]
    except FileNotFoundError:
        print(f"  competence gate: {'PASS' if ok else 'FAIL'}; no calibration file")
        continue
    assert not any(r["stype"] in ("s2cs", "s2sc", "x1u") for r in R)
    NL = R[0]["n_layers"]
    none = [r for r in R if r["stype"] == "none"]
    base = sum(r["at_b"] for r in none) / len(none)
    S = [r for r in R if r["stype"] == "self"]
    print(f"  identity: {sum(r['same_as_none'] for r in S)}/{len(S)} self-patches reproduce the unpatched answer; "
          f"max |score change| {max(r['max_abs_score_diff'] for r in S):.2e}")
    W = sorted({round(f * NL) for f in (0.5, 0.6, 0.7, 0.8, 0.9)})
    prof = {}
    for layer in sorted({r["layer"] for r in R if r["stype"] == "s0"}):
        s0 = [r for r in R if r["stype"] == "s0" and r["layer"] == layer]
        prof[layer] = sum(r["at_b"] for r in s0) / len(s0) - base
        valid = sum(r["option_mass"] >= 0.5 for r in s0) / len(s0)
        print(f"  layer {layer:3d} ({layer / NL:.2f}){' W' if layer in W else '  '}: PC b-share effect {prof[layer]:+.3f}"
              f"  valid {valid:.2f}")
    best = max((l for l in W if l in prof), key=lambda l: prof[l])
    ok_pc = prof[best] >= 0.10
    print(f"  chosen layer {best} (depth {best / NL:.2f}), PC {prof[best]:+.3f}; positive control "
          f"{'PASS' if ok_pc else 'FAIL'}; competence gate {'PASS' if ok else 'FAIL'}")
