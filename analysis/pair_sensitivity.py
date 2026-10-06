"""Post-hoc sensitivity analysis of P12 and P16 (not registered; prompted by an external review on 7 Oct 2026).

In both interchange studies each grid is a target and also the source grid of its partner (P12: 30 ids away within
340-399; P16: 20 ids away within 680-719), so a source-target pair contributes to two target clusters. The registered
analyses resample target grids. This script re-runs the registered decision code itself (the P12 block of
analysis/analyse_phase2.py and analysis/p16_analysis.py, executed from their source text) with only these changes:
  grid  the registered analysis as it is (must reproduce results/p12_summary.json and results/p16_registered.json:
        asserted for every decision)
  pair  the bootstrap resamples source-target grid pairs (both directions together) instead of target grids
  top   P12 only: every prediction is scored against `top`, the winner among all offered letters (source letters
        included), instead of `pred` (the winner among the target's nine options), which the registered analysis uses
        except when a prediction is a source letter outside the target's options
  pair+top  P12 only: both changes
Nothing else changes (window, 99% intervals, thresholds, resamples, seeds). No new data.
Writes results/pair_sensitivity.json and results/pair_sensitivity.txt.
Usage (repository root): PYTHONPATH=$PWD .venv/bin/python analysis/pair_sensitivity.py"""
import io
import json
import os
import sys
import tempfile
import textwrap

import numpy as np
import pandas as pd


def sub(src, old, new):
    assert src.count(old) == 1, f"expected one occurrence of {old!r}, found {src.count(old)}"
    return src.replace(old, new)


# ------------------------------------------------------------------------------------------------------------ P12
P12_LO, P12_N = 340, 60
p12_pair = lambda g: min(g, P12_LO + ((g - P12_LO + P12_N // 2) % P12_N))
full = open("analysis/analyse_phase2.py").read()
start = full.index('if "p12" in want:\n')
end = full.index("# ------------------------------------------------------------------ P13 (amendment 24)")
block = full[start:end]
block = sub(block, "grids = np.array(sorted(df.grid.unique()))\n        gi = df.grid.map(",
            "grids = np.array(sorted(df[CL].unique()))\n        gi = df[CL].map(")
block = sub(block, 'x["layer"] = x.layer.astype(int)\n', 'x["layer"] = x.layer.astype(int)\n        x["pair"] = x.grid.map(PAIR)\n')
block = sub(block, "np.where(isx, x.top == kv, x.pred == kv)", "np.where(isx | TOP, x.top == kv, x.pred == kv)")
block = sub(block, "np.where(isx, x.b_top == kv, x.b_pred == kv)", "np.where(isx | TOP, x.b_top == kv, x.b_pred == kv)")
block = sub(block, 'with open("results/p12_summary.json", "w") as fh:\n        json.dump(SUMMARY, fh, indent=1)\n', "pass\n")
block = block.split("\n", 1)[1]   # drop the `if` line; the body is indented by four spaces
block = textwrap.dedent(block)

DEC = ("positive_control", "H12a", "H12b", "H12c", "H12d", "H12e")
reg12 = {(a["model"], a["mode"], a["cond"]): a for a in json.load(open("results/p12_summary.json"))}


def run_p12(cl, top):
    ns = dict(np=np, pd=pd, os=os, json=json, MECH=["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit"],
              log=lambda *a, **k: None, CL=cl, TOP=top, PAIR=p12_pair)
    exec(compile(block, "analyse_phase2.py[p12]", "exec"), ns)
    return {(a["model"], a["mode"], a["cond"]): a for a in ns["SUMMARY"]}


out, lines = {"P12": {}, "P16": {}}, []
for scheme, cl, top in (("grid", "grid", False), ("pair", "pair", False), ("top", "grid", True), ("pair+top", "pair", True)):
    res = run_p12(cl, top)
    for k, a in res.items():
        dec = {h: a[h] for h in DEC[1:]}
        out["P12"].setdefault("|".join(k), {})[scheme] = dict(**dec, positive_control=a["positive_control"])
        if scheme == "grid":   # must equal the registered analysis
            for h in DEC[1:]:
                assert a[h] == reg12[k][h], (k, h, a[h], reg12[k][h])
            assert abs(a["positive_control"] - reg12[k]["positive_control"]) < 1e-12, k
lines.append("P12 (H12a-H12e: layers passing in the registered window; grid = registered analysis, reproduced exactly)")
changed12 = []
for k, v in out["P12"].items():
    same = all(v[s][h] == v["grid"][h] for s in v for h in DEC[1:])
    if not same:
        changed12.append(k)
    lines.append(f"  {k:48s} " + " | ".join(f"{s}: " + ", ".join(f"{h} {v[s][h]}" for h in ("H12a", "H12b", "H12c", "H12d"))
                                              for s in ("grid", "pair", "top", "pair+top")) + ("" if same else "  <- CHANGED"))
pass_set = lambda v, s: tuple(bool(v[s][h]) for h in ("H12a", "H12b", "H12c", "H12d"))
flip12 = [k for k, v in out["P12"].items() if any(pass_set(v, s) != pass_set(v, "grid") for s in v)]
lines.append(f"  arms whose pass/fail decision changes under any scheme: {flip12 or 'none'}; "
             f"arms whose set of passing layers changes: {changed12 or 'none'}")

# ------------------------------------------------------------------------------------------------------------ P16
P16_LO, P16_N = 680, 40
p16_pair = lambda g: min(g, P16_LO + ((g - P16_LO + P16_N // 2) % P16_N))


def merge_pairs(per_grid):
    m = {}
    for g, v in per_grid.items():
        k = p16_pair(g)
        if k not in m:
            m[k] = v
        elif isinstance(v, tuple):
            m[k] = tuple(list(a) + list(b) for a, b in zip(m[k], v))
        else:
            m[k] = list(m[k]) + list(v)
    return m


src16 = open("analysis/p16_analysis.py").read()
src16 = sub(src16, "a = ap.parse_args()", "a = ap.parse_args(ARGV)")
src16 = sub(src16, "    grids = sorted(per_grid)\n    est = fn(", "    per_grid = MERGE(per_grid)\n    grids = sorted(per_grid)\n    est = fn(")
reg16 = json.load(open("results/p16_registered.json"))
tmp = tempfile.mkdtemp()
for scheme, merge in (("grid", lambda d: d), ("pair", merge_pairs)):
    ns = dict(__name__="p16", MERGE=merge, ARGV=["--out", f"{tmp}/r.txt", "--json", f"{tmp}/r.json"])
    with io.StringIO() as buf:
        so, sys.stdout = sys.stdout, buf
        try:
            exec(compile(src16, "p16_analysis.py", "exec"), ns)
        finally:
            sys.stdout = so
    for m, s in ns["summary"].items():
        if scheme == "grid":
            for h in ("measurable", "H28a", "H28b", "H28c"):
                assert s[h] == reg16[m][h], (m, h)
            for l, v in s["by_layer"].items():
                assert np.allclose(v["H28a_lk_minus_sf"], reg16[m]["by_layer"][l]["H28a_lk_minus_sf"]), (m, l)
        out["P16"].setdefault(m, {})[scheme] = dict(
            **{h: bool(s[h]) for h in ("measurable", "H28a", "H28b", "H28c")},
            by_layer={l: {k: [float(x) for x in v[k]] for k in ("ob", "H28a_lk_minus_sf", "lk_all", "H28b", "H28c")}
                      for l, v in s["by_layer"].items()})
lines.append("P16 (decisions; H28a per window layer: estimate [99% interval]; grid = registered analysis, reproduced exactly)")
flip16 = []
for m, v in out["P16"].items():
    dec = {s: tuple(v[s][h] for h in ("measurable", "H28a", "H28b", "H28c")) for s in v}
    if dec["pair"] != dec["grid"]:
        flip16.append(m)
    lines.append(f"  {m}: grid {dec['grid']} | pair {dec['pair']}")
    for l in v["grid"]["by_layer"]:
        g_, p_ = v["grid"]["by_layer"][l]["H28a_lk_minus_sf"], v["pair"]["by_layer"][l]["H28a_lk_minus_sf"]
        lines.append(f"    layer {l:>2s}: H28a {g_[0]:+.3f} grid [{g_[1]:+.3f}, {g_[2]:+.3f}] pair [{p_[1]:+.3f}, {p_[2]:+.3f}]")
lines.append(f"  models whose decisions change under pair resampling: {flip16 or 'none'}")
out["summary"] = dict(p12_decision_changes=flip12, p12_layer_set_changes=changed12, p16_decision_changes=flip16)
json.dump(out, open("results/pair_sensitivity.json", "w"), indent=1)
open("results/pair_sensitivity.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
