"""P21 (CLEVR forward update) registered analysis. Rows: results/<model>/p21_<tag>.jsonl
(experiments/transfer/p21_clevr.py). Scene bootstrap (4000 resamples), 95% intervals; image condition unless stated.
Measurable (on these scenes, image readback): H32a needs colour and shape readback >= 0.80; H32b needs colour, shape
and material readback >= 0.80.
Copier A, colour source B, shape source C (three colours, three shapes; A's material differs from B's).
  H32a  split copy (both clause orders), colour and shape questions: Delta = P(answer = the asked attribute's value at
        its stated source) - P(answer = its value at the other source); FEATURE-FOLLOWING if the lower bound > 0.
  H32b  split copy, material question (material is untouched): OU = P(answer = B's material | split copy)
        - P(answer = B's material | mention only); OVER-UPDATE if the lower bound > 0; NONE if the interval lies
        inside [-0.05, +0.05]; otherwise INCONCLUSIVE.
  "General" = the same verdict in at least three models measurable for that hypothesis.
Reported, not tested: whole-copy (S0) accuracy per attribute (positive control); one-feature colour copy (S1c): the
untouched shape and material answered with B's value, minus mention only; readback per attribute with and without the
image; another scene's image (AO); clause order (named last - first) for H32a.
Usage: PYTHONPATH=$PWD python analysis/p21_analysis.py [--tag conf] [--models ...] [--dry]"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

MODELS = ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit", "qwen2.5-vl-32b-4bit"]
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="conf")
ap.add_argument("--models", nargs="+", default=MODELS)
ap.add_argument("--dry", action="store_true")
ap.add_argument("--out", default="results/p21_report.txt")
ap.add_argument("--json", default="results/p21_registered.json")
a = ap.parse_args()


def est(terms, scenes, nb=4000):
    rng = np.random.default_rng(0)
    S, N = [], []
    for _, rows, fn in terms:
        d = defaultdict(list)
        for r in rows:
            d[r["scene"]].append(float(fn(r)))
        S.append(np.array([sum(d[c]) for c in scenes]))
        N.append(np.array([len(d[c]) for c in scenes], float))
    if any(n.sum() == 0 for n in N):
        return None
    e = sum(sg * s.sum() / n.sum() for (sg, _, _), s, n in zip(terms, S, N))
    bs = []
    for _ in range(nb):
        p = rng.integers(0, len(scenes), len(scenes))
        if min(n[p].sum() for n in N) == 0:
            continue
        bs.append(sum(sg * s[p].sum() / n[p].sum() for (sg, _, _), s, n in zip(terms, S, N)))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return round(float(e), 4), round(float(lo), 4), round(float(hi), 4)


summary, report = {}, []
for m in a.models:
    path = f"results/{m}/p21_{a.tag}.jsonl"
    if not os.path.exists(path):
        continue
    R = [json.loads(l) for l in open(path)]
    scenes = sorted({r["scene"] for r in R})
    sel = lambda cond, seq, attr=None: [r for r in R if r["cond"] == cond and r["seq"].startswith(seq)
                                        and (attr is None or r["attr"] == attr)]
    val = lambda r, who, attr: r["vals"][who][attr]
    out = dict(n_scenes=len(scenes))
    for cond in ("A", "N"):
        for attr in ("color", "shape", "material"):
            out[f"readback {cond} {attr}"] = est([(1, sel(cond, "RB", attr), lambda r: r["correct"])], scenes)
            out[f"S0 {cond} {attr}"] = est([(1, sel(cond, "S0", attr), lambda r: r["correct"])], scenes)
    out["AO readback"] = est([(1, sel("A", "AO"), lambda r: r["correct"])], scenes)
    meas_a = all(out[f"readback A {f}"][0] >= 0.80 for f in ("color", "shape"))
    meas_b = meas_a and out["readback A material"][0] >= 0.80
    src = {"color": ("B", "C"), "shape": ("C", "B")}
    s2 = [r for r in sel("A", "S2") if r["attr"] in src]
    out["H32a Delta"] = est([(1, s2, lambda r: (r["pred"] == val(r, src[r["attr"]][0], r["attr"]))
                              - (r["pred"] == val(r, src[r["attr"]][1], r["attr"])))], scenes)
    last = lambda r: (r["seq"] == "S2cs") == (r["attr"] == "shape")
    out["H32a named last - first"] = est([(1, [r for r in s2 if last(r)], lambda r: r["correct"]),
                                          (-1, [r for r in s2 if not last(r)], lambda r: r["correct"])], scenes)
    out["H32b OU material"] = est([(1, sel("A", "S2", "material"), lambda r: r["pred"] == val(r, "B", "material")),
                                   (-1, sel("A", "M0", "material"), lambda r: r["pred"] == val(r, "B", "material"))], scenes)
    out["S2 material correct"] = est([(1, sel("A", "S2", "material"), lambda r: r["correct"])], scenes)
    for attr in ("shape", "material"):
        out[f"S1c over-update {attr}"] = est([(1, sel("A", "S1c", attr), lambda r, at=attr: r["pred"] == val(r, "B", at)),
                                             (-1, sel("A", "M0", attr), lambda r, at=attr: r["pred"] == val(r, "B", at))], scenes)
    d, ou = out["H32a Delta"], out["H32b OU material"]
    out["measurable H32a"], out["measurable H32b"] = meas_a, meas_b
    out["H32a"] = "NOT MEASURABLE" if not meas_a else ("FEATURE-FOLLOWING" if d[1] > 0 else "NOT SHOWN")
    out["H32b"] = "NOT MEASURABLE" if not meas_b else ("OVER-UPDATE" if ou[1] > 0 else
                                                           "NONE" if (ou[1] >= -0.05 and ou[2] <= 0.05) else "INCONCLUSIVE")
    summary[m] = out
    report.append(f"== {m}: {len(scenes)} scenes; " + ("computed" if a.dry else f"H32a {out['H32a']}; H32b {out['H32b']}"))
    if not a.dry:
        report += [f"  {k}: {v}" for k, v in out.items()]
txt = "\n".join(report)
print(txt)
if not a.dry:
    open(a.out, "w").write(txt + "\n")
    json.dump(summary, open(a.json, "w"), indent=1)
