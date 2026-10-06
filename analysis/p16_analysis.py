"""P16 (PREREG amendment 28) analysis: does the over-update ride on the question's address?

Effects are shares of patched target answers minus the same share without the patch, on the same targets, with a
grid-clustered bootstrap over target grids (4000 resamples). Window W = 1/2, 0.6, 0.7, 0.8, 0.9 of depth (rounded, as
in P12); 99% intervals (Bonferroni over the five layers).
  partner share: answers equal to the target's own value at the partner cell p
  PC   positive control: `ob` sources, partner-share effect >= 0.10 with the interval above 0 at some layer in W
  H28a `lk` sources (all): partner-share effect minus that of `sf` sources, interval above 0, and the `lk` effect
       >= 0.10, at the same layer in W  -> the question about the untouched feature carries the partner's address
  H28b `lk` sources that over-updated: address effect minus content effect (the source's own reported value), interval
       above 0 at some layer in W; analysis set: address, content and the target's own value pairwise distinct
  H28c (secondary) `lk` sources that over-updated vs those that answered correctly: partner-share effect difference,
       interval above 0 at some layer in W
Usage: PYTHONPATH=$PWD python analysis/p16_analysis.py [--tag conf] [--out results/p16_report.txt]"""
import argparse
import json
import os
import random
from collections import defaultdict

import numpy as np

MODELS = ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit", "qwen2.5-vl-32b-4bit"]
WFRACS = [0.5, 0.6, 0.7, 0.8, 0.9]
B = 4000

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="conf")
ap.add_argument("--out", default="results/p16_report.txt")
ap.add_argument("--json", default="results/p16_registered.json")
a = ap.parse_args()


def boot(per_grid, fn, alpha=0.01):
    """per_grid: {grid: data}; fn(list of data) -> value. Returns estimate and (1-alpha) percentile interval."""
    grids = sorted(per_grid)
    est = fn([per_grid[g] for g in grids])
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(grids), len(grids))
        v = fn([per_grid[grids[i]] for i in pick])
        if v is not None:
            vals.append(v)
    lo_, hi_ = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return est, float(lo_), float(hi_)


def eff(rows_by_grid, key, cond):
    """Mean over items of patched[key] - none[key] among items satisfying cond(patched row)."""
    def fn(chunks):
        d = [p[key] - n[key] for ch in chunks for p, n in ch if cond(p)]
        return float(np.mean(d)) if d else None
    return fn


lines, summary = [], {}
for m in MODELS:
    path = f"results/{m}/esc_p16_{a.tag}.jsonl"
    if not os.path.exists(path):
        continue
    rows = [json.loads(l) for l in open(path)]
    tgt = [r for r in rows if not r["stype"].startswith("source")]
    NL = tgt[0]["n_layers"]
    W = sorted({round(f * NL) for f in WFRACS})
    none = {r["id"].rsplit("|", 2)[0]: r for r in tgt if r["stype"] == "none"}
    for r in tgt:
        r["addr_hit"] = int(r["stype"] != "none" and r["pred"] == r["address"])
        r["cont_hit"] = int(r["stype"] != "none" and r["pred"] == r["content"])
        r["partner"] = int(r["partner"])
    by = defaultdict(lambda: defaultdict(list))   # (stype, layer) -> grid -> [(patched, none)]
    for r in tgt:
        if r["stype"] == "none":
            continue
        n = dict(none[r["id"].rsplit("|", 2)[0]])
        n["addr_hit"] = int(n["pred"] == r["address"])
        n["cont_hit"] = int(n["pred"] == r["content"])
        n["partner"] = int(n["partner"])
        by[(r["stype"], r["layer"])][r["grid"]].append((r, n))
    src = [r for r in rows if r["stype"] == "source:lk"]
    leak_rate = np.mean([r["leak"] for r in src])
    corr_rate = np.mean([r["correct"] for r in src])
    l0 = by[("lk", 0)]
    l0_changed = sum(p["pred"] != n["pred"] for ch in l0.values() for p, n in ch)
    lines.append(f"===== {m} ({NL} layers; window {W}; {len(none)} targets)")
    lines.append(f"  lk sources: over-update {leak_rate:.3f}, correct {corr_rate:.3f}; layer-0 patch changed {l0_changed} answers")
    lines.append(f"  no-patch target accuracy {np.mean([r['correct'] for r in none.values()]):.3f}, partner share "
                 f"{np.mean([r['partner'] for r in none.values()]):.3f}")
    res = {"PC": [], "H28a": [], "H28b": [], "H28c": []}
    layers = sorted({l for (_, l) in by})
    for l in layers:
        frac = l / NL
        pc = boot(by[("ob", l)], eff(None, "partner", lambda p: True))
        sf = boot(by[("sf", l)], eff(None, "partner", lambda p: True))
        mvc = boot(by[("mv", l)], eff(None, "partner", lambda p: p["s_correct"]))
        lkL = boot(by[("lk", l)], eff(None, "partner", lambda p: p["s_leak"]))
        lkC = boot(by[("lk", l)], eff(None, "partner", lambda p: p["s_correct"]))

        lkA = boot(by[("lk", l)], eff(None, "partner", lambda p: True))

        # H28a: lk (all) minus sf, paired by target grid
        pairs = {g: (by[("lk", l)][g], by[("sf", l)].get(g, [])) for g in by[("lk", l)]}

        def a_fn(chunks):
            x = [pp["partner"] - nn["partner"] for lk_, _ in chunks for pp, nn in lk_]
            y = [pp["partner"] - nn["partner"] for _, sf_ in chunks for pp, nn in sf_]
            return float(np.mean(x) - np.mean(y)) if x and y else None
        dA = boot(pairs, a_fn)

        def diff(chunks):
            x = [pp["partner"] - nn["partner"] for ch in chunks for pp, nn in ch if pp["s_leak"]]
            y = [pp["partner"] - nn["partner"] for ch in chunks for pp, nn in ch if pp["s_correct"]]
            return float(np.mean(x) - np.mean(y)) if x and y else None
        dC = boot(by[("lk", l)], diff)
        distinct = lambda p: p["s_leak"] and len({p["address"], p["content"], p["target"]}) == 3

        def ab(chunks):
            d = [(pp["addr_hit"] - nn["addr_hit"]) - (pp["cont_hit"] - nn["cont_hit"]) for ch in chunks for pp, nn in ch
                 if distinct(pp)]
            return float(np.mean(d)) if d else None
        dB = boot(by[("lk", l)], ab)
        nB = sum(distinct(p) for ch in by[("lk", l)].values() for p, _ in ch)
        inW = l in W
        f3 = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
        lines.append(f"  layer {l:2d} ({frac:.2f}){' W' if inW else '  '}: ob {f3(pc)} | sf {f3(sf)} | mv(correct) {f3(mvc)} | "
                     f"lk all {f3(lkA)} | lk over-updated {f3(lkL)} | lk correct {f3(lkC)} | H28a lk-sf {f3(dA)} | "
                     f"H28b addr-content {f3(dB)} (n={nB}) | H28c over-updated-correct {f3(dC)}")
        if inW:
            res["PC"].append((l, pc))
            res["H28a"].append((l, dA, lkA))
            res["H28b"].append((l, dB))
            res["H28c"].append((l, dC))
    pc_pass = any(t[0] >= 0.10 and t[1] > 0 for _, t in res["PC"])
    a_pass = any(d[1] > 0 and e[0] >= 0.10 for _, d, e in res["H28a"])
    b_pass = any(d[1] > 0 for _, d in res["H28b"])
    c_pass = any(d[1] > 0 for _, d in res["H28c"])
    lines.append(f"  positive control {'PASS' if pc_pass else 'fail (not measurable)'} | H28a {'PASS' if a_pass else 'fail'} | "
                 f"H28b {'PASS' if b_pass else 'fail'} | H28c (secondary) {'PASS' if c_pass else 'fail'}")
    summary[m] = dict(measurable=pc_pass, H28a=a_pass, H28b=b_pass, H28c=c_pass, leak_rate=float(leak_rate),
                      correct_rate=float(corr_rate), window=W,
                      by_layer={str(l): dict(ob=pc, H28a_lk_minus_sf=dA, lk_all=lkA, H28b=b, H28c=c)
                                for (l, pc), (_, dA, lkA), (_, b), (_, c) in zip(res["PC"], res["H28a"], res["H28b"], res["H28c"])})
meas = [m for m in summary if summary[m]["measurable"]]
for h in ("H28a", "H28b", "H28c"):
    ok = [m for m in meas if summary[m][h]]
    lines.append(f"{h}: measurable {meas}; pass {ok}; general (all measurable, at least 3): {len(meas) >= 3 and ok == meas}")
txt = "\n".join(lines)
print(txt)
if a.tag == "conf":
    open(a.out, "w").write(txt + "\n")
    json.dump(summary, open(a.json, "w"), indent=1)
