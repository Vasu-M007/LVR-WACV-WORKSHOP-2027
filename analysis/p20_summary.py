"""P20 development summary (descriptive; development grids only, used to freeze amendment 31, never for a claim).

P20a (results/<model>/p20a_dev.jsonl): per condition and sequence, the joint exact-match rate (J), the colour and shape
accuracies (C, S), both features right on the same item (C and S), the gap D = P(C and S) - P(J), P(J | C and S), and
the share of joint answers that name an ORIGINAL tile of q, b or c when the target is a new combination.
P20b (results/<model>/p20b_dev.jsonl): per condition, history length and arm: joint exact match, colour / shape
accuracy, untouched-feature error (partial stratum: the feature that keeps q's own value is answered wrongly),
changed-feature accuracy, stale (a changed feature answered with q's original value), invalid (no parsed letter),
generated tokens (mean, share at the limit) and seconds per item.
Usage: PYTHONPATH=$PWD python analysis/p20_summary.py [models...]"""
import json
import os
import sys
from collections import defaultdict

MODELS = sys.argv[1:] or ["internvl3.5-8b", "gemma3-27b-4bit"]
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")

for m in MODELS:
    pa = f"results/{m}/p20a_dev.jsonl"
    if os.path.exists(pa):
        R = [json.loads(l) for l in open(pa)]
        by = defaultdict(dict)
        for r in R:
            by[(r["cond"], r["seq"], r["grid"], r["t"])][r["qtype"]] = r
        print(f"== {m} P20a ({len(R)} rows)")
        print(f"  {'cond':4} {'seq':5} {'n':>4} {'J':>6} {'C':>6} {'S':>6} {'C&S':>6} {'D':>7} {'J|C&S':>6} {'orig':>6}")
        for cond in ("L", "A"):
            for seq in ("RB", "E2", "S0", "S1c", "S1s", "S2cs", "S2sc", "X2cs", "X2sc", "O2"):
                its = [v for k, v in by.items() if k[0] == cond and k[1] == seq and len(v) == 3]
                if not its:
                    continue
                J = [v["J"]["correct"] for v in its]
                C = [v["C"]["correct"] for v in its]
                S = [v["S"]["correct"] for v in its]
                both = [c and s for c, s in zip(C, S)]
                jb = [j for j, b in zip(J, both) if b]
                fin = lambda v: tuple(v["J"]["final"])
                origs = lambda v: {(v["J"]["cvals"][i], v["J"]["svals"][i]) for i in range(3)}
                novel = [v for v in its if fin(v) not in origs(v)]
                orig = mean([tuple(v["J"]["pred"].split(" ")) in origs(v) for v in novel]) if novel else float("nan")
                print(f"  {cond:4} {seq:5} {len(its):4d} {mean(J):6.3f} {mean(C):6.3f} {mean(S):6.3f} {mean(both):6.3f} "
                      f"{mean(both) - mean(J):+7.3f} {mean(jb):6.3f} {orig:6.3f}")
    pb = f"results/{m}/p20b_dev2.jsonl" if os.path.exists(f"results/{m}/p20b_dev2.jsonl") else f"results/{m}/p20b_dev.jsonl"
    if os.path.exists(pb):
        R = [json.loads(l) for l in open(pb)]
        print(f"== {m} P20b ({len(R)} rows)")
        print(f"  {'cond':4} {'ops':3} {'arm':7} {'n':>4} {'joint':>6} {'col':>6} {'shp':>6} {'untch':>6} {'chg':>6} "
              f"{'stale':>6} {'inval':>6} {'tok':>6} {'@lim':>5} {'s/it':>5}")
        for cond in ("A", "L"):
            for n in (3, 1):
                for arm in ("silent", "direct", "cot", "ledger", "oracle"):
                    X = [r for r in R if r["cond"] == cond and r["nops"] == n and r["arm"] == arm]
                    if not X:
                        continue
                    pc = lambda r: r["pred"].split(" ")[0] if r["pred"] else None
                    ps = lambda r: r["pred"].split(" ")[1] if r["pred"] else None
                    col = [pc(r) == r["final"][0] for r in X]
                    shp = [ps(r) == r["final"][1] for r in X]
                    unt, chg, stale = [], [], []
                    for r in X:
                        for i, (f, sv) in enumerate((("color", r["src_color"]), ("shape", r["src_shape"]))):
                            ans = pc(r) if i == 0 else ps(r)
                            if sv == r["q"]:
                                if r["stratum"] == "partial":
                                    unt.append(ans != r["final"][i])
                            else:
                                chg.append(ans == r["final"][i])
                                stale.append(ans == r["orig"][i])
                    inv = [r["pred"] is None for r in X]
                    tok = [r["n_gen"] for r in X]
                    lim = [r.get("hit_limit", False) for r in X]
                    print(f"  {cond:4} {n:3d} {arm:7} {len(X):4d} {mean([r['correct'] for r in X]):6.3f} {mean(col):6.3f} "
                          f"{mean(shp):6.3f} {mean(unt):6.3f} {mean(chg):6.3f} {mean(stale):6.3f} {mean(inv):6.3f} "
                          f"{mean(tok):6.1f} {mean(lim):5.2f} {mean([r['sec_per_item'] for r in X]):5.2f}")
