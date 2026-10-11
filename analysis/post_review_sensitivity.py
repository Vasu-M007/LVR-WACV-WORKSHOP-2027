"""Post hoc sensitivities requested by the 11 Oct review (NOT registered; reported as exploratory checks).
Written independently of docs/reviews/validation_2026_10_11/independent_audit.py (not read before writing).
  P20a: joint accuracy, both-separate accuracy, and the marginal modes of the nine-way joint distribution (scores
        renormalised over the nine listed tiles, summed over shape / colour); original tiles among wrong joint answers
        versus the uniform 3/8.
  P19:  registered E at L* split by feature and by clause order; a matched collision-free cohort (the source's answer, its
        correct value and its letter's value in the target book all differ from the target's values at m and o) for
        address minus content (Dc) and address minus letter (Dl), split minus control.
  P21:  whether every wrong material answer after a split copy equals B's material (binary material), and the share of
        scenes in which C's material equals B's.
Pair/grid/scene-cluster bootstrap, 4000 resamples, seed 0. Usage: python analysis/post_review_sensitivity.py > results/post_review_sensitivity.txt"""
import json
import math
import random
from collections import defaultdict

MODELS = ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit", "qwen2.5-vl-32b-4bit"]
LSTAR = {"internvl3.5-8b": 22, "qwen2.5-vl-7b": 22, "gemma3-27b-4bit": 37, "qwen2.5-vl-32b-4bit": 51}
NB = 4000


def rows(path):
    return [json.loads(l) for l in open(path)]


def boot(clusters, stat, level=0.95):
    """clusters: dict id -> data; stat: function(list of data) -> float."""
    keys = sorted(clusters)
    est = stat([clusters[k] for k in keys])
    rng = random.Random(0)
    bs = sorted(stat([clusters[rng.choice(keys)] for _ in keys]) for _ in range(NB))
    a = (1 - level) / 2
    return est, bs[int(a * NB)], bs[int((1 - a) * NB) - 1]


def fmt(t):
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


for M in MODELS:
    print(f"===== {M}")
    # ---------------- P20a
    R = rows(f"results/{M}/p20a_conf.jsonl")
    ctx = defaultdict(dict)
    for r in R:
        ctx[(r["cond"], r["grid"], r["t"], r["seq"])][r["qtype"]] = r
    for cond in ("L", "A"):
        per_grid = defaultdict(list)
        wrong_orig, wrong_n = 0, 0
        for (c, g, t, seq), d in ctx.items():
            if c != cond or seq not in ("S2cs", "S2sc"):
                continue
            J, C, S = d["J"], d["C"], d["S"]
            sc = J["scores"]
            z = max(sc.values())
            p = {k: math.exp(v - z) for k, v in sc.items()}
            tot = sum(p.values())
            pc, ps = defaultdict(float), defaultdict(float)
            for k, v in p.items():
                col, shp = k.split(" ", 1)
                pc[col] += v / tot
                ps[shp] += v / tot
            marg = max(pc, key=pc.get) == J["final"][0] and max(ps, key=ps.get) == J["final"][1]
            per_grid[g].append((J["correct"], C["correct"] and S["correct"], marg))
            if not J["correct"]:
                wrong_n += 1
                originals = {f"{J['cvals'][i]} {J['svals'][i]}" for i in range(3)}
                wrong_orig += J["pred"] in originals
        st = lambda k: (lambda L: mean(x[k] for g in L for x in g))
        j, b, m = boot(per_grid, st(0)), boot(per_grid, st(1)), boot(per_grid, st(2))
        gap = boot(per_grid, lambda L: mean(x[1] for g in L for x in g) - mean(x[0] for g in L for x in g))
        print(f"P20a {cond} split: joint {j[0]:.3f}  both-separate {b[0]:.3f}  both marginal modes of joint {m[0]:.3f}  "
              f"G {fmt(gap)}  original tiles among wrong joint answers {wrong_orig}/{wrong_n} = {wrong_orig / wrong_n:.3f} "
              f"(uniform 0.375)")
    # ---------------- P19
    R = [r for r in rows(f"results/{M}/p19_routes_conf.jsonl") if r.get("layer") == LSTAR[M]]
    by_pair = defaultdict(list)
    for r in R:
        if r["stype"] in ("s2cs", "s2sc", "sf"):
            by_pair[r["pair"]].append(r)

    def E(sel):
        def f(L):
            rr = [r for g in L for r in g if sel(r)]
            s2 = [r for r in rr if r["stype"] in ("s2cs", "s2sc")]
            sf = [r for r in rr if r["stype"] == "sf"]
            return (mean(r["at_m"] for r in s2) - mean(r["at_o"] for r in s2)) - (mean(r["at_m"] for r in sf) - mean(r["at_o"] for r in sf))
        return f
    print(f"P19 L*={LSTAR[M]}: E {fmt(boot(by_pair, E(lambda r: True), 0.975 if M in ('internvl3.5-8b', 'gemma3-27b-4bit') else 0.95))} "
          f"(97.5% primary / 95% secondary)")
    for feat in ("color", "shape"):
        print(f"   E {feat}: {fmt(boot(by_pair, E(lambda r, feat=feat: r['feat'] == feat)))}")
    for order in ("s2cs", "s2sc"):
        def Eo(L, order=order):
            rr = [r for g in L for r in g]
            s2 = [r for r in rr if r["stype"] == order]
            sf = [r for r in rr if r["stype"] == "sf"]
            return (mean(r["at_m"] for r in s2) - mean(r["at_o"] for r in s2)) - (mean(r["at_m"] for r in sf) - mean(r["at_o"] for r in sf))
        print(f"   E {order} only (vs sf): {fmt(boot(by_pair, Eo))}")

    def clean(r):
        vm, vo = r["vals"][r["m"]], r["vals"][r["o"]]
        src_correct = r["s_vals"][r["m"]] if r["stype"] in ("s2cs", "s2sc") else r["s_vals"][r["q"]]
        return (r["s_pred"] not in (vm, vo) and src_correct not in (vm, vo)
                and (r["letter_val"] is None or r["letter_val"] not in (vm, vo)))

    def D(alt):
        def f(L):
            rr = [r for g in L for r in g if clean(r)]
            s2 = [r for r in rr if r["stype"] in ("s2cs", "s2sc")]
            sf = [r for r in rr if r["stype"] == "sf"]
            return (mean(r["at_m"] - r[alt] for r in s2)) - (mean(r["at_m"] - r[alt] for r in sf))
        return f
    n2 = sum(clean(r) for g in by_pair.values() for r in g if r["stype"] in ("s2cs", "s2sc"))
    nf = sum(clean(r) for g in by_pair.values() for r in g if r["stype"] == "sf")
    print(f"   matched collision-free cohort (split {n2} rows, control {nf} rows): Dc {fmt(boot(by_pair, D('at_content')))}  "
          f"Dl {fmt(boot(by_pair, D('at_letter')))}")
    # ---------------- P19: what the control patch carries (added 11 Oct; disposition item 3d)
    allr = rows(f"results/{M}/p19_routes_conf.jsonl")
    none = {(r["grid"], r["t"], r["feat"]): r for r in allr if r["stype"] == "none"}
    by_sf = defaultdict(list)
    for r in allr:
        if r["stype"] == "sf" and r["layer"] == LSTAR[M]:
            by_sf[r["pair"]].append((none[(r["grid"], r["t"], r["feat"])], r))
    acc = boot(by_sf, lambda L: mean(u["correct"] for g in L for u, _ in g) - mean(p["correct"] for g in L for _, p in g))
    cont = boot(by_sf, lambda L: mean(p["at_content"] for g in L for _, p in g) -
                mean(u["pred"] == p["s_pred"] for g in L for u, p in g))
    print(f"   control patch (sf, L*): accuracy unpatched {mean(u['correct'] for g in by_sf.values() for u, _ in g):.3f} -> "
          f"{mean(p['correct'] for g in by_sf.values() for _, p in g):.3f} (drop {fmt(acc)}); share at the source's answer "
          f"{mean(p['at_content'] for g in by_sf.values() for _, p in g):.3f} (minus unpatched {fmt(cont)})")
    # ---------------- P21
    R = [r for r in rows(f"results/{M}/p21_conf.jsonl") if r["cond"] == "A" and r["attr"] == "material"
         and r["seq"] in ("S2cs", "S2sc")]
    wrong = [r for r in R if not r["correct"]]
    print(f"P21 split material: {len(wrong)} wrong of {len(R)}; all wrong = B's material: "
          f"{all(r['pred'] == r['vals']['B']['material'] for r in wrong)}; C's material = B's in "
          f"{mean(r['vals']['C']['material'] == r['vals']['B']['material'] for r in R):.3f} of rows")
