"""P25 analysis (amendment 36): what does a transplanted question state follow across scene layouts: the source object's
tag (NAME), its position (POSITION), its shape (SHAPE), or the role in the target's own instruction (ROLE)?

Usage:
  analysis/p25_analysis.py <model> gate      # development gate: competence, validity, identity only (no hypothesis)
  analysis/p25_analysis.py <model> conf      # registered tests on the confirmation pairs
Unit of resampling: the scene pair (both directions together); 4000 resamples, seed fixed per model.

Registered tests (each model on its own; no primary/secondary split):
  H36a NAME, de-confounded (incongruent pairs: the target's tagged b never shares the source object's shape):
       N0 = share at the colour of the target's b | s0  -  the same | sf.  95% interval.
       NAME TRANSFERS if lower > 0 and N0 >= 0.05; NO NAME TRANSFER if upper < 0.05; otherwise INCONCLUSIVE.
  H36b SHAPE at the tagged object: N0(congruent) - N0(incongruent). 95%. SHAPE CARRIED if lower > 0.
  H36c independent effects: per eligible target object, D = [answer is its colour | s0] - [same | sf], regressed (OLS)
       on name, position, role, shape (same shape as the source's b), with covariates size and material (same as the
       source's b), tagged, and the sf source's own position and shape (nearest to the source's q; same shape as the
       source's q). 98.75% intervals for the four effects (Bonferroni over four). PRESENT if lower > 0.
  Eligible objects: colour unique in the target scene; not the target's q (the correct answer) or d (the object its
  own instruction changes); colour none of the source answers (s0, sf) and none of the colours their letters name in
  the target's code book.
Measurability: colour readback of the tagged q, b, d, e >= 0.80 on the confirmation scenes (behaviour file)."""
import json
import math
import sys
from collections import defaultdict

import numpy as np

PAIRS = "data/clevr/p25_pairs.json"
NB = 4000


def rows(model, mode, split):
    return [json.loads(l) for l in open(f"results/{model}/p25_{mode}_{split}.jsonl")]


def nearest(objs, xy):
    return min(range(len(objs)), key=lambda i: math.dist(objs[i]["pixel_coords"][:2], xy))


def boot(units, stat, level, seed):
    """Percentile bootstrap over units (list of per-pair data); stat maps a list of units to a number."""
    rng = np.random.default_rng(seed)
    est = stat(units)
    n = len(units)
    bs = [stat([units[i] for i in rng.integers(0, n, n)]) for _ in range(NB)]
    a = (1 - level) / 2
    return est, float(np.quantile(bs, a)), float(np.quantile(bs, 1 - a))


def groups(model, split):
    P = {p["pair"]: p for p in json.load(open(PAIRS))["pairs"]}
    G = defaultdict(dict)
    for r in rows(model, "routes", split):
        if r.get("stype") == "marker":
            continue
        G[(r["pair"], r["dir"])][r["stype"]] = r
    out = []
    for (pid, d), g in sorted(G.items()):
        assert set(g) == {"none", "s0", "sf", "self"}, (pid, d, set(g))
        p = P[pid]
        si, ti = (0, 1) if d == "01" else (1, 0)
        S, T = p["members"][si], p["members"][ti]
        out.append(dict(pair=pid, dir=d, cond=p["cond"], S=S, T=T, g=g))
    return out


def objects_table(x):
    """Eligible target objects with their features and outcomes (see the module docstring)."""
    S, T, g = x["S"], x["T"], x["g"]
    OT, OS = T["objects"], S["objects"]
    sb, sq = OS[S["roles"]["b"]], OS[S["roles"]["q"]]
    pos = T["pos_as_target"]
    assert pos == nearest(OT, sb["pixel_coords"][:2])
    pos_sf = nearest(OT, sq["pixel_coords"][:2])
    excl_col = {sb["color"], sq["color"], g["s0"].get("letter_val"), g["sf"].get("letter_val")}
    tab = []
    for i, o in enumerate(OT):
        if sum(oo["color"] == o["color"] for oo in OT) != 1:
            continue
        if i in (T["roles"]["q"], T["roles"]["d"]) or o["color"] in excl_col:
            continue
        tab.append(dict(name=int(i == T["roles"]["b"]), pos=int(i == pos), role=int(i == T["roles"]["e"]),
                        shape=int(o["shape"] == sb["shape"]), size=int(o["size"] == sb["size"]),
                        material=int(o["material"] == sb["material"]), tagged=int(str(i) in T["tags"]),
                        pos_sf=int(i == pos_sf), shape_sf=int(o["shape"] == sq["shape"]),
                        y_s0=int(g["s0"]["pred"] == o["color"]), y_sf=int(g["sf"]["pred"] == o["color"]),
                        y_none=int(g["none"]["pred"] == o["color"])))
    return tab


EFFECTS = ["name", "pos", "role", "shape"]
COVS = ["size", "material", "tagged", "pos_sf", "shape_sf"]


def ols(units):
    X, y = [], []
    for u in units:
        for x in u:
            for o in x["tab"]:
                X.append([1] + [o[k] for k in EFFECTS + COVS])
                y.append(o["y_s0"] - o["y_sf"])
    X, y = np.array(X, float), np.array(y, float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def share_at(xs, role, st):
    v = [x["g"][st]["pred"] == x["T"]["objects"][x["T"]["roles"][role]]["color"] for x in xs]
    return sum(v) / len(v) if v else float("nan")


def main():
    model, split = sys.argv[1], sys.argv[2]
    seed = sum(map(ord, model))
    beh = rows(model, "behaviour", "dev" if split == "gate" else "conf")
    rb = [r for r in beh if r["seq"].startswith("RB")]
    rb_acc = sum(r["correct"] for r in rb) / len(rb)
    xs = groups(model, "dev" if split == "gate" else "conf")
    allr = [r for x in xs for r in x["g"].values()]
    mass = float(np.median([r["option_mass"] for r in allr] + [r["option_mass"] for r in beh]))
    ident = all(x["g"]["self"]["same_as_none"] and x["g"]["self"]["max_abs_score_diff"] <= 1e-3 for x in xs)
    s0_src = sum(x["g"]["s0"]["s_correct"] for x in xs) / len(xs)
    print(f"{model} P25 {split}: {len(xs)} target groups; colour readback {rb_acc:.3f}; median option mass {mass:.3f}; "
          f"identity {'exact' if ident else 'NOT EXACT'} ({len(xs)}); s0 source accuracy {s0_src:.3f}")
    if split == "gate":
        ok = rb_acc >= 0.80 and mass >= 0.80 and ident
        print("GATE", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    print("measurable" if rb_acc >= 0.80 else "NOT MEASURABLE (readback below 0.80)")
    for x in xs:
        x["tab"] = objects_table(x)
    by_pair = defaultdict(list)
    for x in xs:
        by_pair[x["pair"]].append(x)
    units = list(by_pair.values())
    flat = lambda us: [x for u in us for x in u]
    inc = [u for u in units if u[0]["cond"] == "incongruent"]
    con = [u for u in units if u[0]["cond"] == "congruent"]
    out = dict(model=model, n_groups=len(xs), n_pairs=len(units), readback=rb_acc, option_mass=mass, identity=ident,
               s0_source_acc=s0_src)
    # descriptive shares
    desc = {}
    for nm, us in (("all", units), ("incongruent", inc), ("congruent", con)):
        xx = flat(us)
        d = {}
        for st in ("none", "s0", "sf"):
            d[st] = dict(correct=sum(x["g"][st]["correct"] for x in xx) / len(xx),
                         name=share_at(xx, "b", st), role=share_at(xx, "e", st),
                         pos=sum(x["g"][st]["pred"] == x["T"]["objects"][x["T"]["pos_as_target"]]["color"] for x in xx) / len(xx))
            if st != "none":
                d[st]["content"] = sum(x["g"][st]["pred"] == x["g"][st]["s_pred"] for x in xx) / len(xx)
                d[st]["letter"] = sum(x["g"][st]["pred"] == x["g"][st]["letter_val"] for x in xx) / len(xx)
        desc[nm] = d
    out["descriptive"] = desc
    # H36a
    n0 = lambda us: share_at(flat(us), "b", "s0") - share_at(flat(us), "b", "sf")
    e, lo, hi = boot(inc, n0, 0.95, seed)
    v = "NAME TRANSFERS" if lo > 0 and e >= 0.05 else ("NO NAME TRANSFER" if hi < 0.05 else "INCONCLUSIVE")
    out["H36a"] = dict(est=e, lo=lo, hi=hi, verdict=v)
    print(f"H36a name (incongruent pairs, n={len(inc)}): N0 = {e:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {v}")
    # H36b
    rng_units = [(u, 1) for u in con] + [(u, 0) for u in inc]

    def diff(us):
        c = [u for u, k in us if k == 1]
        i = [u for u, k in us if k == 0]
        if not c or not i:
            return float("nan")
        return n0(c) - n0(i)
    e, lo, hi = boot(rng_units, diff, 0.95, seed + 1)
    v = "SHAPE CARRIED" if lo > 0 else "NOT SHOWN"
    out["H36b"] = dict(est=e, lo=lo, hi=hi, verdict=v, n0_congruent=n0(con), n0_incongruent=n0(inc))
    print(f"H36b shape at the tagged object: N0 congruent {n0(con):+.3f} - incongruent {n0(inc):+.3f} = {e:+.3f} "
          f"[{lo:+.3f}, {hi:+.3f}] -> {v}")
    # H36c
    rng = np.random.default_rng(seed + 2)
    est = ols(units)
    bs = np.array([ols([units[i] for i in rng.integers(0, len(units), len(units))]) for _ in range(NB)])
    out["H36c"] = {}
    nobj = sum(len(x["tab"]) for x in xs)
    print(f"H36c regression ({nobj} eligible object rows; 98.75%):")
    for k, nm in enumerate(["intercept"] + EFFECTS + COVS):
        lo, hi = np.quantile(bs[:, k], [0.00625, 0.99375])
        v = ("PRESENT" if lo > 0 else "NOT SHOWN") if nm in EFFECTS else "covariate"
        out["H36c"][nm] = dict(est=float(est[k]), lo=float(lo), hi=float(hi), verdict=v)
        print(f"  {nm:10s} {est[k]:+.3f} [{lo:+.3f}, {hi:+.3f}] {v}")
    for nm in ("all", "incongruent", "congruent"):
        print(nm, json.dumps({st: {k: round(v, 3) for k, v in d.items()} for st, d in desc[nm].items()}))
    json.dump(out, open(f"results/{model}/p25_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
