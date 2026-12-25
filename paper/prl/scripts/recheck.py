"""Second implementation of the results that prl_numbers.py takes over from the first analysis: the regression and the tag
test on scene pairs, the format contrasts, the net reduction of over-updates, and the contrasts of the pilot. It reads
the raw answers, shares no code with the first analysis, and uses other random seeds. Point estimates must agree exactly
and interval limits within 0.02 (0.04 for the wide regression intervals); no decision may change.
Usage (repository root): .venv/bin/python paper/prl/scripts/recheck.py"""
import json, sys
from collections import Counter, defaultdict
import numpy as np

MOD = {"IVL": "internvl3.5-8b", "7B": "qwen2.5-vl-7b", "32B": "qwen2.5-vl-32b-4bit", "GEM": "gemma3-27b-4bit"}
N = json.load(open("paper/prl/scripts/prl_numbers.json")); bad = n = 0; worst = 0.0
read = lambda f: [json.loads(l) for l in open(f)]


def compare(name, new, old, tol=0.02, null=0.0):
    global bad, n, worst
    n += 1; d = max(abs(new[1] - old[1]), abs(new[2] - old[2])); worst = max(worst, d)
    ok = abs(new[0] - old[0]) < 1e-6 and d <= tol and (new[1] > null) == (old[1] > null); bad += not ok
    if not ok: print("DIFFERS", name, np.round(new, 4), np.round(old, 4))


def interval(sample, level): return [float(x) for x in np.percentile(sample, [50 - level / 2, 50 + level / 2])]


def ratio(num, den, level, seed):
    """Difference of pooled shares; num, den: clusters x terms, with signs in the last step."""
    rng = np.random.default_rng(seed); k = len(num); w = rng.multinomial(k, np.ones(k) / k, 6000)
    f = lambda W: ((W @ num) / (W @ den)) @ SIGN
    return [float(f(np.ones((1, k)))[0])] + interval(f(w), level)


# ---- scene pairs: a linear model for "names this object after the copying source" minus "after the control source"
PAIRS = {p["pair"]: p for p in json.load(open("data/clevr/p25_pairs.json"))["pairs"]}
for s, m in enumerate(MOD):
    ans = defaultdict(dict)
    for r in read(f"results/{MOD[m]}/p25_routes_conf.jsonl"):
        if r["stype"] in ("s0", "sf"): ans[r["pair"], r["dir"]][r["stype"]] = r
    XX, Xy = defaultdict(lambda: np.zeros((10, 10))), defaultdict(lambda: np.zeros(10)); hit = defaultdict(lambda: np.zeros(3))
    for (pid, way), a in ans.items():
        src, tgt = PAIRS[pid]["members"] if way == "01" else PAIRS[pid]["members"][::-1]
        A, B, C = src["objects"][src["roles"]["b"]], src["objects"][src["roles"]["q"]], Counter(o["color"] for o in tgt["objects"])
        near = lambda ref: int(np.argmin([np.hypot(o["pixel_coords"][0] - ref["pixel_coords"][0], o["pixel_coords"][1] - ref["pixel_coords"][1]) for o in tgt["objects"]]))
        near_a, near_b = near(A), near(B); ban = {A["color"], B["color"], a["s0"].get("letter_val"), a["sf"].get("letter_val")}
        for j, o in enumerate(tgt["objects"]):
            if C[o["color"]] > 1 or j == tgt["roles"]["q"] or j == tgt["roles"]["d"] or o["color"] in ban: continue
            x = np.array([1, j == tgt["roles"]["b"], j == near_a, o["shape"] == A["shape"], j == tgt["roles"]["e"], o["size"] == A["size"],
                          o["material"] == A["material"], str(j) in tgt["tags"], j == near_b, o["shape"] == B["shape"]], float)
            y = float(a["s0"]["pred"] == o["color"]) - float(a["sf"]["pred"] == o["color"]); XX[pid] += np.outer(x, x); Xy[pid] += x * y
        if PAIRS[pid]["cond"] == "incongruent":
            c = tgt["objects"][tgt["roles"]["b"]]["color"]; hit[pid] += [a["s0"]["pred"] == c, a["sf"]["pred"] == c, 1]
    ids = sorted({p for p, _ in ans}); G, g = np.stack([XX[i] for i in ids]), np.stack([Xy[i] for i in ids]); rng = np.random.default_rng(900 + s)
    W = rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), 6000).astype(float)
    beta = np.linalg.solve(np.einsum("bi,ijk->bjk", W, G), np.einsum("bi,ij->bj", W, g)[..., None])[..., 0]; est = np.linalg.solve(G.sum(0), g.sum(0))
    for j, k in enumerate(("name", "pos", "shape", "role"), 1): compare(f"{m} regression {k}", [est[j]] + interval(beta[:, j], 98.75), N[f"SC|{m}|reg_{k}"], 0.04)
    H = np.stack(list(hit.values())); SIGN = np.array([1, -1]); compare(f"{m} tag", ratio(H[:, :2], H[:, [2, 2]], 95, 910 + s), N[f"SC|{m}|tag"])

# ---- answer formats
for s, m in enumerate(("IVL", "7B", "GEM")):
    items = defaultdict(dict)
    for r in read(f"results/{MOD[m]}/p22_conf.jsonl"):
        if r["seq"][:2] == "S2": items[r["cond"], r["grid"], r["t"], r["seq"]][r["iface"]] = r
    both = lambda r: float(r["pred1"] == r["target1"] and r["pred2"] == r["target2"]); one = lambda r: float(r["pred"] == r["target"])
    for c, f in (("L", "text"), ("A", "image")):
        U = defaultdict(lambda: np.zeros(4))
        for (cond, grid, *_), x in items.items():
            if cond == c: U[grid] += [one(x["C"]) * one(x["S"]), (both(x["TFcs"]) + both(x["TFsc"])) / 2, one(x["J9"]), 1]
        U = np.stack(list(U.values())); lv = N[f"J|{m}|{f}|level"]
        SIGN = np.array([1, -1]); compare(f"{m} {f} two fields - tile code", ratio(U[:, [1, 2]], U[:, [3, 3]], lv, 920 + s), N[f"J|{m}|{f}|two_minus_tile"])
        compare(f"{m} {f} two questions - two fields", ratio(U[:, [0, 1]], U[:, [3, 3]], lv, 930 + s), N[f"J|{m}|{f}|sep_minus_two"])
    U = defaultdict(lambda: defaultdict(lambda: np.zeros(8)))   # partner's value: question, fields (exchange), question, fields (naming control), and the counts
    for r in read(f"results/{MOD[m]}/p24_conf.jsonl"):
        for u in {"X1c": ("shape",), "X1s": ("color",), "M2": ("shape", "color")}.get(r["seq"], ()):
            v = r["cvals" if u == "color" else "svals"][1]; k = 0 if r["seq"] != "M2" else 2
            if r["iface"] in ("TFcs", "TFsc"): k += 1; y = r["pred1" if r["order"][0] == u else "pred2"] == v
            elif r["iface"] == ("C" if u == "color" else "S"): y = r["pred"] == v
            else: continue
            U[r["cond"]][r["grid"]][k] += y; U[r["cond"]][r["grid"]][k + 4] += 1
    for c, f in (("L", "text"), ("A", "image")):
        Z = np.stack(list(U[c].values())); SIGN = np.array([1, -1, -1, 1])
        compare(f"{m} {f} net reduction of over-updates", ratio(Z[:, :4], Z[:, 4:], N[f"T|{m}|{f}|level"], 940 + s), N[f"T|{m}|{f}|D"])

# ---- pilot with LVR-7B (clusters: 20 grids)
R = read("results/lvr-7b/esc_lvr_controls_pilot.jsonl"); grids = sorted({r["grid"] for r in R}); SIGN = np.array([1, -1])
for name in [k[4:] for k in N if k.startswith("LVR|") and " - " in k]:
    what, arms = name.split(": "); a, b = arms.split(" - "); num, den = np.zeros((len(grids), 2)), np.zeros((len(grids), 2))
    for r in R:
        if r["arm"] not in (a, b) or (r["family"] == "readback") != (what == "readback"): continue
        i, j = grids.index(r["grid"]), int(r["arm"] == b); num[i, j] += r["pred"] == (r["orig"] if what == "stale" else r["target"]); den[i, j] += 1
    compare("pilot " + name, ratio(num, den, 95, 950), N["LVR|" + name], 0.02)
print(f"{n - bad} of {n} results agree between the two implementations; largest difference of an interval limit {worst:.3f}"); sys.exit(bad > 0)
