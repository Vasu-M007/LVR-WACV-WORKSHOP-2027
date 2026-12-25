"""All numbers of the PRL paper. The task, knockout, patching, tag and over-update values come from
paper/spl/scripts/letter_numbers.json (recomputed there from the raw answers). This script adds, from the raw answers:
the scene pairs with different layouts, the three answer formats, two-field answers and over-updates, and the pilot with
the latent-reasoning model. Point estimates must equal the registered reports; intervals are the registered ones.
It then puts every registered test behind the paper into one family and applies Holm's procedure.
Usage (repository root): .venv/bin/python paper/prl/scripts/prl_numbers.py -> paper/prl/scripts/prl_numbers.json, prl_tests.json"""
import json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import norm

MOD = {"IVL": "internvl3.5-8b", "7B": "qwen2.5-vl-7b", "32B": "qwen2.5-vl-32b-4bit", "GEM": "gemma3-27b-4bit"}
NAME = {"IVL": "InternVL", "7B": "Qwen 7B", "32B": "Qwen 32B", "GEM": "Gemma"}
O = "paper/prl/scripts/"
rd = lambda f: [json.loads(l) for l in open(f)]


def boot(units, level=95, seed=0):
    """units: list of (numerator, denominator) per cluster; percentile interval of the pooled mean."""
    a = np.array(units, float); rng = np.random.default_rng(seed); i = rng.integers(0, len(a), (4000, len(a)))
    s = a[i].sum(1); b = s[:, 0] / s[:, 1]; q = (100 - level) / 2
    return [float(a[:, 0].sum() / a[:, 1].sum()), float(np.percentile(b, q)), float(np.percentile(b, 100 - q))]


def scenes(m):
    out = {}; P = {p["pair"]: p for p in json.load(open("data/clevr/p25_pairs.json"))["pairs"]}
    S = json.load(open(f"results/{MOD[m]}/p25_summary.json")); C = defaultdict(lambda: defaultdict(int)); n = defaultdict(int)
    for r in rd(f"results/{MOD[m]}/p25_routes_conf.jsonl"):
        if r["stype"] not in ("s0", "sf"): continue
        T = P[r["pair"]]["members"][1 if r["dir"] == "01" else 0]; col = lambda i: T["objects"][i]["color"]
        n[r["cond"], r["stype"]] += 1
        for k, i in (("tag", T["roles"]["b"]), ("pos", T["pos_as_target"]), ("role", T["roles"]["e"])):
            C[r["cond"], r["stype"]][k] += r["pred"] == col(i)
        C[r["cond"], r["stype"]]["content"] += r["pred"] == r["s_pred"]
    tag = C["incongruent", "s0"]["tag"] / n["incongruent", "s0"] - C["incongruent", "sf"]["tag"] / n["incongruent", "sf"]
    assert abs(tag - S["H36a"]["est"]) < 1e-9, (m, tag, S["H36a"])
    out[f"SC|{m}|tag"] = [S["H36a"][k] for k in ("est", "lo", "hi")]
    for k in ("name", "pos", "shape", "role"): out[f"SC|{m}|reg_{k}"] = [S["H36c"][k][x] for x in ("est", "lo", "hi")]
    for s in ("s0", "sf"):
        N_ = n["congruent", s] + n["incongruent", s]
        for k in ("tag", "pos", "role", "content"):
            v = (C["congruent", s][k] + C["incongruent", s][k]) / N_
            assert k == "content" or abs(v - S["descriptive"]["all"][s]["name" if k == "tag" else k]) < 1e-9, (m, s, k, v)
            out[f"SC|{m}|{k}|{s}"] = v
    out[f"SC|{m}|n"] = n["congruent", "s0"] + n["incongruent", "s0"]; out[f"SC|{m}|readback"] = S["readback"]
    return out


def joint(m):
    out = {}; REG = json.load(open("results/p22_registered.json"))
    C = defaultdict(dict)
    for r in rd(f"results/{MOD[m]}/p22_conf.jsonl"):
        if r["seq"] in ("S2cs", "S2sc"): C[r["cond"], r["grid"], r["t"], r["seq"]][r["iface"]] = r
    for c, f in (("L", "text"), ("A", "image")):
        U = defaultdict(lambda: np.zeros(4))
        for (cond, g, *_), x in C.items():
            if cond == c and len(x) == 7:
                U[g] += [x["C"]["correct"] and x["S"]["correct"], (x["TFcs"]["correct"] + x["TFsc"]["correct"]) / 2, x["J9"]["correct"], 1]
        R = REG[f"{MOD[m]}|{c}"]; T = sum(U.values())
        for i, k in enumerate(("sep", "two", "tile")): out[f"J|{m}|{f}|{k}"] = boot([(u[i], u[3]) for u in U.values()])
        assert abs((T[1] - T[2]) / T[3] - R["Delta1"][0]) < 1e-9 and abs((T[0] - T[1]) / T[3] - R["Delta2"][0]) < 1e-9, m
        out[f"J|{m}|{f}|two_minus_tile"] = R["Delta1"]; out[f"J|{m}|{f}|sep_minus_two"] = R["Delta2"]
        out[f"J|{m}|{f}|level"] = R["level"] * 100; out[f"J|{m}|{f}|n"] = int(T[3])
    REG = json.load(open("results/p24_registered.json")); C = defaultdict(dict)
    for r in rd(f"results/{MOD[m]}/p24_conf.jsonl"):
        if r["seq"] in ("X1c", "X1s"): C[r["cond"], r["grid"], r["t"], r["seq"]][r["iface"]] = r
    for c, f in (("L", "text"), ("A", "image")):
        one, two = [], []
        for (cond, g, t, seq), x in C.items():
            if cond != c or len(x) != 5: continue
            u, su = ("shape", "S") if seq == "X1c" else ("color", "C"); vb = x["C"]["cvals"][1] if u == "color" else x["C"]["svals"][1]
            one.append(x[su]["pred"] == vb); two += [x[o][f"pred{1 if x[o]['order'][0] == u else 2}"] == vb for o in ("TFcs", "TFsc")]
        R = REG[f"{MOD[m]}|{c}"]; assert abs(np.mean(one) - R["OU_single"]) < 1e-9 and abs(np.mean(two) - R["OU_field"]) < 1e-9, (m, f)
        out[f"T|{m}|{f}|one"] = float(np.mean(one)); out[f"T|{m}|{f}|two"] = float(np.mean(two)); out[f"T|{m}|{f}|D"] = R["D"]; out[f"T|{m}|{f}|level"] = R["level"] * 100
    return out


def pilot(_):
    out = {}; R = rd("results/lvr-7b/esc_lvr_controls_pilot.jsonl"); S = json.load(open("results/lvr_pilot_summary.json"))
    for a in ("none", "own", "mean", "other", "random", "pad", "ko"):
        sw = [r for r in R if r["arm"] == a and r["family"] != "readback"]; rb = [r for r in R if r["arm"] == a and r["family"] == "readback"]
        v = {"stale": np.mean([r["pred"] == r["orig"] for r in sw]), "acc": np.mean([r["correct"] for r in sw]), "readback": np.mean([r["correct"] for r in rb])}
        for k in v: assert abs(v[k] - S["arms"][a][k]) < 1e-9; out[f"LVR|{a}|{k}"] = float(v[k])
    for k, v in S["contrasts"].items(): out[f"LVR|{k}"] = v
    return out


def p1(e, level, null=0.0):
    se = (e[2] - e[1]) / (2 * norm.ppf((1 + level / 100) / 2)); return float(norm.sf((e[0] - null) / se))


if __name__ == "__main__":
    N = json.load(open("paper/spl/scripts/letter_numbers.json")); old = len(N)
    with ProcessPoolExecutor(6) as ex:
        J = [ex.submit(scenes, m) for m in MOD] + [ex.submit(joint, m) for m in ("IVL", "7B", "GEM")] + [ex.submit(pilot, 0)]
        for j in J: N.update(j.result())
    W = json.load(open("results/p25_where.json"))
    for k, v in W.items():
        mm, st = k.split("|"); m = next(a for a in MOD if MOD[a] == mm)
        for c, x in v.items(): N[f"W|{m}|{st}|{c}"] = x
    json.dump(N, open(O + "prl_numbers.json", "w"), indent=0)
    FAM = [dict(t) for t in json.load(open("paper/spl/scripts/letter_tests.json"))]; P23 = json.load(open("results/p23_registered.json"))
    def add(group, test, m, fmt, e, lv, note=""): FAM.append(dict(group=group, test=test, model=NAME[m], format=fmt, est=e[0], lo=e[1], hi=e[2], level=lv, p=p1(e, lv), passed=e[1] > 0, note=note))
    G = "Scenes with different layouts"
    for m in MOD: add(G, "Tagged object, copying minus control source (no shared shape)", m, "scenes", N[f"SC|{m}|tag"], 95)
    for k, t in (("pos", "nearest to the source object"), ("shape", "same shape as the source object"), ("role", "copied from in the target's own change")):
        for m in MOD: add(G, f"Regression effect: {t}", m, "scenes", N[f"SC|{m}|reg_{k}"], 98.75)
    for m in MOD:
        r = P23[MOD[m]]; e = N[f"GEN|{m}|clevr|excess"]; add("Over-updates", "CLEVR scenes: partner's minus any other color, net of mention", m, "scenes", next(v for k, v in r.items() if isinstance(v, list) and len(v) == 3 and abs(v[0] - e[0]) < 1e-9 and v[1] < v[0]), r["level"] * 100)
    for m in ("IVL", "7B", "GEM"): add("Answer format", "Both features correct, two fields minus one tile code", m, "text", N[f"J|{m}|text|two_minus_tile"], N[f"J|{m}|text|level"])
    for m in ("IVL", "7B", "GEM"): add("Answer format", "Over-update, one-feature question minus two-field answer", m, "text", N[f"T|{m}|text|D"], N[f"T|{m}|text|level"])
    run = 0.0
    for i, t in enumerate(sorted(FAM, key=lambda t: t["p"])): run = max(run, min(1.0, t["p"] * (len(FAM) - i))); t["p_holm"] = run
    json.dump(FAM, open(O + "prl_tests.json", "w"), indent=0); ok = [t for t in FAM if t["passed"]]
    print(old, "->", len(N), "values;", len(FAM), "tests,", len(ok), "pass,", sum(t["p_holm"] < 0.05 for t in ok), "of these pass Holm; Holm passes among failed:", sum(t["p_holm"] < 0.05 for t in FAM if not t["passed"]), "; largest adjusted p %.3f" % max(t["p_holm"] for t in ok))
    from collections import Counter
    print(Counter(t["group"] for t in FAM)); print("failed:"); [print("  ", t["model"], t["format"], t["test"], f"{t['est']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}]") for t in FAM if not t["passed"]]
