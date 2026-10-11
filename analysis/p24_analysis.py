"""P24 registered analysis (amendment 35): over-updates after one-feature exchanges, single question vs two-field field.
Per model and condition (L primary, A secondary), item contexts (grid x pair x sequence); grid-cluster bootstrap, 4000
resamples, seed 0. For X1c (colours exchanged) the untouched feature u is shape; for X1s, colour. The over-update is u
answered with b's value (its correct value is q's own).
  OU_single = over-update rate of the single question about u (S for X1c, C for X1s)
  OU_field  = over-update rate of u as a field of a two-field response, averaged over the two field orders
  H35a  D = (OU_single - OU_field) on X1c + X1s  minus  the same on M2 (q and b named, nothing changes):
        FIELD REMOVES if lower > 0; NO DIFFERENCE if inside [-0.05, +0.05]; else INCONCLUSIVE.
        InternVL and Gemma primary (97.5%), 7B and 32B secondary (95%).
  H35b  (secondary, 95%) moved feature right: single question minus field (reported with order).
Usage: python analysis/p24_analysis.py <exp> [models...] [--dry]"""
import json
import random
import sys
from collections import defaultdict

args = [x for x in sys.argv[1:] if not x.startswith("--")]
DRY = "--dry" in sys.argv
exp = args[0]
MODELS = args[1:] or ["internvl3.5-8b", "gemma3-27b-4bit", "qwen2.5-vl-7b", "qwen2.5-vl-32b-4bit"]
PRIMARY = {"internvl3.5-8b", "gemma3-27b-4bit"}
NB = 4000
IDX = {"q": 0, "b": 1, "c": 2}


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


def boot(by, fn, level):
    keys = sorted(by)
    est = fn([by[k] for k in keys])
    rng = random.Random(0)
    bs = sorted(fn([by[rng.choice(keys)] for _ in keys]) for _ in range(NB))
    a = (1 - level) / 2
    return [est, bs[int(a * NB)], bs[int((1 - a) * NB) - 1]]


def stats(seq, ctx):
    """Per context: over-update and moved-feature accuracy, single question vs field (by order)."""
    if seq in ("X1c", "M2_c"):
        u, mv, su, sm = "shape", "color", "S", "C"
    else:
        u, mv, su, sm = "color", "shape", "C", "S"
    vb = lambda f: ctx["C"]["cvals"][1] if f == "color" else ctx["C"]["svals"][1]
    d = {"OU_single": float(ctx[su]["pred"] == vb(u)), "MV_single": float(ctx[sm]["correct"])}
    for o in ("TFcs", "TFsc"):
        r = ctx[o]
        k = 1 if r["order"][0] == u else 2
        d[f"OU_{o}"] = float(r[f"pred{k}"] == vb(u))
        d[f"U_first_{o}"] = k == 1
        km = 3 - k
        d[f"MV_{o}"] = float(r[f"correct{km}"])
    d["OU_field"] = (d["OU_TFcs"] + d["OU_TFsc"]) / 2
    d["MV_field"] = (d["MV_TFcs"] + d["MV_TFsc"]) / 2
    d["OU_u_first"] = mean(d[f"OU_{o}"] for o in ("TFcs", "TFsc") if d[f"U_first_{o}"])
    d["OU_u_second"] = mean(d[f"OU_{o}"] for o in ("TFcs", "TFsc") if not d[f"U_first_{o}"])
    return d


out, lines = {}, []
for M in MODELS:
    try:
        R = [json.loads(l) for l in open(f"results/{M}/{exp}.jsonl")]
    except FileNotFoundError:
        continue
    C = defaultdict(dict)
    for r in R:
        C[(r["cond"], r["grid"], r["t"], r["seq"])][r["iface"]] = r
    for cond in ("L", "A"):
        by = defaultdict(list)
        for (c, g, t, seq), ctx in C.items():
            if c != cond or len(ctx) != 5:
                continue
            if seq in ("X1c", "X1s"):
                by[g].append(("X", stats(seq, ctx)))
            elif seq == "M2":   # the mention control, scored both ways (u = shape and u = colour)
                by[g].append(("M", stats("M2_c", ctx)))
                by[g].append(("M", stats("M2_s", ctx)))
        if not by:
            continue
        lvl = 0.975 if M in PRIMARY else 0.95
        m_ = lambda kind, key: (lambda G: mean(d[key] for g in G for k, d in g if k == kind))
        D = lambda G: (m_("X", "OU_single")(G) - m_("X", "OU_field")(G)) - (m_("M", "OU_single")(G) - m_("M", "OU_field")(G))
        res = dict(level=lvl, n_grids=len(by))
        res["D"] = boot(by, D, lvl)
        res["MV_diff"] = boot(by, lambda G: m_("X", "MV_single")(G) - m_("X", "MV_field")(G), 0.95)
        for k in ("OU_single", "OU_field", "OU_u_first", "OU_u_second", "MV_single", "MV_field"):
            res[k] = m_("X", k)(list(by.values()))
            res["M2_" + k] = m_("M", k)(list(by.values()))
        x = res["D"]
        res["H35a"] = ("FIELD REMOVES" if x[1] > 0 else "NO DIFFERENCE" if -0.05 <= x[1] and x[2] <= 0.05 else "INCONCLUSIVE")
        out[f"{M}|{cond}"] = res
        f3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
        lines.append(f"== {M} {cond} ({len(by)} grids; level {lvl})")
        lines.append(f"  over-update: single {res['OU_single']:.3f}, field {res['OU_field']:.3f} (u first {res['OU_u_first']:.3f}, "
                     f"u second {res['OU_u_second']:.3f}); mention control single {res['M2_OU_single']:.3f}, field {res['M2_OU_field']:.3f}")
        lines.append(f"  H35a D {f3(res['D'])} -> {res['H35a']}")
        lines.append(f"  moved feature right: single {res['MV_single']:.3f}, field {res['MV_field']:.3f}; single - field {f3(res['MV_diff'])}")
print("\n".join(lines))
if not DRY:
    open("results/p24_report.txt", "w").write("\n".join(lines) + "\n")
    json.dump(out, open("results/p24_registered.json", "w"), indent=1)
