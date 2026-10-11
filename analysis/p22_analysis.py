"""P22 registered analysis (PREREG amendment 33). Per model and condition (L primary, A secondary), over item contexts
(grid x triple x sequence); grid-cluster bootstrap, 4000 resamples, seed 0.
  B_sep = 1(C right and S right)        two separate calls, matched code books and response style
  J2f   = mean over field orders of 1(both fields right)   one call, two fields (neutral question)
  JX    = the same with the feature-explicit question
  J9    = 1(tile right)                  one call, nine tile codes
  Delta2 = B_sep - J2f; Delta1 = J2f - J9 (split copies S2cs + S2sc); E2-adjusted versions subtract the same over E2.
  K (forced arm): per field order (f1, f2), with v_r(f) the value of role r's tile,
     K = 1/2 [1(f2 | f1 forced to v_b(f1) = v_b(f2)) - 1(f2 | f1 forced to v_c(f1) = v_b(f2))]
       + 1/2 [1(f2 | f1 forced to v_c(f1) = v_c(f2)) - 1(f2 | f1 forced to v_b(f1) = v_c(f2))], averaged over orders.
  D_split = JX - J2f (split); D_specific = D_split - (JX - J2f)(E2).
Decisions (labelled text; InternVL and Gemma primary at 98.75% = Bonferroni over 2 tests x 2 models; 7B and 32B
secondary at 95%; the image condition is tested only where it passed the development gate, at the same levels):
  H33a Delta1: JOINT-CODE COST if lower > 0; NO JOINT-CODE COST if inside [-0.05, +0.05]; else INCONCLUSIVE.
  H33b Delta2: ONE-RESPONSE COST if lower > 0; NO ONE-RESPONSE COST if inside [-0.05, +0.05]; else INCONCLUSIVE.
  H33c (secondary, 95%) K: OBJECT CARRY-OVER if the lower bounds of K_split and K_split - K_E2 are > 0; INDEPENDENT
       FIELDS if K_split lies inside [-0.05, +0.05]; else INCONCLUSIVE.
  H33d (secondary, 95%) D_split: INSTRUCTION EFFECT if lower > 0; NO INSTRUCTION EFFECT if inside [-0.05, +0.05].
Usage: python analysis/p22_analysis.py <exp> [models...] [--dry]   (writes results/p22_report.txt / p22_registered.json
unless --dry)"""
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
SPLIT = ("S2cs", "S2sc")
IDX = {"q": 0, "b": 1, "c": 2}


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


def contexts(R):
    C = defaultdict(dict)
    for r in R:
        C[(r["cond"], r["grid"], r["t"], r["seq"])][r["iface"]] = r
    return C


def v(row, role, f):
    return (row["cvals"] if f == "color" else row["svals"])[IDX[role]]


def K_of(row):
    f1, f2 = row["order"]
    F = row["forced2"]
    hit = lambda forced_role, target_role: F[v(row, forced_role, f1)]["pred"] == v(row, target_role, f2)
    return 0.5 * (hit("b", "b") - hit("c", "b")) + 0.5 * (hit("c", "c") - hit("b", "c"))


def stats(ctx):
    d = {}
    d["B_sep"] = float(ctx["C"]["correct"] and ctx["S"]["correct"])
    d["J2f"] = mean([ctx["TFcs"]["correct"], ctx["TFsc"]["correct"]])
    d["JX"] = mean([ctx["TXcs"]["correct"], ctx["TXsc"]["correct"]])
    d["J9"] = float(ctx["J9"]["correct"])
    d["C"], d["S"] = float(ctx["C"]["correct"]), float(ctx["S"]["correct"])
    for o in ("cs", "sc"):
        r = ctx["TF" + o]
        d[f"TF{o}_f1"], d[f"TF{o}_f2"] = float(r["correct1"]), float(r["correct2"])
    if "forced2" in ctx["TFcs"]:
        d["K"] = mean([K_of(ctx["TFcs"]), K_of(ctx["TFsc"])])
    return d


def boot(by_grid, fn, level):
    keys = sorted(by_grid)
    est = fn([by_grid[k] for k in keys])
    rng = random.Random(0)
    bs = sorted(fn([by_grid[rng.choice(keys)] for _ in keys]) for _ in range(NB))
    a = (1 - level) / 2
    return [est, bs[int(a * NB)], bs[int((1 - a) * NB) - 1]]


def m_over(seqs, key):
    return lambda G: mean(d[key] for g in G for (seq, d) in g if seq in seqs and key in d)


def diff(f, g):
    return lambda G: f(G) - g(G)


def verdict(ci, pos, null, other="INCONCLUSIVE"):
    if ci[1] > 0:
        return pos
    if -0.05 <= ci[1] and ci[2] <= 0.05:
        return null
    return other


out, lines = {}, []
for M in MODELS:
    try:
        R = [json.loads(l) for l in open(f"results/{M}/{exp}.jsonl")]
    except FileNotFoundError:
        continue
    C = contexts(R)
    for cond in ("L", "A"):
        by = defaultdict(list)
        for (c, g, t, seq), ctx in C.items():
            if c == cond and len(ctx) == 7:
                by[g].append((seq, stats(ctx)))
        if not by:
            continue
        lvl = 0.9875 if M in PRIMARY else 0.95
        J2f_s, J9_s, B_s, JX_s = (m_over(SPLIT, k) for k in ("J2f", "J9", "B_sep", "JX"))
        J2f_e, J9_e, B_e, JX_e = (m_over(("E2",), k) for k in ("J2f", "J9", "B_sep", "JX"))
        K_s, K_e = m_over(SPLIT, "K"), m_over(("E2",), "K")
        res = dict(level=lvl, n_grids=len(by))
        res["Delta1"] = boot(by, diff(J2f_s, J9_s), lvl)
        res["Delta2"] = boot(by, diff(B_s, J2f_s), lvl)
        res["G"] = boot(by, diff(B_s, J9_s), 0.95)
        res["Delta1_E"] = boot(by, lambda G: (J2f_s(G) - J9_s(G)) - (J2f_e(G) - J9_e(G)), 0.95)
        res["Delta2_E"] = boot(by, lambda G: (B_s(G) - J2f_s(G)) - (B_e(G) - J2f_e(G)), 0.95)
        res["K_split"] = boot(by, K_s, 0.95)
        res["K_E2"] = boot(by, K_e, 0.95)
        res["K_split_minus_E2"] = boot(by, diff(K_s, K_e), 0.95)
        res["K_RB"] = boot(by, m_over(("RB",), "K"), 0.95)
        res["D_split"] = boot(by, diff(JX_s, J2f_s), 0.95)
        res["D_specific"] = boot(by, lambda G: (JX_s(G) - J2f_s(G)) - (JX_e(G) - J2f_e(G)), 0.95)
        for seq in ("RB", "E2", "S0", "S1c", "S2cs", "S2sc"):
            for k in ("B_sep", "J2f", "JX", "J9", "C", "S", "TFcs_f1", "TFcs_f2", "TFsc_f1", "TFsc_f2"):
                res[f"{seq}:{k}"] = m_over((seq,), k)(list(by.values()))
        res["H33a"] = verdict(res["Delta1"], "JOINT-CODE COST", "NO JOINT-CODE COST")
        res["H33b"] = verdict(res["Delta2"], "ONE-RESPONSE COST", "NO ONE-RESPONSE COST")
        if res["K_split"][1] > 0 and res["K_split_minus_E2"][1] > 0:
            res["H33c"] = "OBJECT CARRY-OVER"
        elif -0.05 <= res["K_split"][1] and res["K_split"][2] <= 0.05:
            res["H33c"] = "INDEPENDENT FIELDS"
        else:
            res["H33c"] = "INCONCLUSIVE"
        res["H33d"] = verdict(res["D_split"], "INSTRUCTION EFFECT", "NO INSTRUCTION EFFECT")
        out[f"{M}|{cond}"] = res
        f3 = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
        lines.append(f"== {M} {cond} ({len(by)} grids; primary level {lvl})")
        lines.append(f"  split: B_sep {res['S2cs:B_sep'] / 2 + res['S2sc:B_sep'] / 2:.3f}  J2f {res['S2cs:J2f'] / 2 + res['S2sc:J2f'] / 2:.3f}  "
                     f"JX {res['S2cs:JX'] / 2 + res['S2sc:JX'] / 2:.3f}  J9 {res['S2cs:J9'] / 2 + res['S2sc:J9'] / 2:.3f}")
        lines.append(f"  H33a Delta1 = J2f - J9  {f3(res['Delta1'])}  -> {res['H33a']}   (E2-adjusted {f3(res['Delta1_E'])})")
        lines.append(f"  H33b Delta2 = B_sep - J2f {f3(res['Delta2'])}  -> {res['H33b']}   (E2-adjusted {f3(res['Delta2_E'])})")
        lines.append(f"  G = B_sep - J9 {f3(res['G'])}")
        lines.append(f"  H33c K split {f3(res['K_split'])}, E2 {f3(res['K_E2'])}, split - E2 {f3(res['K_split_minus_E2'])}, "
                     f"RB {f3(res['K_RB'])} -> {res['H33c']}")
        lines.append(f"  H33d D_split {f3(res['D_split'])}, D_specific {f3(res['D_specific'])} -> {res['H33d']}")
        for seq in ("RB", "E2", "S0", "S1c", "S2cs", "S2sc"):
            lines.append(f"  {seq:5s} B_sep {res[seq + ':B_sep']:.3f} J2f {res[seq + ':J2f']:.3f} JX {res[seq + ':JX']:.3f} "
                         f"J9 {res[seq + ':J9']:.3f} | C {res[seq + ':C']:.3f} S {res[seq + ':S']:.3f} | colour-first f1/f2 "
                         f"{res[seq + ':TFcs_f1']:.3f}/{res[seq + ':TFcs_f2']:.3f} shape-first f1/f2 "
                         f"{res[seq + ':TFsc_f1']:.3f}/{res[seq + ':TFsc_f2']:.3f}")
print("\n".join(lines))
if not DRY:
    open("results/p22_report.txt", "w").write("\n".join(lines) + "\n")
    json.dump(out, open("results/p22_registered.json", "w"), indent=1)
