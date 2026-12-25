"""The registered tests behind the letter: outcome of each registered rule, and Holm's procedure over all of them.
Estimates and intervals are recomputed from the raw rows (letter_numbers.json) and must agree with the registered reports.
p-values: one-sided, from the bootstrap interval by the normal approximation (as analysis/familywise.py). A rule that needs
several intervals above zero takes the largest p-value; a rule that searches k layers takes the smallest layer p-value times k.
Usage (repository root): .venv/bin/python paper/spl/scripts/letter_tests.py  -> paper/spl/scripts/letter_tests.json"""
import json, re
from scipy.stats import norm

N = json.load(open("paper/spl/scripts/letter_numbers.json"))
REP = open("results/phase2_report.txt").read(); P15 = open("results/p15_report.txt").read(); P16 = json.load(open("results/p16_registered.json"))
MOD = {"IVL": "internvl3.5-8b", "7B": "qwen2.5-vl-7b", "32B": "qwen2.5-vl-32b-4bit", "GEM": "gemma3-27b-4bit"}
NAME = {"IVL": "InternVL", "7B": "Qwen 7B", "32B": "Qwen 32B", "GEM": "Gemma"}
V = r"([+-]?\d+\.\d+)"; IV = rf"{V} \[{V}, {V}\]"
FAM = []


def p1(e, level, null=0.0):
    se = (e[2] - e[1]) / (2 * norm.ppf((1 + level / 100) / 2))
    return float(norm.sf((e[0] - null) / se)) if se > 0 else float(e[0] <= null)


def same(a, b, tol=0.012):
    assert abs(a[0] - b[0]) < 6e-4 and abs(a[1] - b[1]) < tol and abs(a[2] - b[2]) < tol, (a, b)


def block(text, title, m, head="## "):
    t = text[text.index(title):] if title else text
    t = t[t.index(head + MOD[m]):]; j = t.find("\n" + head, 5); k = t.find("\n=====", 5) if head == "## " else -1
    return t[:min(x for x in (j, k, len(t)) if x > 0)]


def add(group, test, m, fmt, est, level, p, passed, note=""):
    FAM.append(dict(group=group, test=test, model=NAME[m], format=fmt, est=est[0], lo=est[1], hi=est[2], level=level, p=p, passed=bool(passed), note=note))


G1, G2, G3, G4 = "Stale answers", "Reading the original entries", "Address in the question", "Over-updates"
for m in MOD:
    e = N[f"P8|{m}|text|diff"]
    same(e, list(map(float, re.search(r"L_txt: stale\(3 swaps\) - stale\(3 repaints, one of the queried cell\) " + IV, block(REP, "P8: stated (repaint) vs traced (swap)", m)).groups())))
    add(G1, "Stale share, 3 swaps minus 3 repaints", m, "text", e, 95, p1(e, 95), e[1] > 0)
for m in ("IVL", "7B", "GEM"):
    e, u = N[f"KO|{m}|text|reg_p3c_acc"], N[f"KO|{m}|text|reg_p3c_U"]
    b = REP[REP.index(f"## {MOD[m]}, code mode"):]
    same(e, list(map(float, re.search(r"noncancel3 l>= 0 all    : acc\(src\) - acc\(ctl\) " + IV, b).groups())))
    add(G2, "Accuracy, queried minus control entry hidden from all later tokens", m, "text", e, 95, max(p1(e, 95), p1(u, 95, 1 / 8)), e[1] > 0 and u[1] > 1 / 8)
for m in ("IVL", "7B", "GEM"):
    for fmt, arm in (("text", "L_txt"), ("image", "A_img")):
        if f"KO|{m}|{fmt}|reg_p3f" not in N: continue
        e = N[f"KO|{m}|{fmt}|reg_p3f"]
        same(e, list(map(float, re.search(rf"{arm} pooled.*?acc\(instruction\) - acc\(steps\) " + IV, block(REP, "P3f: the question without the swap steps", m)).groups())))
        add(G2, "Accuracy, instruction minus swaps hidden from the read-out", m, fmt, e, 95, p1(e, 95), e[1] > 0)
for m in ("IVL", "7B", "GEM"):
    for fmt, arm in (("text", "L_txt"), ("image", "A_img")):
        if f"KO|{m}|{fmt}|reg_p11a_codelist" not in N: continue
        e = N[f"KO|{m}|{fmt}|reg_p11a_codelist"]; b = block(REP, "P11a: which part of the read-out", m); b = b[b.index(f"  {arm}: none"):]
        same(e, list(map(float, re.search(r"hidden from the codelist \(l>=0\): stale [\d.]+; stale\(ctl\) - stale\(q\) " + IV, b).groups())))
        add(G2, "Stale share, control minus queried entry hidden from the code list", m, fmt, e, 95, p1(e, 95), e[1] > 0)
b = REP[REP.index("(grids 400-459, REGISTERED)"):]
e = N["KO|32B|image|reg_p10a"]; same(e, list(map(float, re.search(r"A_img: .*?stale\(noncancel3\) " + IV, b).groups())))
add(G2, "Photographs: stale share above chance (1/9)", "32B", "image", e, 95, p1(e, 95, 1 / 9), e[1] > 1 / 9)
e1, e2 = N["KO|32B|image|reg_p10b_stale"], N["KO|32B|image|reg_p10b_acc"]
x = re.search(r"A_img noncancel3 tiles from l>=0: queried hidden: stale reduction " + IV + r".*?correct hidden: accuracy drop " + IV, b); g = list(map(float, x.groups())); same(e1, g[:3]); same(e2, g[3:])
add(G2, "Photographs: stale share, none minus queried entry hidden", "32B", "image", e1, 95, max(p1(e1, 95), p1(e2, 95)), e1[1] > 0 and e2[1] > 0, "the rule also requires that hiding the correct entry lowers accuracy")
e = N["KO|32B|image|reg_p10c"]; same(e, list(map(float, re.search(r"A_img pooled     steps hidden.*?stale\(steps\) - stale\(instruction\) " + IV, b).groups())))
add(G2, "Photographs: stale share, swaps minus instruction hidden", "32B", "image", e, 95, p1(e, 95), e[1] > 0)
for h, key, title in (("H12a", "addr", "Address"), ("H12b", "self_stale", "Stale share, source with an unmoved cell"), ("H12c", "rescue", "Accuracy of 3-swap targets, 1-swap source")):
    for m in MOD:
        W = N[f"P12|{m}|window"]
        for fmt, cond in (("text", "L_txt_labelled"), ("image", "A_img_grid")):
            if f"P12|{m}|{fmt}|addr|{W[0]}" not in N: continue
            b = block(REP, "P12: does the question carry an address?", m); b = b[b.index(f"[code | {cond}]"):]; b = b[:b.find("\n  [", 5) if b.find("\n  [", 5) > 0 else len(b)]
            sub = b[b.index(h + " "):b.index("=> " + h)]; verdict = re.search(rf"=> {h} (PASSES at layers \[([\d, ]+)\]|fails)", b)
            ok = verdict.group(1).startswith("PASSES"); L = [int(t) for t in verdict.group(2).split(",")] if ok else W
            ps, second = {}, {}
            for l in W:
                e = N[f"P12|{m}|{fmt}|{key}|{l}"]
                pat = {"H12a": rf"l={l}: address {IV} \| address - max\(others\) {IV}", "H12b": rf"l={l}: stale change {IV} \| minus same {IV}", "H12c": rf"l={l}: accuracy change {IV}"}[h]
                g = list(map(float, re.search(pat, sub).groups())); same(e, g[:3])
                ps[l] = max([p1(e, 99)] + ([p1(g[3:6], 99)] if len(g) > 3 else [])); second[l] = g[3:6] if len(g) > 3 else None
            best = max(L, key=lambda l: N[f"P12|{m}|{fmt}|{key}|{l}"][0])
            note = f"layer {best}" + (f"; minus the largest alternative {second[best][0]:+.2f} [{second[best][1]:.2f}, {second[best][2]:.2f}]" if h == "H12a" else "")
            add(G3, title, m, fmt, N[f"P12|{m}|{fmt}|{key}|{best}"], 99, min(1.0, 5 * min(ps.values())), ok, note)
P23 = json.load(open("results/p23_registered.json"))
for m in MOD:
    e, lv = N[f"TAG|{m}|reg_h34f"], N[f"TAG|{m}|level"]; g = P23[MOD[m]]; same(e, g["G_PN_s0"], 0.02); assert abs(g["level"] * 100 - lv) < 1e-9
    add(G3, "Tags moved: source's position minus its tag", m, "image", g["G_PN_s0"], lv, p1(g["G_PN_s0"], lv), g["H34f"] == "POSITION", f"layer {N[f'TAG|{m}|layer']}")
sec = {m: P15[P15.index("===== " + MOD[m]):] for m in MOD}; sec = {m: s[:s.find("\n=====", 5) if s.find("\n=====", 5) > 0 else len(s)] for m, s in sec.items()}
for fmt, g in (("text", "grid L"), ("image", "grid A")):
    for m in MOD:
        s = sec[m][sec[m].index(f"  {g}: "):]; meas = re.search(r"measurable (\w+)", s).group(1) == "True"
        if not meas: continue
        e = N[f"OU|{m}|{fmt}|reg_h27a"]; same(e, list(map(float, re.search(r"H27a leak-bystander " + IV, s).groups())))
        add(G4, "Partner's minus any other value, unmoved feature", m, fmt, e, 95, p1(e, 95), e[1] > 0)
for m in MOD:
    e = N[f"OU|{m}|reg_h27c"]; same(e, list(map(float, re.search(r"H27c leak\(control\) - leak\(partner\) " + IV, sec[m]).groups())))
    add(G4, "Partner's value, control minus partner's entry hidden", m, "text", e, 95, p1(e, 95), e[1] > 0)
for m in MOD:
    e = N[f"OU|{m}|probe_no"]; same(e, list(map(float, re.search(r"H27d probe 'untouched changed\?' -> no: " + IV, sec[m]).groups())))
    add(G4, "Unmoved feature reported as unchanged (rule: above 0.5)", m, "text", e, 95, p1(e, 95, 0.5), e[1] > 0.5)
for h, key, title in (("H28a", "reg_h28a", "Partner's address, one-feature minus control source"), ("H28b", "reg_h28b", "Address minus content, over-updating sources")):
    for m in MOD:
        W = P16[MOD[m]]["window"]; ps = {l: p1(N[f"P16|{m}|{key}|{l}"], 99) for l in W}
        for l in W: same(N[f"P16|{m}|{key}|{l}"], P16[MOD[m]]["by_layer"][str(l)]["H28a_lk_minus_sf" if h == "H28a" else "H28b"], 0.02)
        best = max(W, key=lambda l: N[f"P16|{m}|{key}|{l}"][0])
        add(G4, title, m, "text", P16[MOD[m]]["by_layer"][str(best)]["H28a_lk_minus_sf" if h == "H28a" else "H28b"], 99, min(1.0, 5 * min(ps.values())), P16[MOD[m]][h] if isinstance(P16[MOD[m]][h], bool) else len(P16[MOD[m]][h]) > 0, f"layer {best}")

run = 0.0
for i, t in enumerate(sorted(FAM, key=lambda t: t["p"])):
    run = max(run, min(1.0, t["p"] * (len(FAM) - i))); t["p_holm"] = run
json.dump(FAM, open("paper/spl/scripts/letter_tests.json", "w"), indent=0)
npass = [t for t in FAM if t["passed"]]
print(len(FAM), "registered tests;", len(npass), "pass their own rule;", sum(t["p_holm"] < 0.05 for t in npass), "of these pass Holm; largest adjusted p among them %.1e" % max(t["p_holm"] for t in npass))
for t in FAM:
    if not t["passed"]: print("  failed:", t["model"], t["format"], t["test"], "%+.3f [%+.3f, %+.3f]" % (t["est"], t["lo"], t["hi"]), t["note"], "Holm p %.2g" % t["p_holm"])
