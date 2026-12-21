"""Error control across the paper (post hoc; added after the WACV review, reviewer TJbp).

Each registered study controlled error only within itself (its own interval levels, Bonferroni over the layers it
searched). This script puts every registered confirmatory test behind a claim of the main text into ONE family and
applies Holm's step-down procedure (family-wise error rate 0.05) and, for reference, Benjamini-Hochberg (FDR 0.05).

p-values. The registered analyses saved percentile-bootstrap intervals, not p-values. For each test we recover a
one-sided p-value for "effect > 0" from its saved interval by the normal approximation to the bootstrap distribution:
SE = (hi - lo) / (2 z_{(1+level)/2}), z = est / SE, p = 1 - Phi(z). Where a registered rule required several intervals
to clear zero (an intersection-union test), p is the largest of their p-values. Where the rule allowed the effect at
any of k searched layers (P12: five layers, 99% intervals; P16: five layers), p is the smallest layer p-value times k
(Bonferroni, as the registered rule). Values are read from the saved registered summaries (results/*_registered.json)
or, where no summary holds the interval, from the registered report lines, which must appear verbatim.

Usage (repository root): .venv/bin/python analysis/familywise.py  -> results/familywise.json, results/familywise.txt"""
import json
import re
from collections import OrderedDict

from scipy.stats import norm

R = "results"
MODELS = OrderedDict([("internvl3.5-8b", "InternVL"), ("qwen2.5-vl-7b", "7B"), ("qwen2.5-vl-32b-4bit", "32B"),
                      ("gemma3-27b-4bit", "Gemma")])
NUM = r"([+-]?\d+\.\d+)"
IV = rf"{NUM} \[{NUM}, {NUM}\]"
FAM = []


def p_one(est, lo, hi, level):
    z = norm.ppf((1 + level) / 2)
    se = (hi - lo) / (2 * z)
    if se <= 0:
        return 0.0 if est > 0 else 1.0
    return float(norm.sf(est / se))


def add(claim, model, test, est, lo, hi, level, p=None, src="", registered=None):
    """registered: the registered rule's outcome where it needs more than this interval (default: lower bound > 0)."""
    FAM.append(dict(claim=claim, model=MODELS.get(model, model), test=test, est=est, lo=lo, hi=hi, level=level,
                    p=p if p is not None else p_one(est, lo, hi, level), src=src,
                    nominal=bool(lo > 0) if registered is None else bool(registered)))


def J(name):
    return json.load(open(f"{R}/{name}"))


def section(text, title):
    """The block of a report from the line containing `title` to the next ===== banner pair."""
    i = text.index(title)
    j = text.find("\n=====", text.find("\n", i) + 200)
    return text[i:j if j > 0 else len(text)]


def model_blocks(block):
    out, cur = {}, None
    for line in block.splitlines():
        m = re.match(r"## (\S+)", line)
        if m:
            cur = m.group(1)
            out[cur] = []
        elif cur:
            out[cur].append(line)
    return {k: "\n".join(v) for k, v in out.items()}


REPORT = open(f"{R}/phase2_report.txt").read()

# 1. Stale answers belong to traced updates (P8, amendment 15): stale(3 swaps) - stale(3 repaints), labelled text, 95%
for m, b in model_blocks(section(REPORT, "P8: stated (repaint) vs traced (swap)")).items():
    x = re.search(r"L_txt: stale\(3 swaps\) - stale\(3 repaints, one of the queried cell\) " + IV, b)
    add("1 stale answers belong to traced updates", m, "P8 swaps minus repaints (text)", *map(float, x.groups()), 0.95,
        src="phase2_report P8")

# 2. The answer is read from the original entries: P3c (InternVL, registered primary) and P11a code-list knockouts, 95%
x = re.search(r"noncancel3 l>= 0 all    : acc\(src\) - acc\(ctl\) " + IV, REPORT)
add("2 the answer is read from the original entry", "internvl3.5-8b", "P3c read-out knockout (text)",
    *map(float, x.groups()), 0.95, src="phase2_report P3c")
for m, b in model_blocks(section(REPORT, "P11a: which part of the read-out")).items():
    for arm in ("A_img", "L_txt"):
        seg = re.search(rf"  {arm}: none.*?(?=\n  [AL]_|\Z)", b, re.S)
        if not seg:
            continue
        x = re.search(r"queried entry hidden from the codelist \(l>=0\): stale [\d.]+; stale\(ctl\) - stale\(q\) " + IV,
                      seg.group(0))
        add("2 the answer is read from the original entry", m,
            f"P11a code-list knockout ({'image' if arm == 'A_img' else 'text'})", *map(float, x.groups()), 0.95,
            src="phase2_report P11a")

# 3. The question carries an address (P12, amendment 22): H12a (both intervals > 0), H12b (both), H12c; 99%, 5 layers
p12 = section(REPORT, "P12: does the question carry an address?")
for m, b in model_blocks(p12).items():
    for arm_m in re.finditer(r"\[(\w+) \| (\w+)\].*?(?=\n  \[|\Z)", b, re.S):
        mode, cond = arm_m.group(1), arm_m.group(2)
        if mode != "code":
            continue
        blk = arm_m.group(0)
        arm = {"A_img_grid": "image", "L_txt_labelled": "text"}.get(cond, cond)
        for h, pat in (("H12a", r"H12a l=(\d+): address " + IV + r" \| address - max\(others\) " + IV),
                       ("H12b", r"l=(\d+): stale change " + IV + r" \| minus same " + IV),
                       ("H12c", r"l=(\d+): accuracy change " + IV)):
            sub = blk[blk.index(h):] if h in blk else ""
            if h == "H12b":
                sub = sub[:sub.find("H12c")]
            if h == "H12c":
                sub = sub[:sub.find("H12d") if "H12d" in sub else len(sub)]
            best = None
            for x in re.finditer(pat, sub):
                g = list(map(float, x.groups()))
                trip = [g[1:4]] + ([g[4:7]] if len(g) > 4 else [])
                p = max(p_one(*t, 0.99) for t in trip)
                if best is None or p < best[0]:
                    best = (p, int(g[0]), trip[0])
            if best is None:
                continue
            name = {"H12a": "address transfers", "H12b": "unmoved source makes the target stale",
                    "H12c": "1-swap source repairs 3-swap targets"}[h]
            passed = re.search(rf"=> {h} PASSES", blk) is not None
            add("3 the question carries an address", m, f"P12 {h} {name} ({arm}, layer {best[1]})", *best[2], 0.99,
                p=min(1.0, best[0] * 5), src="phase2_report P12", registered=passed)

# 4. What the transplanted state carries, tagged grids (P23 arm G, H34f position - name)
p23 = J("p23_registered.json")
for m in MODELS:
    e, lo, hi = p23[m]["G_PN_s0"]
    add("4 the transplanted state follows position, not tag (same layout)", m, "P23 H34f position minus name",
        e, lo, hi, p23[m]["level"], src="p23_registered.json")

# 5. Over-updates (P15 H27a, labelled-text grid; H27c partner knockout), 95%
p15 = J("p15_registered.json")
for m in MODELS:
    e, lo, hi = p15[m]["grid L"]["H_a"]
    add("5 over-updates", m, "P15 H27a partner minus bystander (text)", e, lo, hi, 0.95, src="p15_registered.json")
for m, b in model_blocks(open(f"{R}/p15_report.txt").read().replace("===== ", "## ")).items():
    x = re.search(r"H27c leak\(control\) - leak\(partner\) " + IV, b)
    if x:
        add("5 over-updates", m, "P15 H27c hiding the partner removes the over-update", *map(float, x.groups()), 0.95,
            src="p15_report")

# 6. The over-update rides on the question's address (P16 H28a; 99%, five layers)
p16 = J("p16_registered.json")
for m in MODELS:
    best = min(((p_one(*v["H28a_lk_minus_sf"], 0.99), L, v["H28a_lk_minus_sf"]) for L, v in p16[m]["by_layer"].items()
                if int(L) in p16[m]["window"]), key=lambda t: t[0])
    add("5 over-updates", m, f"P16 H28a interchange carries the partner's address (layer {best[1]})", *best[2], 0.99,
        p=min(1.0, best[0] * len(p16[m]["window"])), src="p16_registered.json")

# 7. Split sources (P17 H29a behaviour, H29b interchange; 95%) and P19 (image only; 97.5% primary, 95% secondary)
p17 = J("p17_registered.json")
p19 = J("p19_registered.json")
for m in MODELS:
    add("6 feature-specific retrieval is available", m, "P17 H29a stated minus other source (text)",
        *p17[m]["S2 grid, labelled text"]["delta"], 0.95, src="p17_registered.json")
    add("6 feature-specific retrieval is available", m, "P17 H29b per-feature address (interchange, text)",
        *p17[m]["interchange"]["E"], 0.95, src="p17_registered.json")
    add("6 feature-specific retrieval is available", m, "P19 per-feature address (image only)",
        *p19[m]["main"]["E"], 1 - p19[m]["alpha"], src="p19_registered.json")

# 8. CLEVR: attributes follow their stated sources (P21 H32a, 95%); scene over-update (P23 H34h)
p21 = J("p21_registered.json")
for m in MODELS:
    add("7 rendered scenes", m, "P21 H32a attributes follow their stated sources", *p21[m]["H32a Delta"], 0.95,
        src="p21_registered.json")
for m in MODELS:
    x = p23[m].get("B_intrusion")
    lv = p23[m]["level"]
    add("7 rendered scenes", m, "P23 H34h scene over-update (partner minus bystander, net of mention)", *x, lv,
        src="p23_registered.json")

# 9. Answer interface (P22 H33a joint-code cost; P24 H35a field reduces over-updates), labelled text
p22 = J("p22_registered.json")
p24 = J("p24_registered.json")
for m in MODELS:
    if f"{m}|L" in p22:
        add("8 answer interface", m, "P22 H33a two fields minus one tile code", *p22[f"{m}|L"]["Delta1"],
            p22[f"{m}|L"]["level"], src="p22_registered.json")
for m in MODELS:
    if f"{m}|L" in p24:
        add("8 answer interface", m, "P24 H35a two-field answer lowers over-updates", *p24[f"{m}|L"]["D"],
            p24[f"{m}|L"]["level"], src="p24_registered.json")

# 10. P25 (amendment 36), when present: the tag test (H36a) and the regression effects (H36c)
for m in MODELS:
    try:
        s = json.load(open(f"{R}/{m}/p25_summary.json"))
    except FileNotFoundError:
        continue
    a = s["H36a"]
    add("4b across layouts (P25)", m, "P25 H36a tag (incongruent pairs)", a["est"], a["lo"], a["hi"], 0.95,
        src="p25_summary.json")
    for k in ("pos", "shape", "role"):
        c = s["H36c"][k]
        add("4b across layouts (P25)", m, f"P25 H36c {k}", c["est"], c["lo"], c["hi"], 0.9875, src="p25_summary.json")


def holm(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    rej = [False] * len(ps)
    adj = [0.0] * len(ps)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    for i in range(len(ps)):
        rej[i] = adj[i] <= alpha
    return rej, adj


def bh(ps, alpha=0.05):
    n = len(ps)
    order = sorted(range(n), key=lambda i: ps[i])
    k = max([r + 1 for r, i in enumerate(order) if ps[i] <= alpha * (r + 1) / n], default=0)
    rej = [False] * n
    for r, i in enumerate(order):
        rej[i] = r < k
    return rej


if __name__ == "__main__":
    ps = [f["p"] for f in FAM]
    rh, adj = holm(ps)
    rb = bh(ps)
    for f, a, b, c in zip(FAM, rh, adj, rb):
        f.update(holm=a, p_holm=b, bh=c)
    lines = [f"Family: {len(FAM)} registered tests behind main-text claims; Holm FWER 0.05 and BH FDR 0.05 (one-sided)."]
    lines.append(f"Nominal passes (registered interval above 0): {sum(f['nominal'] for f in FAM)}; "
                 f"Holm: {sum(rh)}; BH: {sum(rb)}; nominal passes lost under Holm: "
                 f"{sum(f['nominal'] and not f['holm'] for f in FAM)}; Holm passes whose registered rule failed: "
                 f"{sum(f['holm'] and not f['nominal'] for f in FAM)}")
    for f in FAM:
        lines.append(f"{f['claim'][:46]:46s} {f['model']:9s} {f['test'][:70]:70s} {f['est']:+.3f} [{f['lo']:+.3f}, "
                     f"{f['hi']:+.3f}] {int(round(f['level'] * 1000)) / 10:g}%  p={f['p']:.1e}  Holm p={f['p_holm']:.1e} "
                     f"{'PASS' if f['holm'] and f['nominal'] else ('lost' if f['nominal'] else ('(registered rule failed)' if f['holm'] else '-'))}")
    open(f"{R}/familywise.txt", "w").write("\n".join(lines) + "\n")
    json.dump(FAM, open(f"{R}/familywise.json", "w"), indent=1)
    print("\n".join(lines))


def latex_table(path="paper/table_familywise.tex"):
    """Per-claim summary for the appendix (claim group, tests, registered passes, Holm passes, tests not passed)."""
    fam = json.load(open(f"{R}/familywise.json"))
    names = OrderedDict()
    for f in fam:
        names.setdefault(f["claim"], []).append(f)
    label = {"1": "Stale answers belong to traced updates", "2": "The answer is read from the original entry",
             "3": "The question carries an address", "4": "Position, not tag (same layout)",
             "4b": "Across layouts (P25)", "5": "Over-updates", "6": "Feature-specific retrieval",
             "7": "Rendered scenes", "8": "Answer interface"}
    rows = [r"\begin{tabularx}{\textwidth}{@{}l c c c >{\raggedright\arraybackslash}X@{}}", r"\toprule",
            r"Claims & tests & registered passes & Holm passes & not passed \\", r"\midrule"]
    for c, fs in names.items():
        key = c.split()[0]
        def note(t):
            for k, v in (("H12a", "address with images"), ("H34f", "carries the value instead"),
                         ("H34h", "no scene over-update"), ("H35a", "reversed"), ("H36a", "tag (as predicted)"),
                         ("H36c pos", "position"), ("H36c shape", "shape"), ("H36c role", "role")):
                if k in t:
                    return v
            return t
        grp = OrderedDict()
        for f in fs:
            if not f["nominal"]:
                grp.setdefault(note(f["test"]), []).append(f["model"])
        miss = "; ".join(f"{k}: {'all four' if len(v) == 4 else ', '.join(v)}" for k, v in grp.items())
        rows.append(f"{label.get(key, c)} & {len(fs)} & {sum(f['nominal'] for f in fs)} & "
                    f"{sum(f['nominal'] and f['holm'] for f in fs)} & {miss or '--'} \\\\")
    n = len(fam)
    rows += [r"\midrule", f"All & {n} & {sum(f['nominal'] for f in fam)} & "
             f"{sum(f['nominal'] and f['holm'] for f in fam)} & \\\\", r"\bottomrule", r"\end{tabularx}"]
    open(path, "w").write("\n".join(rows) + "\n")


if __name__ == "__main__":
    latex_table()
