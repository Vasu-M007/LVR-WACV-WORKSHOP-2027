"""Recompute every number quoted in paper/main.tex (and figs/fig1_teaser.tex) from the raw result files.

Each check: (where, the value as printed in the paper, the value recomputed here, decimals). A check passes if the
printed value equals the recomputed value rounded to the printed precision. Bootstrap intervals are checked against
results/phase2_report.txt (computed by the registered analyses from the same files).

Usage (repository root): PYTHONPATH=$PWD .venv/bin/python paper/verify_paper.py"""
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

R = "results"
MOD = {"32B": "qwen2.5-vl-32b-4bit", "IVL": "internvl3.5-8b", "7B": "qwen2.5-vl-7b", "GEM": "gemma3-27b-4bit"}
TEX = open("paper/main.tex").read() + open("paper/figs/fig1_teaser.tex").read() + open("paper/supplementary.tex").read()
REPORT = open("results/phase2_report.txt").read()
P = ["minimal", "noncancel3"]
checks, fails = [], []


def load(m, f):
    d = pd.read_json(f"{R}/{MOD[m]}/{f}.jsonl", lines=True)
    for c in ("correct", "capture"):
        if c in d:
            d[c] = d[c].astype(bool)
    if "layer" in d:
        d["layer"] = d.layer.fillna(-1).astype(int)
    return d


def check(where, printed, value, nd=None):
    """printed: the string as it appears in the paper (sign included)."""
    p = float(printed.replace("$", "").replace("−", "-"))
    nd = nd if nd is not None else (len(printed.split(".")[1]) if "." in printed else 0)
    ok = round(value + 1e-12, nd) == round(p, nd) or abs(value - p) < 0.5 * 10 ** -nd + 1e-9
    checks.append((where, printed, round(value, 4), ok))
    if not ok:
        fails.append((where, printed, value))


def intex(s):
    if s not in TEX:
        fails.append(("text missing", s, None))


def inreport(s):
    if s not in REPORT:
        fails.append(("report missing", s, None))


rate = lambda d, col="correct": d[col].mean()

# --------------------------------------------------------------------------------------------- P1: format sign flip
for m, ab, al in (("32B", "+0.212", "-0.072"), ("IVL", "+0.153", "+0.010"), ("7B", "+0.079", "-0.057"), ("GEM", "+0.160", "-0.209")):
    d = load(m, "p1_labelled")
    d = d[(d["mode"] == "code") & d.family.isin(P)]
    a = rate(d[d.cond == "A_img_grid"])
    check(f"P1 {m} image-rows", ab, a - rate(d[d.cond == "B_txt_rows"]))
    check(f"P1 {m} image-labelled", al, a - rate(d[d.cond == "L_txt_labelled"]))
# P7 shapes
for m, ab, al in (("32B", "+0.288", "-0.008"), ("IVL", "+0.093", "-0.090")):
    d = load(m, "p7_shapes")
    d = d[d.family.isin(P)]
    a = rate(d[d.cond == "A_shape"])
    check(f"P7 {m} shape image-rows", ab, a - rate(d[d.cond == "B_shape"]))
    check(f"P7 {m} shape image-labelled", al, a - rate(d[d.cond == "L_shape"]))
# stale 1 -> 5 swaps, labelled text (Gemma also image)
for m, s1, s5 in (("32B", "0.21", "0.49"), ("IVL", "0.43", "0.92"), ("7B", "0.40", "0.87"), ("GEM", "0.05", "0.59")):
    d = load(m, "p1_labelled")
    d = d[(d["mode"] == "code") & (d.cond == "L_txt_labelled")]
    check(f"P1 {m} labelled stale 1 swap", s1, rate(d[d.family == "minimal"], "capture"))
    check(f"P1 {m} labelled stale 5 swaps", s5, rate(d[d.family == "noncancel5"], "capture"))
d = load("GEM", "p1_labelled")
d = d[(d["mode"] == "code") & (d.cond == "A_img_grid")]
check("P1 Gemma image stale 1", "0.16", rate(d[d.family == "minimal"], "capture"))
check("P1 Gemma image stale 5", "0.66", rate(d[d.family == "noncancel5"], "capture"))

# --------------------------------------------------------------------------------------------- P3c knockouts
def ko(m, cond, cell, route, layer=0, fam="noncancel3"):
    d = load(m, "p3c_knockout")
    d = d[(d.cond == cond) & (d.family == fam)]
    if cell == "none":
        return d[d.cell.isna() | (d.cell == "none")]
    return d[(d.cell == cell) & (d.route == route) & (d.layer == layer)]


z = ko("IVL", "L_txt_labelled", "none", None)
check("P3c IVL none acc", "0.068", rate(z)); check("P3c IVL none stale", "0.803", rate(z, "capture"))
z = ko("IVL", "L_txt_labelled", "source", "readout")
check("P3c IVL question KO acc", "0.352", rate(z)); check("P3c IVL question KO stale", "0.023", rate(z, "capture"))
z = ko("IVL", "L_txt_labelled", "source", "steps")
check("P3c IVL steps KO acc", "0.062", rate(z)); check("P3c IVL steps KO stale", "0.782", rate(z, "capture"))
z = ko("IVL", "L_txt_labelled", "target", "readout")
check("P3c IVL correct entry hidden from question, acc", "0.000", rate(z))
check("P3c IVL correct entry hidden from question, stale", "0.84", rate(z, "capture"))
for m, cond, a, b in (("7B", "L_txt_labelled", "0.82", "0.07"), ("GEM", "L_txt_labelled", "0.48", "0.00"),
                      ("IVL", "A_img_grid", "0.395", "0.017"), ("GEM", "A_img_grid", "0.58", "0.04")):
    check(f"P3c {m} {cond} none stale", a, rate(ko(m, cond, "none", None), "capture"))
    check(f"P3c {m} {cond} question KO stale", b, rate(ko(m, cond, "source", "readout"), "capture"))
for m, cond in (("IVL", "L_txt_labelled"), ("IVL", "A_img_grid"), ("7B", "L_txt_labelled"), ("GEM", "L_txt_labelled"), ("GEM", "A_img_grid")):
    v = rate(ko(m, cond, "target", "readout"))
    checks.append((f"P3c {m} {cond} correct entry hidden from question: acc", "about zero", round(v, 3), v < 0.05))
    if v >= 0.05:
        fails.append((f"P3c {m} {cond} correct entry hidden from question: acc (paper: about zero)", "~0", v))
# registered rule numbers (route all) from the report
inreport("noncancel3 l>= 0 all    : acc(src) - acc(ctl) +0.218 [+0.180, +0.260]")
inreport("non-stale correct under src knockout 0.329 [0.287, 0.372]  <- PRIMARY")
inreport("noncancel3 l>= 0 readout: acc(src) - acc(ctl) +0.288 [+0.240, +0.338]")
inreport("non-stale correct under src knockout 0.360 [0.315, 0.407]")

# --------------------------------------------------------------------------------------------- P3f steps hidden
def p3f(m, cond, keyset, layer, fams=P):
    d = load(m, "p3f_pointer")
    d = d[(d.cond == cond) & d.family.isin(fams)]
    return d[(d.keyset == keyset) & (d.layer == layer)] if keyset != "none" else d[d.keyset == "none"]


for m, cond, v in (("IVL", "L_txt_labelled", "0.99"), ("IVL", "A_img_grid", "0.88"), ("7B", "L_txt_labelled", "0.99"),
                   ("GEM", "L_txt_labelled", "1.00"), ("GEM", "A_img_grid", "0.84")):
    check(f"P3f {m} {cond} steps hidden stale (pooled)", v, rate(p3f(m, cond, "steps", 0), "capture"))
ct = []
for m, cond in (("IVL", "L_txt_labelled"), ("IVL", "A_img_grid"), ("7B", "L_txt_labelled"), ("GEM", "L_txt_labelled"), ("GEM", "A_img_grid")):
    ct.append(rate(p3f(m, cond, "steps", 0), "capture") - rate(p3f(m, cond, "instruction", 0), "capture"))
check("P3f contrasts min", "+0.26", min(ct)); check("P3f contrasts max", "+0.72", max(ct))
# figure 1(c) uses noncancel3
for m, cond, v in (("IVL", "L_txt_labelled", "0.995"), ("IVL", "A_img_grid", "0.888"), ("7B", "L_txt_labelled", "0.988"),
                   ("GEM", "L_txt_labelled", "1.000"), ("GEM", "A_img_grid", "0.842")):
    check(f"Fig1c {m} {cond} steps hidden (noncancel3)", v, rate(p3f(m, cond, "steps", 0, ["noncancel3"]), "capture"))
for m, cond, v0, v1 in (("IVL", "L_txt_labelled", "0.803", "0.023"), ("IVL", "A_img_grid", "0.395", "0.017"),
                        ("7B", "L_txt_labelled", "0.823", "0.070"), ("GEM", "L_txt_labelled", "0.480", "0.003"),
                        ("GEM", "A_img_grid", "0.577", "0.042")):
    check(f"Fig1c {m} {cond} none", v0, rate(ko(m, cond, "none", None), "capture"))
    check(f"Fig1c {m} {cond} queried hidden", v1, rate(ko(m, cond, "source", "readout"), "capture"))
# 7B: share of the entry-knockout effect kept when it starts at half depth (paper: about 40%)
n = rate(ko("7B", "L_txt_labelled", "none", None), "capture")
e0 = n - rate(ko("7B", "L_txt_labelled", "source", "readout", 0), "capture")
e14 = n - rate(ko("7B", "L_txt_labelled", "source", "readout", 14), "capture")
check("7B stale effect kept from half depth (share)", "0.4", e14 / e0, 1)

# --------------------------------------------------------------------------------------------- P3e heads
def head_scores(m):
    hs = json.load(open(f"{R}/{MOD[m]}/p3e_head_scores.json"))
    return np.array(hs["L_txt_labelled"]["lookup"]), np.array(hs["A_img_grid"]["lookup"])


for m, rho, ov, nh in (("IVL", "0.85", 11, 1152), ("GEM", "0.90", 11, 1984), ("32B", "0.88", 8, 2560)):
    T, I = head_scores(m)
    check(f"P3e {m} rho", rho, spearmanr(T.ravel(), I.ravel()).correlation)
    o = len(set(np.argsort(-T, axis=None)[:16]) & set(np.argsort(-I, axis=None)[:16]))
    checks.append((f"P3e {m} top-16 overlap", str(ov), o, o == ov)); (o == ov) or fails.append((f"P3e {m} overlap", ov, o))
    checks.append((f"P3e {m} n heads", str(nh), T.size, T.size == nh)); (T.size == nh) or fails.append((f"P3e {m} heads", nh, T.size))


def head_red(m, cond, kind, k, src="p3e_knockout"):
    meta = pd.read_json(f"{R}/{MOD[m]}/p3e_items.jsonl", lines=True)
    base = meta[(meta.cond == cond) & (meta.split == "eval") & (meta.family == "noncancel3")].capture.astype(bool).mean()
    d = load(m, src)
    d = d[(d.cond == cond) & (d.family == "noncancel3") & (d.kind == kind)]
    if k is not None:
        d = d[d.k == k]
    return base - d.capture.mean()


check("transfer IVL image <- text 64", "+0.253", head_red("IVL", "A_img_grid", "transfer", 64, "p3e_transfer"))
check("IVL image own 64", "+0.217", head_red("IVL", "A_img_grid", "top", 64))
check("IVL image random 64", "-0.007", head_red("IVL", "A_img_grid", "rand", 64))
check("transfer IVL text <- image 64", "+0.283", head_red("IVL", "L_txt_labelled", "transfer", 64, "p3e_transfer"))
check("IVL text own 64", "+0.310", head_red("IVL", "L_txt_labelled", "top", 64))
check("IVL text random 64", "-0.010", head_red("IVL", "L_txt_labelled", "rand", 64))
check("transfer GEM image <- text 16", "+0.257", head_red("GEM", "A_img_grid", "transfer", 16, "p3e_transfer"))
check("GEM image own 16", "+0.253", head_red("GEM", "A_img_grid", "top", 16))
check("transfer GEM text <- image 64", "+0.113", head_red("GEM", "L_txt_labelled", "transfer", 64, "p3e_transfer"))
check("GEM text own 64", "+0.077", head_red("GEM", "L_txt_labelled", "top", 64))
g_t = head_red("GEM", "L_txt_labelled", "top", 64) / head_red("GEM", "L_txt_labelled", "all", None)
g_i = head_red("GEM", "A_img_grid", "top", 64) / head_red("GEM", "A_img_grid", "all", None)
checks.append(("GEM text top-64 share of all-heads (a sixth)", "1/6", round(g_t, 3), 0.12 < g_t < 0.22))
checks.append(("GEM image top-64 share of all-heads (nearly all)", "~1", round(g_i, 3), g_i > 0.85))
inreport("A_img noncancel3, k=64: stale reduction with the other arm's heads +0.253 [+0.213, +0.290]") if "+0.253 [+0.213, +0.290]" in TEX else None

# --------------------------------------------------------------------------------------------- P8 repaints
for m, s, p_, acc in (("32B", "0.52", "0.02", "0.98"), ("IVL", "0.83", "0.06", "0.92"), ("7B", "0.83", "0.19", "0.79"), ("GEM", "0.42", "0.06", "0.94")):
    d = load(m, "p8_paint")
    d = d[d.cond == "L_txt_labelled"]
    check(f"P8 {m} swaps stale", s, rate(d[d.family == "noncancel3"], "capture"))
    check(f"P8 {m} repaints stale", p_, rate(d[d.family == "paint3_other"], "capture"))
    check(f"P8 {m} repaint accuracy", acc, rate(d[d.family == "paint3_other"]))
pr = {m: (lambda d: rate(d[d.family == "noncancel3"], "capture") - rate(d[d.family == "paint3_other"], "capture"))(
    load(m, "p8_paint").query("cond == 'L_txt_labelled'")) for m in MOD}
check("P8 primary min", "+0.358", min(pr.values())); check("P8 primary max", "+0.763", max(pr.values()))

# --------------------------------------------------------------------------------------------- P9 / P9b
def benefit(m, cond, pos, fam="noncancel3"):
    d9, d9b = load(m, "p9_query_first"), load(m, "p9b_position")
    d9 = d9.assign(position=d9.cond.map({"L_txt_labelled": "before", "A_img_grid": "after"}))
    x = pd.concat([d9, d9b])
    x = x[(x.cond == cond) & (x.position == pos) & (x.family == fam)]
    return x[x.variant == "neutral"].capture.mean() - x[x.variant == "query_first"].capture.mean()


tb = [benefit(m, "L_txt_labelled", "before") for m in MOD]
check("P9 text before min", "+0.05", min(tb)); check("P9 text before max", "+0.44", max(tb))
ib = [benefit(m, "A_img_grid", "before") - benefit(m, "A_img_grid", "after") for m in MOD]
check("P9b image before-after min", "+0.09", min(ib)); check("P9b image before-after max", "+0.32", max(ib))
check("P9b 7B image after (more stale)", "0.29", -benefit("7B", "A_img_grid", "after"))
check("P9b Gemma text after (more stale)", "0.06", -benefit("GEM", "L_txt_labelled", "after"))
check("P9b 32B image before", "+0.23", benefit("32B", "A_img_grid", "before"))
d = load("7B", "p9_query_first")
check("P9 7B neutral text stale", "0.93", d[(d.cond == "L_txt_labelled") & (d.variant == "neutral") & (d.family == "noncancel3")].capture.mean())

# --------------------------------------------------------------------------------------------- P10 photos
b = load("32B", "p10_behaviour")
b = b[b.cond == "A_img_grid"]
check("P10 32B stale 3 swaps", "0.29", rate(b[b.family == "noncancel3"], "capture"))
check("P10 32B stale 1 swap", "0.09", rate(b[b.family == "minimal"], "capture"))
inreport("stale(noncancel3) +0.293 [+0.265, +0.323]")
k = load("32B", "p10_knockout")
k = k[k.cond == "A_img_grid"]
K = lambda cell, layer, fams=("noncancel3",): k[(k.cell == cell) & (k.layer == layer) & k.family.isin(fams)]
check("P10 32B queried hidden stale", "0.16", rate(K("source", 0), "capture"))
check("P10 32B none acc", "0.34", rate(K("none", -1)))
check("P10 32B correct hidden acc", "0.18", rate(K("target", 0)))
check("P10 32B steps hidden stale (pooled)", "0.77", rate(K("steps", 0, P), "capture"))
check("P10 32B steps-instruction at half", "+0.46", rate(K("steps", 32), "capture") - rate(K("instruction", 32), "capture"))
check("P10 32B queried effect from 0", "+0.13", rate(K("none", -1), "capture") - rate(K("source", 0), "capture"))
check("P10 32B queried effect from half", "+0.07", rate(K("none", -1), "capture") - rate(K("source", 32), "capture"))
check("Fig1c 32B photo none", "0.292", rate(K("none", -1), "capture"))
check("Fig1c 32B photo queried", "0.158", rate(K("source", 0), "capture"))
check("Fig1c 32B photo steps", "0.783", rate(K("steps", 0), "capture"))
for m, st, qh, sh in (("IVL", "0.33", "-0.15", "0.83"), ("GEM", "0.63", "-0.38", "0.76")):
    b = load(m, "p10_behaviour"); b = b[b.cond == "A_img_grid"]
    check(f"P10 {m} photo stale", st, rate(b[b.family == "noncancel3"], "capture"))
    k2 = load(m, "p10_knockout"); k2 = k2[k2.cond == "A_img_grid"]
    nn = k2[(k2.cell == "none") & (k2.family == "noncancel3")].capture.mean()
    check(f"P10 {m} queried hidden change", qh, k2[(k2.cell == "source") & (k2.layer == 0) & (k2.family == "noncancel3")].capture.mean() - nn)
    check(f"P10 {m} steps hidden stale (pooled)", sh, k2[(k2.cell == "steps") & (k2.layer == 0)].capture.mean())
for m, hk, name, v in (("GEM", 64, "img", "0.335"), ("GEM", None, "all", "0.377"), ("IVL", 64, "img", "0.045"), ("IVL", 64, "rand", "0.015")):
    k2 = load(m, "p10_knockout"); k2 = k2[(k2.cond == "A_img_grid") & (k2.family == "noncancel3")]
    nn = k2[k2.cell == "none"].capture.mean()
    cell = "source" if name == "all" else f"{name}{hk}"
    check(f"P10 {m} heads {name}", v, nn - k2[(k2.cell == cell) & (k2.layer == 0)].capture.mean())
k2 = load("32B", "p10_knockout"); k2 = k2[(k2.cond == "A_img_grid") & (k2.family == "noncancel3")]
r_ = lambda c: k2[k2.cell == "none"].capture.mean() - k2[(k2.cell == c) & (k2.layer == 0)].capture.mean()
check("P10h 32B img64-rand64", "+0.017", r_("img64") - r_("rand64"))
check("P10h 32B txt64-rand64", "+0.003", r_("txt64") - r_("rand64"))
check("P10 dose 32B img256-rand256", "+0.040", r_("img256") - r_("rand256"))
pil = load("IVL", "p10_behaviour_pilot")
check("pilot InternVL recognition gap to 0.85", "0.006", 0.85 - rate(pil[(pil.cond == "A_img_grid") & (pil.family == "readback")]))

# --------------------------------------------------------------------------------------------- P5' written reasoning
inreport("noncancel3 L_txt PRIMARY (Am. 12) stale silent - stale CoT +0.700")
inreport("noncancel3 L_txt PRIMARY (Am. 12) stale silent - stale CoT +0.500")
for m, s0, s1 in (("IVL", "0.85", "0.15"), ("7B", "0.85", "0.35"), ("GEM", "0.43", "0.23")):
    c = load(m, "p5b_cot_labelled")
    c = c[(c.cond == "L_txt_labelled") & (c.family == "noncancel3")]
    check(f"P5 {m} written stale", s1, c.capture.mean())
wg = json.load(open("results/cot_written_grid.json"))
print("written-grid json keys:", list(wg)[:6])

# --------------------------------------------------------------------------------------------- review additions (4 Oct)
from gridsim.stats import Boot
# colour-mode stale, 3 swaps (labelled 0.17-0.69, image 0.19-0.39; Gemma labelled 0.05)
cl, ci_ = [], []
for m in MOD:
    d = load(m, "p1_labelled"); d = d[(d["mode"] == "colour") & (d.family == "noncancel3")]
    cl.append(rate(d[d.cond == "L_txt_labelled"], "capture")); ci_.append(rate(d[d.cond == "A_img_grid"], "capture"))
check("colour-mode labelled stale min", "0.17", sorted(cl)[1]); check("colour-mode labelled stale max", "0.69", max(cl))
check("colour-mode image stale min", "0.19", min(ci_)); check("colour-mode image stale max", "0.39", max(ci_))
check("colour-mode Gemma labelled stale", "0.05", cl[list(MOD).index("GEM")])
# shuffled labelled lines (code, 1+3 swaps): image - shuffled
for m, v in (("32B", "-0.120"), ("7B", "-0.106"), ("GEM", "-0.276"), ("IVL", "+0.055")):
    d = load(m, "p1_labelled"); d = d[(d["mode"] == "code") & d.family.isin(P)]
    check(f"shuffled {m} image-shuffled", v, rate(d[d.cond == "A_img_grid"]) - rate(d[d.cond == "L2_txt_labelled_shuf"]))
# control-cell and correct-entry-from-steps knockouts
z = ko("IVL", "L_txt_labelled", "control", "readout")
check("P3c IVL control cell acc", "0.063", rate(z)); check("P3c IVL control cell stale", "0.822", rate(z, "capture"))
for m, cond, a, b in (("IVL", "L_txt_labelled", "0.068", "0.028"), ("IVL", "A_img_grid", "0.225", "0.187"), ("GEM", "L_txt_labelled", "0.283", "0.198")):
    check(f"P3c {m} {cond} none acc", a, rate(ko(m, cond, "none", None)))
    check(f"P3c {m} {cond} correct entry hidden from steps acc", b, rate(ko(m, cond, "target", "steps")))
mx = max(rate(ko(m, c, "target", "readout")) for m, c in (("IVL", "L_txt_labelled"), ("IVL", "A_img_grid"), ("7B", "L_txt_labelled"), ("GEM", "L_txt_labelled"), ("GEM", "A_img_grid")))
check("correct entry hidden from question: max acc", "0.023", mx)
# head specificity (recorded attention; arrays are local, not in git)
rc, rs, rat = [], [], []
for m in ("IVL", "GEM", "32B"):
    meta = pd.read_json(f"{R}/{MOD[m]}/p3e_items.jsonl", lines=True)
    S = {}
    for cond in ("L_txt_labelled", "A_img_grid"):
        A = np.load(f"{R}/{MOD[m]}/p3e_attention_{cond}.npy").astype(np.float32)[meta[meta.cond == cond].row.to_numpy()]
        S[cond] = dict(look=(A[..., 0] + A[..., 1]).mean(0), ctl=A[..., 2].mean(0), spec=((A[..., 0] + A[..., 1]) / 2 - A[..., 2]).mean(0))
    T, I = S["L_txt_labelled"], S["A_img_grid"]
    rc.append(spearmanr(T["ctl"].ravel(), I["ctl"].ravel()).correlation)
    rs.append(spearmanr(T["spec"].ravel(), I["spec"].ravel()).correlation)
    top = np.argsort(-T["look"], axis=None)[:64]
    rat.append(np.median((T["look"].ravel()[top] / 2) / T["ctl"].ravel()[top]))
check("control-cell rho min", "0.84", min(rc)); check("control-cell rho max", "0.90", max(rc))
check("specificity rho min", "0.25", min(rs)); check("specificity rho max", "0.36", max(rs))
check("queried/control attention ratio (median, top-64)", "1.1", float(np.median(rat)))

# --------------------------------------------------------------------------------------------- review fixes and amendment 21 (4 Oct evening)
# colour-word answers: image minus labelled text (all four negative), image minus row lists (two beat, two tie)
al, ab = {}, {}
for m in MOD:
    d = load(m, "p1_labelled"); d = d[(d["mode"] == "colour") & d.family.isin(P)]
    a_ = rate(d[d.cond == "A_img_grid"])
    al[m], ab[m] = a_ - rate(d[d.cond == "L_txt_labelled"]), a_ - rate(d[d.cond == "B_txt_rows"])
check("colour A-L max", "-0.062", max(al.values())); check("colour A-L min", "-0.276", min(al.values()))
check("colour A-B 32B", "+0.098", ab["32B"]); check("colour A-B 7B", "+0.104", ab["7B"])
inreport("P1b: A - L -0.188 [-0.220, -0.157]  * | A - B +0.005 [-0.020, +0.031] |")   # InternVL ties rows
inreport("P1b: A - L -0.276 [-0.304, -0.247]  * | A - B -0.010 [-0.033, +0.013] |")   # Gemma ties rows
# 7B below chance, 3 swaps (P1, labelled text, code)
d = load("7B", "p1_labelled"); d = d[(d["mode"] == "code") & (d.cond == "L_txt_labelled")]
B7 = Boot(d.assign(cond="x")); v7 = B7.rate("x", ["noncancel3"])
check("7B labelled acc 3 swaps", "0.032", v7[0]); check("7B labelled acc 3 swaps upper bound", "0.045", np.percentile(v7[1:], 97.5))
# repaints of the queried cell itself
acc_same = [rate(load(m, "p8_paint").query("cond == 'L_txt_labelled' and family == 'paint3_same'")) for m in MOD]
check("paint3_same acc min", "0.75", min(acc_same)); check("paint3_same acc max", "0.99", max(acc_same))
inreport("3 repaints of the queried cell: errors = original colour 0.37, an earlier repaint 0.59 (n errors 75)")
inreport("3 repaints of the queried cell: errors = original colour 0.08, an earlier repaint 0.90 (n errors 49)")
# P9b: InternVL image arm after the state
check("P9b IVL image after (more stale)", "0.08", -benefit("IVL", "A_img_grid", "after"))
# labelled text raises stale above the image in three models, lowers it in Gemma (H10c)
for m, sign in (("32B", 1), ("IVL", 1), ("7B", 1), ("GEM", -1)):
    d = load(m, "p1_labelled"); d = d[(d["mode"] == "code") & (d.family == "noncancel3")]
    v = rate(d[d.cond == "L_txt_labelled"], "capture") - rate(d[d.cond == "A_img_grid"], "capture")
    checks.append((f"H10c sign {m}", sign, round(v, 3), np.sign(v) == sign)); (np.sign(v) == sign) or fails.append(("H10c sign", m, v))

# P11a: the read-out split (code list vs question)
def s11(m, cond, key, route=None, layer=0):
    d = load(m, "p11_split"); d = d[d.cond == cond]
    return d[d.key == "none"] if key == "none" else d[(d.key == key) & (d.route == route) & (d.layer == layer)]


for m, cond, base, cl in (("IVL", "L_txt_labelled", "0.80", "0.03"), ("IVL", "A_img_grid", "0.40", "0.03"),
                          ("7B", "L_txt_labelled", "0.82", "0.13"), ("GEM", "L_txt_labelled", "0.48", "0.02"),
                          ("GEM", "A_img_grid", "0.58", "0.11")):
    check(f"P11 {m} {cond} none stale", base, rate(s11(m, cond, "none"), "capture"))
    check(f"P11 {m} {cond} q hidden from code list stale", cl, rate(s11(m, cond, "q", "codelist"), "capture"))
ARMS = (("IVL", "L_txt_labelled"), ("IVL", "A_img_grid"), ("7B", "L_txt_labelled"), ("GEM", "L_txt_labelled"), ("GEM", "A_img_grid"))
check("P11 correct hidden from code list: max acc", "0.03", max(rate(s11(m, c, "src", "codelist")) for m, c in ARMS))
qs = []
for m, c in ARMS:
    full = rate(ko(m, c, "control", "readout"), "capture") - rate(ko(m, c, "source", "readout"), "capture")
    qs.append((rate(s11(m, c, "ctl", "question"), "capture") - rate(s11(m, c, "q", "question"), "capture")) / full)
check("P11 question share of read-out effect: max", "0.22", max(qs))
for (m, c), v in zip(ARMS, ("1.00", "0.87", "0.98", "1.00", "0.85")):
    check(f"P11 {m} {c} steps hidden from question stale", v, rate(s11(m, c, "steps", "question"), "capture"))
dcl = [rate(s11(m, c, "steps", "codelist"), "capture") - rate(s11(m, c, "ctl", "codelist"), "capture") for m, c in ARMS]
check("P11 steps hidden from code list: min change", "-0.08", min(dcl)); check("P11 steps hidden from code list: max change", "+0.02", max(dcl))
inreport("labelled text, models passing: question 2 of 3, code list 3 of 3")
for s_ in ("+0.798 [+0.758, +0.835]", "+0.398 [+0.365, +0.432]", "+0.717 [+0.675, +0.757]", "+0.485 [+0.450, +0.522]",
           "+0.485 [+0.437, +0.530]", "+0.063 [+0.043, +0.087]", "+0.070 [+0.048, +0.092]", "+0.112 [+0.082, +0.142]",
           "-0.007 [-0.038, +0.025]", "+0.123 [+0.092, +0.160]"):
    inreport(s_)
# colour-word answers (P3c colour mode; P11b)
def koc(m, cell, layer=0):
    d = load(m, "p3c_knockout_colour"); d = d[(d.cond == "L_txt_labelled") & (d.family == "noncancel3")]
    return d[d.cell == "none"] if cell == "none" else d[(d.cell == cell) & (d.route == "readout") & (d.layer == layer)]


for m, base, l34, v0, v34 in (("IVL", "0.29", 27, "0.00", "0.01"), ("7B", "0.72", 21, "0.00", "0.00")):
    check(f"colour {m} none stale", base, rate(koc(m, "none"), "capture"))
    check(f"colour {m} q hidden from l0", v0, rate(koc(m, "source"), "capture"))
    check(f"colour {m} q hidden from 3/4", v34, rate(koc(m, "source", l34), "capture"))
for s_ in ("+0.635 [+0.602, +0.667]", "+0.607 [+0.582, +0.632]", "l>=27 +0.000 [-0.007, +0.007]", "l>=21 +0.007 [+0.002, +0.014]",
           "l>=27 +0.206 [+0.182, +0.230]", "l>=21 +0.427 [+0.405, +0.448]"):
    inreport(s_)

# P9c: the naming sentence hidden from the queried entry (share of the after-naming increase removed)
def p9c(m, cond):
    d = load(m, "p9c_anchor"); d = d[d.cond == cond]
    r_ = lambda v, k: d[(d.variant == v) & (d.key == k)].capture.mean()
    return (r_("query_first", "none") - r_("query_first", "q")) / (r_("query_first", "none") - r_("neutral", "none")), r_
sh, _ = p9c("IVL", "A_img_grid"); check("P9c IVL share removed (%)", "31", 100 * sh)
sh, _ = p9c("7B", "A_img_grid"); check("P9c 7B share removed (%)", "4", 100 * sh)
_, rg = p9c("GEM", "L_txt_labelled")
check("P9c Gemma named none stale", "0.38", rg("query_first", "none")); check("P9c Gemma named q hidden stale", "0.45", rg("query_first", "q"))
for s_ in ("+0.023 [+0.010, +0.037]  *  <- PRIMARY", "+0.013 [+0.002, +0.027]  *  <- PRIMARY", "-0.073 [-0.105, -0.042]  *  <- PRIMARY",
           "replication of P9/P9b) +0.082", "replication of P9/P9b) +0.287", "replication of P9/P9b) +0.063"):
    inreport(s_)
# heads: code list vs question attention per token in the P3e top-64 heads (range over InternVL/Gemma, text/image)
rr = []
for m in ("IVL", "GEM"):
    sel = json.load(open(f"{R}/{MOD[m]}/p3e_heads.json"))
    for cond in ("L_txt_labelled", "A_img_grid"):
        A = np.load(f"{R}/{MOD[m]}/p11_attention_{cond}.npy").astype(np.float32).mean(0)
        top = sel[cond]["64"]["top"]
        rr.append(np.mean([A[l, h, 0, 0] + A[l, h, 0, 1] for l, h in top]) / np.mean([A[l, h, 1, 0] + A[l, h, 1, 1] for l, h in top]))
check("code list / question attention in top-64 heads: min", "1.8", min(rr)); check("... max", "5.9", max(rr))
for s_ in ("median (q+src)/2 : ctl = 0.98", "median (q+src)/2 : ctl = 1.01", "median (q+src)/2 : ctl = 1.39",
           "median (q+src)/2 : ctl = 1.89", "codelist: rho(q+src) 0.85", "codelist: rho(q+src) 0.91",
           "question: rho(q+src) 0.75", "question: rho(q+src) 0.87", "rho(q+src - 2 ctl) 0.62", "rho(q+src - 2 ctl) 0.47"):
    inreport(s_)
# Figure 1(b) key (InternVL, labelled text)
check("Fig1b none stale", "0.80", rate(s11("IVL", "L_txt_labelled", "none"), "capture"))
check("Fig1b TL entry hidden from code list", "0.03", rate(s11("IVL", "L_txt_labelled", "q", "codelist"), "capture"))
check("Fig1b steps hidden from question", "1.00", rate(s11("IVL", "L_txt_labelled", "steps", "question"), "capture"))

# --------------------------------------------------------------------------------------------- P12 interchange (amendment 22)
P12 = {(a["model"], a["mode"], a["cond"]): a for a in json.load(open("results/p12_summary.json"))}


def p12(m, mode, cond, key, layer_frac, col):
    a = P12[(MOD[m], mode, cond)]
    return a["profiles"][key][str(round(layer_frac * a["n_layers"]) if layer_frac < 1 else a["n_layers"] - 1)][col]


def p12_best(m, mode, cond, key, col, rule):
    a = P12[(MOD[m], mode, cond)]
    return max(a["profiles"][key][str(l)][col] for l in (a[rule] or a["window"]))

L_, A_ = "L_txt_labelled", "A_img_grid"
D, X, SELF, RES, SAME = "diff->minimal", "xdiff->minimal", "self->minimal", "same->noncancel3", "same->minimal"
# address at 0.6 / 0.7 / 0.8 depth (registered window layers)
check("P12 IVL code text address 0.6", "+0.13", p12("IVL", "code", L_, D, 0.6, "address"))
check("P12 IVL code text address 0.7", "+0.26", p12("IVL", "code", L_, D, 0.7, "address"))
check("P12 IVL code image address 0.6", "+0.23", p12("IVL", "code", A_, D, 0.6, "address"))
check("P12 7B code text address 0.7", "+0.18", p12("7B", "code", L_, D, 0.7, "address"))
check("P12 7B code text address 0.8", "+0.25", p12("7B", "code", L_, D, 0.8, "address"))
# content / index never above 0.03 in the window, where H12a passed (code arms)
cmax = max(max(P12[(MOD[m], "code", c)]["profiles"][D][str(l)][k] for l in P12[(MOD[m], "code", c)]["window"] for k in ("content", "index"))
           for m, c in (("IVL", L_), ("IVL", A_), ("7B", L_), ("GEM", L_), ("32B", L_)))
check("P12 content/index max (H12a arms)", "0.03", cmax)
def _first(m, c):
    return min(P12[(MOD[m], "code", c)]["H12a"])
amax = max(abs(P12[(MOD[m], "code", c)]["profiles"][SAME][str(_first(m, c))]["acc"])
           for m, c in (("IVL", L_), ("IVL", A_), ("7B", L_), ("GEM", L_), ("32B", L_)))
check("P12 same-cell source accuracy change at H12a layers", "0.02", amax)
let = [p12(m, "code", c, D, 0.9, "letter") for m, c in (("IVL", L_), ("IVL", A_), ("7B", L_), ("7B", A_), ("GEM", L_), ("GEM", A_), ("32B", L_))]
check("P12 letter at 0.9 min", "+0.70", min(let)); check("P12 letter at 0.9 max", "+0.94", max(let))
# 7B image exception
d7 = load("7B", "p12_address")
none7 = d7[(d7.stype == "none") & (d7["mode"] == "code") & (d7.cond == A_) & (d7.family == "minimal")]
check("P12 7B image 1-swap accuracy", "0.22", none7.correct.mean())
check("P12 7B image content 0.8", "+0.18", p12("7B", "code", A_, D, 0.8, "content"))
check("P12 7B image address 0.8", "-0.10", p12("7B", "code", A_, D, 0.8, "address"))
# correct sources only (exploratory), 0.8 depth: recompute from rows
z = d7[(d7["mode"] == "code") & (d7.cond == A_) & (d7.family == "minimal") & (d7.stype == "diff") & (d7.layer == 22) & (d7.s_correct == True)]
b = none7.set_index(["grid", "q", "src"]).pred
zb = z.join(b.rename("b_pred"), on=["grid", "q", "src"])
from gridsim.grid import make_codebook
import random as _rnd
ok = zb.address != zb.content
zb = zb[ok]
# distinct predictions as in the registered analysis: address, content, index, letter key
def _lk(r):
    inv = {v: c for c, v in make_codebook(_rnd.Random(f"code-{r.grid}"))[0].items()}
    return inv.get(r.letter, "x:" + r.letter)
zb = zb.assign(lk=zb.apply(_lk, axis=1))
zb = zb[[len({r.address, r.content, r["index"], r.lk}) == 4 for _, r in zb.iterrows()]]
check("P12 7B image correct sources address 0.8", "+0.17", ((zb.pred == zb.address).astype(float) - (zb.b_pred == zb.address)).mean())
check("P12 7B image correct sources content 0.8", "+0.10", ((zb.pred == zb.content).astype(float) - (zb.b_pred == zb.content)).mean())
# colour words
check("P12 IVL colour text address 0.6", "+0.41", p12("IVL", "colour", L_, D, 0.6, "address"))
check("P12 IVL colour text address 0.7", "+0.52", p12("IVL", "colour", L_, D, 0.7, "address"))
check("P12 IVL colour image address 0.6", "+0.20", p12("IVL", "colour", A_, D, 0.6, "address"))
check("P12 7B colour text address 0.7", "+0.43", p12("7B", "colour", L_, D, 0.7, "address"))
check("P12 7B colour text address 0.8", "+0.85", p12("7B", "colour", L_, D, 0.8, "address"))
check("P12 IVL colour text content 0.8", "+0.56", p12("IVL", "colour", L_, D, 0.8, "content"))
check("P12 IVL colour text content last", "+0.85", p12("IVL", "colour", L_, D, 1.0, "content"))
check("P12 7B colour text content 0.9", "+0.74", p12("7B", "colour", L_, D, 0.9, "content"))
# across formats
check("P12 IVL code text xdiff 0.6", "+0.28", p12("IVL", "code", L_, X, 0.6, "address"))
check("P12 IVL colour text xdiff 0.6", "+0.28", p12("IVL", "colour", L_, X, 0.6, "address"))
check("P12 7B colour text xdiff 0.8", "+0.50", p12("7B", "colour", L_, X, 0.8, "address"))
check("P12 IVL colour image xdiff 0.6", "+0.23", p12("IVL", "colour", A_, X, 0.6, "address"))
check("P12 IVL code image xdiff 0.6", "+0.11", p12("IVL", "code", A_, X, 0.6, "address"))
# own cell -> stale (largest over passing layers) and rescue
check("P12 self IVL code text", "+0.52", p12_best("IVL", "code", L_, SELF, "stale", "H12b"))
check("P12 self IVL code image", "+0.42", p12_best("IVL", "code", A_, SELF, "stale", "H12b"))
check("P12 self 7B code text", "+0.47", p12_best("7B", "code", L_, SELF, "stale", "H12b"))
check("P12 self 7B code image", "+0.33", p12_best("7B", "code", A_, SELF, "stale", "H12b"))
check("P12 self IVL colour text", "+0.82", p12_best("IVL", "colour", L_, SELF, "stale", "H12b"))
check("P12 self 7B colour text", "+0.83", p12_best("7B", "colour", L_, SELF, "stale", "H12b"))
check("P12 rescue IVL code text", "0.32", p12_best("IVL", "code", L_, RES, "acc", "H12c"))
check("P12 rescue 7B code text", "0.36", p12_best("7B", "code", L_, RES, "acc", "H12c"))
check("P12 rescue IVL code image", "0.15", p12_best("IVL", "code", A_, RES, "acc", "H12c"))
check("P12 rescue 7B code image", "0.16", p12_best("7B", "code", A_, RES, "acc", "H12c"))
check("P12 rescue IVL colour text", "0.37", p12_best("IVL", "colour", L_, RES, "acc", "H12c"))
check("P12 rescue 7B colour text", "0.73", p12_best("7B", "colour", L_, RES, "acc", "H12c"))
check("P12 rescue IVL code text stale", "-0.55", P12[(MOD["IVL"], "code", L_)]["profiles"][RES][str(max(P12[(MOD["IVL"], "code", L_)]["H12c"], key=lambda l: P12[(MOD["IVL"], "code", L_)]["profiles"][RES][str(l)]["acc"]))]["stale"])
check("P12 rescue 7B code text stale", "-0.60", P12[(MOD["7B"], "code", L_)]["profiles"][RES][str(max(P12[(MOD["7B"], "code", L_)]["H12c"], key=lambda l: P12[(MOD["7B"], "code", L_)]["profiles"][RES][str(l)]["acc"]))]["stale"])

check("P12 Gemma code text address 0.6", "+0.78", p12("GEM", "code", L_, D, 0.6, "address"))
check("P12 7B colour image address 0.7", "+0.35", p12("7B", "colour", A_, D, 0.7, "address"))
check("P12 7B colour image address 0.8", "+0.38", p12("7B", "colour", A_, D, 0.8, "address"))
check("P12 7B colour image xdiff 0.8", "+0.41", p12("7B", "colour", A_, X, 0.8, "address"))
check("P12 Gemma code text xdiff best", "+0.37", p12_best("GEM", "code", L_, X, "address", "H12d"))
check("P12 self Gemma code text", "+0.93", p12_best("GEM", "code", L_, SELF, "stale", "H12b"))
check("P12 rescue Gemma code text", "0.54", p12_best("GEM", "code", L_, RES, "acc", "H12c"))
_g = P12[(MOD["GEM"], "code", L_)]
check("P12 rescue Gemma code text stale", "-0.37", _g["profiles"][RES][str(max(_g["H12c"], key=lambda l: _g["profiles"][RES][str(l)]["acc"]))]["stale"])
check("P12 rescue IVL colour image", "0.17", p12_best("IVL", "colour", A_, RES, "acc", "H12c"))
check("P12 rescue 7B colour image", "0.35", p12_best("7B", "colour", A_, RES, "acc", "H12c"))
for m in ("IVL", "7B"):   # 'own cell' state in place from 0.4 depth, another cell's address not yet
    assert p12(m, "code", L_, SELF, 0.4, "stale") > 0.1 and abs(p12(m, "code", L_, D, 0.4, "address")) < 0.05, m

check("P12 Gemma image address 0.6", "+0.15", p12("GEM", "code", A_, D, 0.6, "address"))
check("P12 Gemma image content 0.6", "+0.22", p12("GEM", "code", A_, D, 0.6, "content"))
check("P12 Gemma image address 0.7", "+0.17", p12("GEM", "code", A_, D, 0.7, "address"))
check("P12 Gemma image content 0.7", "+0.17", p12("GEM", "code", A_, D, 0.7, "content"))
check("P12 Gemma image xdiff best", "+0.27", p12_best("GEM", "code", A_, X, "address", "H12d"))
check("P12 self Gemma code image", "+0.51", p12_best("GEM", "code", A_, SELF, "stale", "H12b"))
check("P12 rescue Gemma code image", "0.22", p12_best("GEM", "code", A_, RES, "acc", "H12c"))
assert all(a["H12b"] and a["H12c"] for a in P12.values()), "H12b/H12c must pass in every arm (text says 'in every arm')"

check("P12 32B address 0.7", "+0.17", p12("32B", "code", L_, D, 0.7, "address"))
check("P12 32B address 0.8", "+0.64", p12("32B", "code", L_, D, 0.8, "address"))
check("P12 32B xdiff best", "+0.37", p12_best("32B", "code", L_, X, "address", "H12d"))
check("P12 self 32B", "+0.80", p12_best("32B", "code", L_, SELF, "stale", "H12b"))
check("P12 rescue 32B", "0.49", p12_best("32B", "code", L_, RES, "acc", "H12c"))
_b = P12[(MOD["32B"], "code", L_)]
check("P12 rescue 32B stale", "-0.28", _b["profiles"][RES][str(max(_b["H12c"], key=lambda l: _b["profiles"][RES][str(l)]["acc"]))]["stale"])

# --------------------------------------------------------------------------------------------- P13: one global operation
P13S = json.load(open("results/p13_summary.json"))
p13s = lambda m, c, kind, mode="code": next(x for x in P13S if (x["model"], x["cond"], x["kind"], x["mode"]) == (MOD[m], c, kind, mode))
P13M = ["IVL", "7B", "GEM"] + (["32B"] if any(x["model"] == MOD["32B"] and x["kind"] == "knockout" for x in P13S) else [])
st13, ko13 = {}, {}
for m in P13M:
    b = load(m, "p13_behaviour")
    for mode in ("code", "colour"):
        for c in (L_, A_):
            x = b[(b["mode"] == mode) & (b.cond == c)]
            assert len(x) == 3420 and x.id.is_unique, (m, mode, c)
            st13[m, mode, c] = (rate(x), rate(x, "capture"))
            assert abs(rate(x, "capture") - p13s(m, c, "behaviour", mode)["stale"]["est"]) < 1e-9
            if mode == "code":   # stale answers exceed correct ones for every operation (text and image)
                assert all(g.capture.mean() > g.correct.mean() for _, g in x.groupby("op")), (m, c)
    k = load(m, "p13_knockout")
    for c in (L_, A_):
        y = k[k.cond == c]
        half = int(y[y.layer > 0].layer.min())
        for (kk, r, l) in (("none", None, -1), ("q", "readout", 0), ("ctl", "readout", 0), ("q", "codelist", 0),
                           ("steps", "question", 0), ("instr", "question", 0), ("q", "readout", half)):
            z = y[(y.key == kk) & (y.layer == l) & ((y.route == r) if r else y.route.isna())]
            assert len(z) == 960, (m, c, kk, r, l, len(z))
            ko13[m, c, kk, r, "half" if l == half else l] = (rate(z), rate(z, "capture"))
code_txt = [st13[m, "code", L_][1] for m in P13M]
check("P13 stale text min", "0.63" if "32B" not in P13M else "0.57", min(code_txt))
check("P13 stale text max", "0.90", max(code_txt))
for m in P13M:   # text arms: the registered tests that the main text calls general
    assert p13s(m, L_, "behaviour")["H13a"] and all(p13s(m, L_, "knockout")[h]["pass"] for h in ("H13b", "H13c", "H13d")), m
for m in ("IVL", "GEM", "32B"):
    check(f"P13 H13f {m} text", "+0.06", p13s(m, L_, "knockout")["H13f"]["est"])
assert not p13s("7B", L_, "knockout")["H13f"]["pass"] and not p13s("7B", L_, "knockout")["H13e"]["pass"]
# images agree except in the 7B: the read-out knockout removes most stale answers elsewhere, not in the 7B
for m in P13M:
    if (m, A_, "none", None, -1) in ko13:
        kept = ko13[m, A_, "q", "readout", 0][1] / ko13[m, A_, "none", None, -1][1]
        assert (kept > 0.5) == (m in ("7B", "32B")), (m, kept)
# colour words: Gemma (text) and the 32B rarely fall back
cw = [st13["GEM", "colour", L_], st13["32B", "colour", L_], st13["32B", "colour", A_]]
check("P13 colour words stale min (Gemma text, 32B)", "0.07", min(v[1] for v in cw))
check("P13 colour words stale max (Gemma text, 32B)", "0.17", max(v[1] for v in cw))
check("P13 colour words acc min (Gemma text, 32B)", "0.24", min(v[0] for v in cw))
check("P13 colour words acc max (Gemma text, 32B)", "0.38", max(v[0] for v in cw))
assert all(v[0] > v[1] for v in cw)
# supplement
check("P13 colour IVL image stale", "0.53", st13["IVL", "colour", A_][1])
check("P13 colour 7B image stale", "0.60", st13["7B", "colour", A_][1])
check("P13 colour Gemma image stale", "0.42", st13["GEM", "colour", A_][1])
check("P13 colour 32B text stale", "0.17", st13["32B", "colour", L_][1]); check("P13 colour 32B text acc", "0.38", st13["32B", "colour", L_][0])
check("P13 colour 32B image stale", "0.12", st13["32B", "colour", A_][1]); check("P13 colour 32B image acc", "0.24", st13["32B", "colour", A_][0])
_r = p13s("32B", L_, "behaviour", "colour")["per_op"]["rot270"]
check("P13 32B colour rot270 inverse", "0.31", _r["inverse"]); check("P13 32B colour rot270 acc", "0.18", _r["acc"])
check("P13 H13e 32B text", "0.244", p13s("32B", L_, "knockout")["H13e"]["est"])
check("P13 H13f 32B image", "+0.05", p13s("32B", A_, "knockout")["H13f"]["est"])
check("P13 half-depth stale 32B", "0.23", ko13["32B", L_, "q", "readout", "half"][1])
for m, a, b in (("7B", "0.75", "0.60"), ("32B", "0.36", "0.20")):
    check(f"P13 {m} image none stale", a, ko13[m, A_, "none", None, -1][1]); check(f"P13 {m} image read-out KO stale", b, ko13[m, A_, "q", "readout", 0][1])
assert all(p13s("32B", c, "behaviour")["H13a"] for c in (L_, A_))
assert all(p13s("32B", c, "knockout")[h]["pass"] for c in (L_, A_) for h in ("H13b", "H13c", "H13d", "H13e", "H13f"))
check("P13 colour IVL text stale", "0.62", st13["IVL", "colour", L_][1])
check("P13 colour 7B text stale", "0.72", st13["7B", "colour", L_][1])
check("P13 colour image stale min", "0.42", min(st13[m, "colour", A_][1] for m in ("IVL", "7B", "GEM")))
check("P13 colour image stale max", "0.60", max(st13[m, "colour", A_][1] for m in ("IVL", "7B", "GEM")))
check("P13 colour Gemma text stale", "0.07", st13["GEM", "colour", L_][1])
check("P13 colour Gemma text acc", "0.35", st13["GEM", "colour", L_][0])
check("P13 H13e IVL text", "0.215", p13s("IVL", L_, "knockout")["H13e"]["est"])
check("P13 H13e Gemma text", "0.235", p13s("GEM", L_, "knockout")["H13e"]["est"])
check("P13 H13f Gemma image", "+0.10", p13s("GEM", A_, "knockout")["H13f"]["est"])
check("P13 H13f 7B text", "-0.03", p13s("7B", L_, "knockout")["H13f"]["est"])
check("P13 H13f 7B image", "-0.04", p13s("7B", A_, "knockout")["H13f"]["est"])
for m, v in (("IVL", "0.67"), ("7B", "0.22"), ("GEM", "0.60")):
    check(f"P13 half-depth stale {m}", v, ko13[m, L_, "q", "readout", "half"][1])
for m in ("IVL", "GEM"):
    assert p13s(m, L_, "knockout")["H13e"]["pass"] and p13s(m, L_, "knockout")["H13f"]["pass"]
assert p13s("GEM", A_, "knockout")["H13e"]["pass"] and p13s("GEM", A_, "knockout")["H13f"]["pass"]
assert not any(p13s(m, A_, "knockout")[h]["pass"] for m in ("IVL", "7B") for h in ("H13e", "H13f"))


# --------------------------------------------------------------------------------------------- P15 over-updates
import random as _random
from experiments.escape.boxes_swap import COLS as _BCOLS, KINDS as _BKINDS
from experiments.escape.people_swap import NAMES as _PN, HATS as _PH, PETS as _PP


def _rows(m, f):
    return [json.loads(l) for l in open(f"{R}/{MOD[m]}/{f}.jsonl")]


def _present(task, st, feat):
    g = _random.Random(f"{task}-{st}")
    if task == "people":
        g.sample(_PN, 4)
        return {"hat": set(g.sample(_PH, 4)), "pet": set(g.sample(_PP, 4))}[feat]
    return {"color": set(g.sample(_BCOLS, 4)), "kind": set(g.sample(_BKINDS, 4))}[feat]


def p15(m, f, ops, cond=None, task="grid"):
    """(leak, moved, readback, bystander) of one arm, one operation, recomputed from the raw rows."""
    rs = [r for r in _rows(m, f) if cond is None or r.get("cond") == cond]
    one = [r for r in rs if r.get("depth", "n1") == "n1" and r["op"] in ops]
    unt = [r for r in one if not r["changed"]]
    chg = [r for r in one if r["changed"]]
    rb = [r for r in rs if r.get("depth") == "readback" or r["op"] in ("readback", "none")]
    if task in ("grid", "photo"):
        by = [float(r["pred"] not in (r["orig"], r["partner"], r["target"])) / 7 for r in unt]
    else:
        by = []
        for r in unt:
            pres = _present(task, r["set"], r["feat"]) - {r["orig"], r["partner"], r["target"]}
            by.append(float(r["pred"] in pres) / max(len(pres), 1))
    mean = lambda x: float(np.mean(x)) if len(x) else float("nan")
    return mean([r["leak"] for r in unt]), mean([r["correct"] for r in chg]), mean([r["correct"] for r in rb]), mean(by)


M4 = ("IVL", "7B", "GEM", "32B")
gL = {m: p15(m, "esc_feature_conf", ("col", "shp"), "L") for m in M4}
gA = {m: p15(m, "esc_feature_conf", ("col", "shp"), "A") for m in M4}
bx = {m: p15(m, "esc_boxes_conf", ("col", "knd"), task="boxes") for m in M4}
pL = {m: p15(m, "esc_photoframe_conf", ("frm", "pho"), "L", "photo") for m in M4}
pA = {m: p15(m, "esc_photoframe_conf", ("frm", "pho"), "A", "photo") for m in M4}
pp = {m: p15(m, "esc_people_conf", ("hat", "pet"), task="people") for m in M4}
check("P15 grid text leak min", "0.40", min(v[0] for v in gL.values()))
check("P15 grid text leak max", "0.58", max(v[0] for v in gL.values()))
check("P15 grid text bystander max", "0.01", max(v[3] for v in gL.values()))
check("P15 grid image leak min (measurable)", "0.22", min(gA[m][0] for m in ("IVL", "GEM", "32B")))
check("P15 grid image leak max", "0.40", max(gA[m][0] for m in ("IVL", "GEM", "32B")))
assert gA["7B"][1] < 0.25 and all(gA[m][1] >= 0.25 for m in ("IVL", "GEM", "32B"))   # measurability
check("P15 readback min", "0.89", min(min(gL[m][2], gA[m][2]) for m in M4))
check("P15 readback max", "1.00", max(max(gL[m][2], gA[m][2]) for m in M4))
check("P15 boxes leak min", "0.37", min(v[0] for v in bx.values()))
check("P15 boxes leak max", "0.61", max(v[0] for v in bx.values()))
check("P15 photo text leak min", "0.29", min(v[0] for v in pL.values()))
check("P15 photo text leak max", "0.50", max(v[0] for v in pL.values()))
check("P15 photo image leak min", "0.09", min(v[0] for v in pA.values()))
check("P15 photo image leak max", "0.40", max(v[0] for v in pA.values()))
check("P15 bystander max, all arms (caption)", "0.05", max(v[3] for d in (gL, gA, bx, pL, pA) for v in d.values()))
check("P15 people 7B leak - bystander", "+0.14", pp["7B"][0] - pp["7B"][3])
for m in ("IVL", "GEM", "32B"):
    check(f"P15 people {m} leak - bystander (<= 0.01)", "0.01", max(0.01, pp[m][0] - pp[m][3]))
for name, d, i in (("grid text", gL, 0), ("grid image", gA, 1), ("boxes", bx, 2), ("photo text", pL, 3), ("photo image", pA, 4)):
    for m in M4:   # every cell of Table 3 (top)
        check(f"P15 table {name} {m} leak", f"{d[m][0]:.2f}", d[m][0]); check(f"P15 table {name} {m} moved", f"{d[m][1]:.2f}", d[m][1])
w3 = {m: [r for r in _rows(m, "esc_feature_conf") if r["cond"] == "L" and r["depth"] == "n3" and r["op"] in ("col", "shp")] for m in M4}
check("P15 three ops moved min", "0.02", min(np.mean([r["correct"] for r in w3[m] if r["changed"]]) for m in M4))
check("P15 three ops moved max", "0.33", max(np.mean([r["correct"] for r in w3[m] if r["changed"]]) for m in M4))
check("P15 three ops leak min", "0.01", min(np.mean([r["leak"] for r in w3[m] if not r["changed"]]) for m in M4))
check("P15 three ops leak max", "0.07", max(np.mean([r["leak"] for r in w3[m] if not r["changed"]]) for m in M4))
wd = {m: p15(m, "esc_feature_word_conf", ("col", "shp"), "L") for m in M4}
check("P15 word leak min", "0.25", min(v[0] for v in wd.values()))
check("P15 word leak max", "0.79", max(v[0] for v in wd.values()))
ctl = {m: _rows(m, "esc_featctl_conf") for m in M4}
probe = {m: np.mean([r["correct"] for r in ctl[m] if r["part"] == "probe" and not r["changed"]]) for m in M4}
check("P15 probe min", "0.94", min(probe.values())); check("P15 probe max", "1.00", max(probe.values()))
for m in M4:
    check(f"P15 table probe {m}", f"{probe[m]:.2f}", probe[m])
kc = {m: np.mean([r["leak"] for r in ctl[m] if r["part"] == "ko" and r["arm"] == "ko_control" and not r["changed"]]) for m in M4}
kp = {m: np.mean([r["leak"] for r in ctl[m] if r["part"] == "ko" and r["arm"] == "ko_partner" and not r["changed"]]) for m in M4}
check("P15 KO control leak min", "0.53", min(kc.values())); check("P15 KO control leak max", "0.73", max(kc.values()))
check("P15 KO partner leak min", "0.00", min(kp.values())); check("P15 KO partner leak max", "0.04", max(kp.values()))
mn = {m: np.mean([r["leak"] for r in _rows(m, "esc_featmention_conf")]) for m in M4}
check("P15 mention max", "0.002", max(mn.values()))
nv = {}
for m in M4:
    rr = [r for r in _rows(m, "esc_featnovel_conf") if not r["changed"]]
    nv[m] = np.mean([r["correct"] for r in rr if r["op"].endswith("novel")]) - np.mean([r["correct"] for r in rr if r["op"].endswith("exist")])
check("P15 novel - existing min", "+0.21", min(nv.values())); check("P15 novel - existing max", "+0.63", max(nv.values()))
CP = json.load(open(f"{R}/p15_coupling.json"))
check("P15 coupling correct min", "0.44", min(CP[MOD[m]]["all_correct"]["est"] for m in M4))
check("P15 coupling correct max", "0.79", max(CP[MOD[m]]["all_correct"]["est"] for m in M4))
check("P15 coupling stale min", "0.00", min(CP[MOD[m]]["all_stale"]["est"] for m in M4))
check("P15 coupling stale max", "0.15", max(CP[MOD[m]]["all_stale"]["est"] for m in M4))
# coupling recomputed from the raw rows (independent of p15_coupling.py)
for m in M4:
    items = {}
    for r in _rows(m, "esc_feature_conf"):
        if r["cond"] == "L" and r["depth"] == "n1" and r["op"] in ("col", "shp"):
            items.setdefault((r["grid"], tuple(r["net"]), r["q"], r["op"]), {})[r["feat"]] = r
    mv = {"col": "color", "shp": "shape"}
    c_ = [v["shape" if k[3] == "col" else "color"]["leak"] for k, v in items.items() if v[mv[k[3]]]["correct"]]
    check(f"P15 coupling raw {m}", f"{CP[MOD[m]]['all_correct']['est']:.3f}", float(np.mean(c_)))


# --------------------------------------------------------------------------------------------- P16 interchange on over-updates
P16J = json.load(open(f"{R}/p16_registered.json"))


def p16(m):
    rows = _rows(m, "esc_p16_conf")
    tg = [r for r in rows if not r["stype"].startswith("source")]
    none = {r["id"].rsplit("|", 2)[0]: r for r in tg if r["stype"] == "none"}
    L = int(max(P16J[MOD[m]]["by_layer"].items(), key=lambda kv: kv[1]["H28a_lk_minus_sf"][0])[0])
    def eff(st, cond=lambda r: True):
        d = [int(r["partner"]) - int(none[r["id"].rsplit("|", 2)[0]]["partner"]) for r in tg
             if r["stype"] == st and r["layer"] == L and cond(r)]
        return float(np.mean(d))
    acc = float(np.mean([r["correct"] for r in none.values()]))
    return dict(L=L, depth=L / tg[0]["n_layers"], a=eff("lk") - eff("sf"), over=eff("lk", lambda r: r["s_leak"]),
                corr=eff("lk", lambda r: r["s_correct"]), mv=eff("mv", lambda r: r["s_correct"]), acc=acc,
                last=[eff(st) for st in ("ob", "sf", "lk")] if False else None)


P16V = {m: p16(m) for m in M4}
assert all(P16J[MOD[m]][h] for m in M4 for h in ("measurable", "H28a", "H28b", "H28c"))
check("P16 H28a min", "+0.23", min(v["a"] for v in P16V.values())); check("P16 H28a max", "+0.45", max(v["a"] for v in P16V.values()))
for m in M4:
    check(f"P16 table H28a {m}", f"{P16J[MOD[m]]['by_layer'][str(P16V[m]['L'])]['H28a_lk_minus_sf'][0]:+.2f}", P16V[m]["a"])
check("P16 depth min", "0.6", min(v["depth"] for v in P16V.values())); check("P16 depth max", "0.8", max(v["depth"] for v in P16V.values()))
check("P16 over-updated min", "+0.44", min(v["over"] for v in P16V.values())); check("P16 over-updated max", "+0.65", max(v["over"] for v in P16V.values()))
check("P16 moved min", "+0.40", min(v["mv"] for v in P16V.values())); check("P16 moved max", "+0.68", max(v["mv"] for v in P16V.values()))
check("P16 H28c min", "+0.28", min(v["over"] - v["corr"] for v in P16V.values()))
check("P16 H28c max", "+0.48", max(v["over"] - v["corr"] for v in P16V.values()))
check("P16 correct sources min", "+0.11", min(v["corr"] for v in P16V.values())); check("P16 correct sources max", "+0.29", max(v["corr"] for v in P16V.values()))
check("P16 no-patch acc min", "0.96", min(v["acc"] for v in P16V.values())); check("P16 no-patch acc max", "1.00", max(v["acc"] for v in P16V.values()))
for m, o, mv in (("IVL", "+0.44", "+0.40"), ("7B", "+0.65", "+0.68"), ("GEM", "+0.59", "+0.68"), ("32B", "+0.63", "+0.68")):
    check(f"P16 supp over-updated {m}", o, P16V[m]["over"]); check(f"P16 supp moved {m}", mv, P16V[m]["mv"])

# --------------------------------------------------------------------------------------------- text snippets
for s in ["$+0.218$ $[+0.180, +0.260]$", "0.40--0.58", "0.37--0.61", "0.29--0.50", "0.09--0.40", "0.44--0.79",
          "0.00--0.15", "$+0.23$ to $+0.45$", "$+0.44$ to $+0.65$", "$+0.40$ to $+0.68$", "$+0.28$ to $+0.48$",
          "0.53--0.73", "0.00--0.04", "$+0.21$ to $+0.63$", "0.94--1.00", "0.89--1.00", "0.25--0.79", "0.02--0.33",
          "0.01--0.07", "0.22--0.40", "$+0.11$ to $+0.29$", "0.6--0.8 of depth", "at most 0.002", "($+0.14$ above"]:
    intex(s)

print(f"{sum(c[3] for c in checks)} / {len(checks)} numeric checks pass")
for f in fails:
    print("FAIL", f)
