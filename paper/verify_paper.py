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
TEX = open("paper/main.tex").read() + open("paper/figs/fig1_teaser.tex").read()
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

# --------------------------------------------------------------------------------------------- text snippets
for s in ["0.33 $[0.29, 0.37]$", "$+0.218$ $[+0.180, +0.260]$", "($+0.288$; 0.36)"]:
    intex(s)

print(f"{sum(c[3] for c in checks)} / {len(checks)} numeric checks pass")
for f in fails:
    print("FAIL", f)
