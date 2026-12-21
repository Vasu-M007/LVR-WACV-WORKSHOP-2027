"""Check the numbers quoted in paper/main.tex, figs/fig1_teaser.tex and paper/appendix.tex against the results.

Each numeric check: (where, the value as printed in the paper, the value computed here, decimals). It passes if the
printed value equals the computed value rounded to the printed precision. Every check is tagged with its source, and
the totals are printed by source, because they are not equally independent:
  raw      recomputed here from the per-item result rows (results/<model>/*.jsonl)
  summary  read from a saved summary written by an analysis script (results/p12_summary.json, p13_summary.json,
           p16_registered.json, p15_coupling.json, p3e head scores, option_mass.json, pair_sensitivity.json); these
           repeat the analysis's arithmetic rather than recomputing it
  arrays   recomputed from local attention arrays (results/*/*.npy; not in git, so not reproducible from the repository)
  report   a bootstrap interval or rule outcome that must appear verbatim in results/phase2_report.txt (written by the
           registered analyses); intervals are not recomputed here
  text     a string that must appear in the paper sources
Table cells (Tables 1-3 and S-P16) are parsed from the .tex files and compared cell by cell. Bootstrap intervals are
recomputed only where noted. Exit status 1 if any check fails.

Usage (repository root): PYTHONPATH=$PWD .venv/bin/python paper/verify_paper.py"""
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

R = "results"
MOD = {"32B": "qwen2.5-vl-32b-4bit", "IVL": "internvl3.5-8b", "7B": "qwen2.5-vl-7b", "GEM": "gemma3-27b-4bit"}
TEX = (open("paper/main.tex").read() + open("paper/figs/fig1_teaser.tex").read() + open("paper/appendix.tex").read()
       + "".join(open(f).read() for f in sorted(__import__("glob").glob("paper/supp_*.tex"))))   # \input files
REPORT = open("results/phase2_report.txt").read()
P = ["minimal", "noncancel3"]
checks, fails = [], []
_READ = set()   # data sources touched while computing the value of the next check


class _Summary(dict):
    """A saved analysis summary: reading it marks the next check as 'summary'."""
    def __getitem__(self, k):
        _READ.add("summary")
        return dict.__getitem__(self, k)


def summary_json(path):
    _READ.add("summary")
    j = json.load(open(path))
    return _Summary(j) if isinstance(j, dict) else j


def summary_fn(f):
    def g(*a, **k):
        _READ.add("summary")
        return f(*a, **k)
    return g


_np_load = np.load


def _arrays_load(*a, **k):
    _READ.add("arrays")
    return _np_load(*a, **k)


np.load = _arrays_load


def load(m, f):
    d = pd.read_json(f"{R}/{MOD[m]}/{f}.jsonl", lines=True)
    for c in ("correct", "capture"):
        if c in d:
            d[c] = d[c].astype(bool)
    if "layer" in d:
        d["layer"] = d.layer.fillna(-1).astype(int)
    return d


def _src():
    s = "arrays" if "arrays" in _READ else "summary" if "summary" in _READ else "raw"
    _READ.clear()
    return s


def check(where, printed, value, nd=None):
    """printed: the string as it appears in the paper (sign included)."""
    p = float(printed.replace("$", "").replace("−", "-"))
    nd = nd if nd is not None else (len(printed.split(".")[1]) if "." in printed else 0)
    ok = round(value + 1e-12, nd) == round(p, nd) or abs(value - p) < 0.5 * 10 ** -nd + 1e-9
    checks.append((where, printed, round(value, 4), ok, _src()))
    if not ok:
        fails.append((where, printed, value))


def check_a(*a, **k):
    """A check whose value was computed from the local attention arrays."""
    _READ.add("arrays")
    check(*a, **k)


def flag(where, expected, value, ok):
    """A non-numeric check (a sign, a count, a pass/fail decision)."""
    checks.append((where, expected, value, bool(ok), _src()))
    if not ok:
        fails.append((where, expected, value))


TEXN = re.sub(r"\s+", " ", TEX)


def intex(s):
    ok = re.sub(r"\s+", " ", s) in TEXN   # line breaks in the .tex do not matter
    checks.append(("text", s, None, ok, "text"))
    if not ok:
        fails.append(("text missing", s, None))


def inreport(s):
    checks.append(("report", s, None, s in REPORT, "report"))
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
    flag(f"P3c {m} {cond} correct entry hidden from question: acc (about zero)", "< 0.05", round(v, 3), v < 0.05)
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
    hs = summary_json(f"{R}/{MOD[m]}/p3e_head_scores.json")
    return np.array(hs["L_txt_labelled"]["lookup"]), np.array(hs["A_img_grid"]["lookup"])


for m, rho, ov, nh in (("IVL", "0.85", 11, 1152), ("GEM", "0.90", 11, 1984), ("32B", "0.88", 8, 2560)):
    T, I = head_scores(m)
    check(f"P3e {m} rho", rho, spearmanr(T.ravel(), I.ravel()).correlation)
    o = len(set(np.argsort(-T, axis=None)[:16]) & set(np.argsort(-I, axis=None)[:16]))
    _READ.add("summary"); flag(f"P3e {m} top-16 overlap", ov, o, o == ov)
    _READ.add("summary"); flag(f"P3e {m} n heads", nh, T.size, T.size == nh)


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
flag("GEM text top-64 share of all-heads (a sixth)", "1/6", round(g_t, 3), 0.12 < g_t < 0.22)
flag("GEM image top-64 share of all-heads (nearly all)", "~1", round(g_i, 3), g_i > 0.85)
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
HAVE_ARRAYS = os.path.exists(f"{R}/{MOD['IVL']}/p3e_attention_L_txt_labelled.npy")
SKIPPED = 0 if HAVE_ARRAYS else 7   # array checks below (5 here, 2 in the P11 block)
rc, rs, rat = [], [], []
for m in (("IVL", "GEM", "32B") if HAVE_ARRAYS else ()):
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
if HAVE_ARRAYS:
    check_a("control-cell rho min", "0.84", min(rc)); check_a("control-cell rho max", "0.90", max(rc))
    check_a("specificity rho min", "0.25", min(rs)); check_a("specificity rho max", "0.36", max(rs))
    check_a("queried/control attention ratio (median, top-64)", "1.1", float(np.median(rat)))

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
    flag(f"H10c sign {m}", sign, round(v, 3), np.sign(v) == sign)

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
for m in (("IVL", "GEM") if HAVE_ARRAYS else ()):
    sel = json.load(open(f"{R}/{MOD[m]}/p3e_heads.json"))
    for cond in ("L_txt_labelled", "A_img_grid"):
        A = np.load(f"{R}/{MOD[m]}/p11_attention_{cond}.npy").astype(np.float32).mean(0)
        top = sel[cond]["64"]["top"]
        rr.append(np.mean([A[l, h, 0, 0] + A[l, h, 0, 1] for l, h in top]) / np.mean([A[l, h, 1, 0] + A[l, h, 1, 1] for l, h in top]))
if HAVE_ARRAYS:
    check_a("code list / question attention in top-64 heads: min", "1.8", min(rr)); check_a("... max", "5.9", max(rr))
for s_ in ("median (q+src)/2 : ctl = 0.98", "median (q+src)/2 : ctl = 1.01", "median (q+src)/2 : ctl = 1.39",
           "median (q+src)/2 : ctl = 1.89", "codelist: rho(q+src) 0.85", "codelist: rho(q+src) 0.91",
           "question: rho(q+src) 0.75", "question: rho(q+src) 0.87", "rho(q+src - 2 ctl) 0.62", "rho(q+src - 2 ctl) 0.47"):
    inreport(s_)
# Figure 1(b) key (InternVL, labelled text)
check("Fig1b none stale", "0.80", rate(s11("IVL", "L_txt_labelled", "none"), "capture"))
check("Fig1b TL entry hidden from code list", "0.03", rate(s11("IVL", "L_txt_labelled", "q", "codelist"), "capture"))
check("Fig1b steps hidden from question", "1.00", rate(s11("IVL", "L_txt_labelled", "steps", "question"), "capture"))

# --------------------------------------------------------------------------------------------- P12 interchange (amendment 22)
P12 = _Summary({(a["model"], a["mode"], a["cond"]): a for a in json.load(open("results/p12_summary.json"))})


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
_READ.clear()

check("P12 32B address 0.7", "+0.17", p12("32B", "code", L_, D, 0.7, "address"))
check("P12 32B address 0.8", "+0.64", p12("32B", "code", L_, D, 0.8, "address"))
check("P12 32B xdiff best", "+0.37", p12_best("32B", "code", L_, X, "address", "H12d"))
check("P12 self 32B", "+0.80", p12_best("32B", "code", L_, SELF, "stale", "H12b"))
check("P12 rescue 32B", "0.49", p12_best("32B", "code", L_, RES, "acc", "H12c"))
_b = P12[(MOD["32B"], "code", L_)]
check("P12 rescue 32B stale", "-0.28", _b["profiles"][RES][str(max(_b["H12c"], key=lambda l: _b["profiles"][RES][str(l)]["acc"]))]["stale"])

# --------------------------------------------------------------------------------------------- P13: one global operation
P13S = json.load(open("results/p13_summary.json"))
p13s = summary_fn(lambda m, c, kind, mode="code": next(x for x in P13S if (x["model"], x["cond"], x["kind"], x["mode"]) == (MOD[m], c, kind, mode)))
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
_READ.clear()   # the loop above asserts agreement with p13_summary.json; the values below are raw
code_txt = [st13[m, "code", L_][1] for m in P13M]
check("P13 stale text min", "0.63" if "32B" not in P13M else "0.57", min(code_txt))
check("P13 stale text max", "0.90", max(code_txt))
for m in P13M:   # text arms: the registered tests that the main text calls general
    assert p13s(m, L_, "behaviour")["H13a"] and all(p13s(m, L_, "knockout")[h]["pass"] for h in ("H13b", "H13c", "H13d")), m
for m in ("IVL", "GEM", "32B"):
    check(f"P13 H13f {m} text", "+0.06", p13s(m, L_, "knockout")["H13f"]["est"])
assert not p13s("7B", L_, "knockout")["H13f"]["pass"] and not p13s("7B", L_, "knockout")["H13e"]["pass"]
_READ.clear()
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
_READ.clear()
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
_READ.clear()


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

def table_rows(path):
    """{row label: [cell strings]} of a LaTeX tabular (formatting stripped; minus signs normalised)."""
    out = {}
    for line in open(path).read().splitlines():
        if "&" not in line or line.lstrip().startswith(("\\multicolumn", "\\begin")):
            continue
        cells = [c.strip() for c in line.rstrip().rstrip("\\").split("&")]
        clean = lambda c: re.sub(r"\\textbf\{([^}]*)\}", r"\1", c).replace("$-$", "-").replace("$", "").replace("\\,", " ").strip()
        out.setdefault(clean(cells[0]), [clean(c) for c in cells[1:]])
    return out


T15 = table_rows("paper/table_p15.tex")
P15J = json.load(open(f"{R}/p15_registered.json"))   # used only for the bold (H27b) and parenthesis (measurable) marks
for name, d, key in (("grid, text", gL, "grid L"), ("grid, image", gA, "grid A"), ("boxes, text", bx, "boxes"),
                     ("framed photos, text", pL, "photo L"), ("framed photos, image", pA, "photo A")):
    raw_cells = open("paper/table_p15.tex").read().split(name + " &")[1].split("\\\\")[0].split("&")
    for m, cell, raw_cell in zip(M4, T15[name], raw_cells):   # every cell of Table 3 (top), parsed from the .tex
        a_, b_ = cell.strip("()").split("/")
        check(f"P15 table cell {name} {m} over-update", a_, d[m][0]); check(f"P15 table cell {name} {m} moved", b_, d[m][1])
        reg = P15J[MOD[m]][key]
        flag(f"P15 table {name} {m} bold = H27b passes", reg["b_pass"] and reg["measurable"], "\\textbf" in raw_cell,
             ("\\textbf" in raw_cell) == (reg["b_pass"] and reg["measurable"]))
        flag(f"P15 table {name} {m} parentheses = not measurable", not reg["measurable"], cell.startswith("("),
             cell.startswith("(") == (not reg["measurable"]))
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
for m, cell in zip(M4, T15["``changed?'' \\to no"]):
    check(f"P15 table cell probe {m}", cell, probe[m])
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
CP = summary_json(f"{R}/p15_coupling.json")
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
P16J = summary_json(f"{R}/p16_registered.json")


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

_READ.clear()   # the layer choice above reads p16_registered.json; the values are recomputed from rows

# --------------------------------------------------------------------------------------------- Table 3 (bottom rows)
fr = lambda c: [x.strip() for x in c.replace("\\to", "→").split("→")]
for m, cell in zip(M4, T15["partner entry hidden"]):
    a_, b_ = fr(cell)
    check(f"P15 table cell KO control {m}", a_, kc[m]); check(f"P15 table cell KO partner {m}", b_, kp[m])
for m, cell in zip(M4, T15["re-addressed / stale\\expl"]):
    a_, b_ = cell.split("/")
    check(f"P15 table cell coupling correct {m}", a_, CP[MOD[m]]["all_correct"]["est"])
    check(f"P15 table cell coupling stale {m}", b_, CP[MOD[m]]["all_stale"]["est"])
for m, cell in zip(M4, T15["possessions - bystander"]):
    check(f"P15 table cell possessions {m}", cell, pp[m][0] - pp[m][3])
for m, cell in zip(M4, T15["interchange: address\\reg"]):
    check(f"P15 table cell interchange {m}", cell, P16V[m]["a"])

# --------------------------------------------------------------------------------------------- Table S-P16 (parsed)
TS16 = table_rows("paper/table_s_p16.tex")
for m, cell in zip(M4, TS16["layer (depth)"]):
    flag(f"P16 table layer {m}", cell, f"{P16V[m]['L']} ({P16V[m]['depth']:.2f})", cell == f"{P16V[m]['L']} ({P16V[m]['depth']:.2f})")
iv = lambda c: [float(x) for x in re.findall(r"[+-]?\d+\.\d+", c)]
for row, key in (("PC whole-tile source", "ob"), ("H28a one feature - control", "H28a_lk_minus_sf"),
                 ("H28b address - content", "H28b"), ("H28c over-updated - correct", "H28c")):
    for m, cell in zip(M4, TS16[row]):
        v = P16J[MOD[m]]["by_layer"][str(P16V[m]["L"])][key]
        for printed, val, what in zip(iv(cell), v, ("est", "lo", "hi")):
            check(f"P16 table {key} {m} {what}", f"{printed:+.2f}", val)
for m, cell in zip(M4, TS16["over-update rate of \\emph{lk} sources"]):
    check(f"P16 table lk over-update rate {m}", cell, float(np.mean([r["leak"] for r in _rows(m, "esc_p16_conf") if r["stype"] == "source:lk"])))
_READ.clear()

# --------------------------------------------------------------------------------------------- Table 1 (parsed)
from gridsim.stats import Boot as _Boot
T1 = table_rows("paper/table_summary.tex")
T1N = {"32B": "Qwen2.5-VL-32B", "IVL": "InternVL3.5-8B", "7B": "Qwen2.5-VL-7B", "GEM": "Gemma-3-27B"}
for m, name in T1N.items():
    c = T1[name]
    d = load(m, "p1_labelled"); d = d[d["mode"] == "code"]
    B1 = _Boot(d)
    for i, other in ((0, "B_txt_rows"), (1, "L_txt_labelled")):
        v = B1.rate("A_img_grid", P) - B1.rate(other, P)
        lo_, hi_ = np.percentile(v[1:], [2.5, 97.5])
        check(f"Table 1 {m} image - {other}", c[i].replace("^\\ast", ""), v[0])
        flag(f"Table 1 {m} image - {other} star = interval excludes 0", lo_ > 0 or hi_ < 0, "^\\ast" in c[i], ("^\\ast" in c[i]) == (lo_ > 0 or hi_ < 0))
    l3 = d[(d.cond == "L_txt_labelled") & (d.family == "noncancel3")]
    check(f"Table 1 {m} acc 3 swaps", c[2], rate(l3)); check(f"Table 1 {m} stale 3 swaps", c[3], rate(l3, "capture"))
    check(f"Table 1 {m} image stale 3 swaps", c[4], rate(d[(d.cond == "A_img_grid") & (d.family == "noncancel3")], "capture"))
    if m == "32B":
        flag("Table 1 32B knockout cells empty", "--", c[5:], all(x == "--" for x in c[5:]))
        continue
    a_, b_ = fr(c[5])
    check(f"Table 1 {m} read-out none", a_, rate(ko(m, "L_txt_labelled", "none", None), "capture"))
    check(f"Table 1 {m} read-out queried hidden", b_, rate(ko(m, "L_txt_labelled", "source", "readout"), "capture"))
    check(f"Table 1 {m} code list", c[6], rate(s11(m, "L_txt_labelled", "q", "codelist"), "capture"))
    check(f"Table 1 {m} question", c[7], rate(s11(m, "L_txt_labelled", "q", "question"), "capture"))
    check(f"Table 1 {m} steps from question", c[8], rate(s11(m, "L_txt_labelled", "steps", "question"), "capture"))
    cc = load(m, "p5b_cot_labelled"); cc = cc[(cc.cond == "L_txt_labelled") & (cc.family == "noncancel3")]
    check(f"Table 1 {m} written stale", c[9], cc.capture.mean())

# --------------------------------------------------------------------------------------------- Table 2 (parsed; P12 summary)
T2 = table_rows("paper/table_p12.tex")
T2N = {"IVL": "InternVL", "7B": "Qwen-7B", "GEM": "Gemma", "32B": "Qwen-32B"}
for (mm, mode, cond), a in P12.items():   # values come from the saved P12 summary
    m = next(k for k, v in MOD.items() if v == mm)
    label = f"{T2N[m]}, {mode}, {'text' if cond[0] == 'L' else 'image'}"
    c = T2[label]
    pr_, W_ = a["profiles"], a["window"]
    best = lambda key, col, ok: max(pr_[key][str(l)][col] for l in (ok or W_))
    for i, key, col, h in ((0, "diff->minimal", "address", "H12a"), (2, "self->minimal", "stale", "H12b"),
                           (3, "same->noncancel3", "acc", "H12c"), (4, "xdiff->minimal", "address", "H12d")):
        num, mark = c[i].split(" ")[0], c[i].split(" ")[-1]
        _READ.add("summary"); check(f"Table 2 {label} {h}", num, best(key, col, a[h]))
        _READ.add("summary"); flag(f"Table 2 {label} {h} mark", bool(a[h]), mark, (mark == "\\checkmark") == bool(a[h]))
    lbest = max(a["H12a"] or W_, key=lambda l: pr_["diff->minimal"][str(l)]["address"])
    _READ.add("summary"); check(f"Table 2 {label} content same layer", c[1], pr_["diff->minimal"][str(lbest)]["content"])
    dep = ",".join(f"{l / a['n_layers']:.1f}" for l in a["H12a"]) or "--"
    _READ.add("summary"); flag(f"Table 2 {label} depth", dep, c[5], c[5] == dep)
_READ.clear()

# --------------------------------------------------------------------------------------------- main Table 2 (compact; parsed)
T2M, _model = {}, None
for line in open("paper/table_p12_main.tex").read().splitlines():
    if "&" not in line or line.lstrip().startswith(("\\begin", "model")) or "answers," in line:   # skip the two header rows
        continue
    cells = [c.strip() for c in line.rstrip().rstrip("\\").split("&")]
    _model = cells[0] or _model
    T2M[(_model, cells[1])] = [c.replace("$-$", "-").replace("$^{\\times}$", " x") for c in cells[2:]]
T2MN = {"IVL": "InternVL", "7B": "Qwen-7B", "GEM": "Gemma", "32B": "Qwen-32B"}
_READ.add("summary"); flag("main Table 2: 11 arms parsed", 11, len(T2M), len(T2M) == 11)
own, addr_code_text = [], []
for (mm, mode, cond), a in P12.items():   # values come from the saved P12 summary
    m = next(k for k, v in MOD.items() if v == mm)
    c = T2M[(T2MN[m], f"{'codes' if mode == 'code' else 'colour'}, {'text' if cond[0] == 'L' else 'image'}")]
    pr_, W_ = a["profiles"], a["window"]
    best = lambda key, col, ok: max(pr_[key][str(l)][col] for l in (ok or W_))
    for i, key, col, h in ((0, "diff->minimal", "address", "H12a"), (2, "self->minimal", "stale", "H12b"),
                           (3, "same->noncancel3", "acc", "H12c"), (4, "xdiff->minimal", "address", "H12d")):
        num, failmark = c[i].split(" ")[0], c[i].endswith(" x")
        _READ.add("summary"); check(f"main Table 2 {m} {mode} {cond} {h}", num, best(key, col, a[h]))
        _READ.add("summary"); flag(f"main Table 2 {m} {mode} {cond} {h} fail mark", not a[h], failmark, failmark == (not a[h]))
    lbest = max(a["H12a"] or W_, key=lambda l: pr_["diff->minimal"][str(l)]["address"])
    _READ.add("summary"); check(f"main Table 2 {m} {mode} {cond} content", c[1], pr_["diff->minimal"][str(lbest)]["content"])
    own.append(best("self->minimal", "stale", a["H12b"]))
    if mode == "code" and cond[0] == "L":
        addr_code_text.append(best("diff->minimal", "address", a["H12a"]))
_READ.add("summary"); check("own-cell range min (all arms)", "+0.33", min(own)); check("own-cell range max (all arms)", "+0.93", max(own))
_READ.add("summary"); check("address range min (codes, text)", "+0.13", min(addr_code_text)); check("address range max (codes, text)", "+0.78", max(addr_code_text))
intex("$+0.33$ to $+0.93$ (\\cref{tab:address})"); intex("$+0.13$ to $+0.78$ with codes in text")
_READ.clear()

# --------------------------------------------------------------------------------------------- additions after the 7 Oct review
# block sizes (Sec. 3): 60 grids per block; 40 in P15/P16; 120 box and people sets
for m in M4:
    for f, n in (("p1_labelled", 60), ("p13_behaviour", 60), ("p14_compose", 60), ("esc_feature_conf", 40),
                 ("esc_photoframe_conf", 40), ("esc_p16_conf", 40)):
        g = {r["grid"] for r in _rows(m, f) if r.get("grid") is not None and not str(r.get("stype", "")).startswith("source")}
        flag(f"block size {m} {f}", n, len(g), len(g) == n)
    for f in ("esc_boxes_conf", "esc_people_conf"):
        n_ = len({r["set"] for r in _rows(m, f)})
        flag(f"set count {m} {f}", 120, n_, n_ == 120)
# answer validity (main Sec. 3, supplement): recomputed from rows where stated; the rest from results/option_mass.json
import statistics as _st
check("option mass: P14 InternVL source-cell task (median)", "0.81",
      _st.median(r["option_mass"] for r in _rows("IVL", "p14_compose") if r["cond"] == "L_txt_labelled" and r["task"] == "coord"))
OM = summary_json(f"{R}/option_mass.json")["summary"]
flag("option mass: the only code condition below 0.96 without interventions is P14 coord (InternVL)",
     1, len(OM["unpatched_code_below_096"]), len(OM["unpatched_code_below_096"]) == 1 and OM["unpatched_code_below_096"][0]["task"] == "coord")
flag("option mass: colour words median >= 0.97 without interventions", ">= 0.97", round(OM["unpatched_colour_words_min"]["median"], 3),
     OM["unpatched_colour_words_min"]["median"] >= 0.97)
check("option mass: interventions lowest median", "0.87", OM["patched_min"]["median"])
check("option mass: share of intervention conditions below 0.96 (%)", "5", 100 * OM["patched_share_below_096"])
_READ.clear()
wrd = {m: [r for r in _rows(m, "esc_feature_word_conf") if r["cond"] == "L"] for m in M4}
shp_med = [_st.median(r["option_mass"] for r in wrd[m] if r["feat"] == "shape") for m in M4]
col_med = [_st.median(r["option_mass"] for r in wrd[m] if r["feat"] == "color") for m in M4]
check("word answers: shape median min", "0.24", min(shp_med)); check("word answers: shape median max", "1.00", max(shp_med))
flag("word answers: colour median >= 0.97 in every model", ">= 0.97", round(min(col_med), 3), min(col_med) >= 0.97)
one_w = lambda m, feat: [r["leak"] for r in wrd[m] if r.get("depth") == "n1" and r["op"] in ("col", "shp") and not r["changed"] and r["feat"] == feat]
check("word answers: colour over-update min", "0.26", min(np.mean(one_w(m, "color")) for m in M4))
check("word answers: colour over-update max", "0.90", max(np.mean(one_w(m, "color")) for m in M4))
check("word answers: shape over-update min (32B)", "0.01", np.mean(one_w("32B", "shape")))
check("word answers: shape over-update max", "0.67", max(np.mean(one_w(m, "shape")) for m in M4))
# P16: H28a at the five window layers (supplement), recomputed from rows; must equal the registered summary
def p16_layer(m, L):
    rows = _rows(m, "esc_p16_conf")
    tg = [r for r in rows if not r["stype"].startswith("source")]
    none = {r["id"].rsplit("|", 2)[0]: r for r in tg if r["stype"] == "none"}
    e = lambda st: float(np.mean([int(r["partner"]) - int(none[r["id"].rsplit("|", 2)[0]]["partner"]) for r in tg if r["stype"] == st and r["layer"] == L]))
    return e("lk") - e("sf")


PROF = {"IVL": "+0.02 +0.16 +0.23 +0.12 +0.03", "7B": "+0.01 +0.03 +0.41 +0.45 +0.09",
        "GEM": "+0.01 +0.40 +0.33 +0.20 +0.06", "32B": "+0.00 +0.00 +0.20 +0.38 +0.03"}
for m in M4:
    W16 = sorted(int(l) for l in P16J[MOD[m]]["by_layer"])
    _READ.clear()
    for L, printed in zip(W16, PROF[m].split()):
        v = p16_layer(m, L)
        check(f"P16 profile {m} layer {L}", printed, v)
        flag(f"P16 profile {m} layer {L} equals registered summary", round(v, 6), round(P16J[MOD[m]]["by_layer"][str(L)]["H28a_lk_minus_sf"][0], 6),
             abs(v - P16J[MOD[m]]["by_layer"][str(L)]["H28a_lk_minus_sf"][0]) < 1e-9)
# 15 Oct: the supplement no longer lists these values in text; Figure S6 (figures/make_figures_supp.py, fig_p16) plots
# them straight from results/p16_registered.json, whose values the raw recomputation above reproduces.
flag("P16 profile shown in Figure S6", True, "figS_p16" in TEX, "figS_p16" in TEX)
# pair resampling (supplement, post hoc): no registered decision changes; lowest H28a lower bound at the reported layers
PS = summary_json(f"{R}/pair_sensitivity.json")
flag("pair resampling: P12 decisions unchanged", [], PS["summary"]["p12_decision_changes"], PS["summary"]["p12_decision_changes"] == [])
flag("pair resampling: P16 decisions unchanged", [], PS["summary"]["p16_decision_changes"], PS["summary"]["p16_decision_changes"] == [])
flag("pair resampling: only InternVL code text changes its passing layers", ["internvl3.5-8b|code|L_txt_labelled"],
     PS["summary"]["p12_layer_set_changes"], PS["summary"]["p12_layer_set_changes"] == ["internvl3.5-8b|code|L_txt_labelled"])
_iv = PS["P12"]["internvl3.5-8b|code|L_txt_labelled"]
flag("pair resampling: InternVL code text H12d passes at 0.6 depth only", [22], _iv["pair"]["H12d"], _iv["pair"]["H12d"] == [22] and _iv["grid"]["H12d"] == [22, 25])
check("pair resampling: lowest H28a lower bound at the reported layers", "+0.16",
      min(PS["P16"][MOD[m]]["pair"]["by_layer"][str(P16V[m]["L"])]["H28a_lk_minus_sf"][1] for m in M4))
_READ.clear()
# committed result rows (supplement: 2.05 million scored forward passes)
try:
    _files = [f for f in subprocess.check_output(["git", "ls-files", "results"], stderr=subprocess.DEVNULL).decode().split()
              if f.endswith(".jsonl")]
except (subprocess.CalledProcessError, FileNotFoundError):   # reproducibility package: no git, only committed files
    _files = sorted(__import__("glob").glob("results/**/*.jsonl", recursive=True))
check("committed result rows (millions)", "2.83", sum(sum(1 for _ in open(f)) for f in _files) / 1e6)

# --------------------------------------------------------------------------------------------- P17 split sources
# Recomputed from the raw rows (results/<model>/p17_conf*.jsonl), independently of analysis/p17_analysis.py.
P17_LAYER = {"IVL": 25, "7B": 22, "GEM": 37, "32B": 51}


def p17(m):
    _READ.add("raw")
    rows = _rows(m, "p17_conf")
    S2 = [r for r in rows if r["task"] == "grid" and r["cond"] == "L" and r["family"] == "S2"]
    st = lambda r: r["vals"][r["b"] if r["feat"] == "color" else r["c"]]
    ot = lambda r: r["vals"][r["c"] if r["feat"] == "color" else r["b"]]
    by = lambda r: np.mean([r["pred"] == r["vals"][k] for k in range(9) if k not in (r["q"], r["b"], r["c"])])
    stated, other = np.mean([r["pred"] == st(r) for r in S2]), np.mean([r["pred"] == ot(r) for r in S2])
    intr = np.mean([(r["pred"] == ot(r)) - by(r) for r in S2])
    S1 = [r for r in rows if r["task"] == "grid" and r["cond"] == "L" and r["family"] == "S1"
          and r["feat"] != {"S1c": "color", "S1s": "shape"}[r["seq"]]]
    s1 = np.mean([(r["pred"] == r["vals"][r["b"]]) - np.mean([r["pred"] == r["vals"][k] for k in range(9) if k not in (r["q"], r["b"])])
                  for r in S1])
    LJ = [r for r in rows if r["cond"] == "LJ" and r["family"] == "S2"]
    tile = {k: np.mean([r["pred"] == k for r in LJ]) for k in ("conj", "b", "c", "rev")}
    bxs = [r for r in rows if r["task"] == "boxes" and r["family"] == "S2"]
    stb = lambda r: r["vals"][r["b"] if r["feat"] == "color" else r["c"]]
    otb = lambda r: r["vals"][r["c"] if r["feat"] == "color" else r["b"]]
    box_delta = np.mean([(r["pred"] == stb(r)) - (r["pred"] == otb(r)) for r in bxs])
    A2 = [r for r in rows if r["task"] == "grid" and r["cond"] == "A" and r["family"] == "S2"]
    img_delta = np.mean([(r["pred"] == st(r)) - (r["pred"] == ot(r)) for r in A2])
    W = _rows(m, "p17_conf_written")
    wc, wo = sum(r["correct"] for r in W), sum(r["pred"] == ot(r) for r in W)
    I = [r for r in _rows(m, "p17_interchange_conf") if not r["stype"].startswith("source")]
    L = P17_LAYER[m]
    at = lambda r, k: r["pred"] == r["vals"][r[k]]
    none = {(r["grid"], r["t"], r["feat"]): r for r in I if r["stype"] == "none"}
    s2 = [at(r, "m") - at(r, "o") for r in I if r["stype"] in ("s2cs", "s2sc") and r["layer"] == L]
    sf = [at(r, "m") - at(r, "o") for r in I if r["stype"] == "sf" and r["layer"] == L]
    E = np.mean(s2) - np.mean(sf)
    PC = np.mean([at(r, "b") for r in I if r["stype"] == "s0" and r["layer"] == L]) - np.mean([at(r, "b") for r in none.values()])
    return dict(stated=stated, other=other, delta=stated - other, intr=intr, s1=s1, tile=tile, box_delta=box_delta,
                img_delta=img_delta, wc=wc, wo=wo, E=E, PC=PC)


P17V = {m: p17(m) for m in M4}
P17J = summary_json(f"{R}/p17_registered.json")
for m in M4:   # the registered summary must equal the raw-row recomputation (point estimates)
    j = P17J[MOD[m]]
    flag(f"P17 {m}: delta equals registered summary", round(P17V[m]["delta"], 4), j["S2 grid, labelled text"]["delta"][0],
         abs(P17V[m]["delta"] - j["S2 grid, labelled text"]["delta"][0]) < 1e-4)
    flag(f"P17 {m}: intrusion equals registered summary", round(P17V[m]["intr"], 4), j["S2 grid, labelled text"]["intrusion"][0],
         abs(P17V[m]["intr"] - j["S2 grid, labelled text"]["intrusion"][0]) < 1e-4)
    flag(f"P17 {m}: interchange E equals registered summary", round(P17V[m]["E"], 4), j["interchange"]["E"][0],
         abs(P17V[m]["E"] - j["interchange"]["E"][0]) < 1e-4)
    flag(f"P17 {m}: H29a verdict PARTIAL", "PARTIAL", j["S2 grid, labelled text"]["verdict"], j["S2 grid, labelled text"]["verdict"] == "PARTIAL")
    flag(f"P17 {m}: H29b verdict feature-specific", "FEATURE-SPECIFIC ADDRESS", j["interchange"]["verdict"],
         j["interchange"]["verdict"] == "FEATURE-SPECIFIC ADDRESS")
_READ.clear()

f2v = lambda x: f"{x:.2f}".replace("0.", ".", 1)
T3 = table_rows("paper/table_p15.tex")
for i, m in enumerate(M4):   # Table 3, split-source rows, parsed from the .tex
    st, ot = T3["own / other, text\\reg"][i].split("/")
    check(f"Table 3 own {m}", "0" + st, P17V[m]["stated"]); check(f"Table 3 other {m}", "0" + ot, P17V[m]["other"])
    check(f"Table 3 interchange {m}", T3["interchange, text\\reg"][i].replace("+.", "+0."), P17V[m]["E"])
check("P17 stated-other min", "+0.26", min(v["delta"] for v in P17V.values())); check("P17 stated-other max", "+0.84", max(v["delta"] for v in P17V.values()))
check("P17 intrusion min", "+0.08", min(v["intr"] for v in P17V.values())); check("P17 intrusion max", "+0.24", max(v["intr"] for v in P17V.values()))
check("P17 interchange min", "+0.20", min(v["E"] for v in P17V.values())); check("P17 interchange max", "+0.68", max(v["E"] for v in P17V.values()))
check("P17 PC min", "+0.58", min(v["PC"] for v in P17V.values())); check("P17 PC max", "+0.86", max(v["PC"] for v in P17V.values()))
check("P17 whole tile 7B", "0.07", P17V["7B"]["tile"]["conj"]); check("P17 whole tile Gemma", "0.13", P17V["GEM"]["tile"]["conj"])
check("P17 whole tile InternVL", "0.44", P17V["IVL"]["tile"]["conj"]); check("P17 whole tile 32B", "0.58", P17V["32B"]["tile"]["conj"])
for m, pr in (("7B", "0.81"), ("GEM", "0.80")):
    t = P17V[m]["tile"]
    _READ.add("raw")
    orig = np.mean([r["pred"] in ("q", "b", "c", "d") for r in _rows(m, "p17_conf") if r["cond"] == "LJ" and r["family"] == "S2"])
    check(f"P17 whole tile original {m}", pr, orig)
for m, pr in (("IVL", "+0.58"), ("7B", "+0.90"), ("GEM", "+0.02"), ("32B", "+0.03")):
    check(f"P17 one-feature copy over-update {m}", pr, P17V[m]["s1"])
check("P17 images min", "+0.16", min(v["img_delta"] for v in P17V.values())); check("P17 images max", "+0.74", max(v["img_delta"] for v in P17V.values()))
check("P17 boxes min", "+0.43", min(v["box_delta"] for v in P17V.values())); check("P17 boxes max", "+0.92", max(v["box_delta"] for v in P17V.values()))
for m, pr in (("IVL", 39), ("7B", 30), ("GEM", 40), ("32B", 33)):
    flag(f"P17 written correct {m}", pr, P17V[m]["wc"], P17V[m]["wc"] == pr)
flag("P17 written: other-source answers in total", 1, sum(v["wo"] for v in P17V.values()), sum(v["wo"] for v in P17V.values()) == 1)
_READ.clear()
# post hoc (8 Oct review): H29b with the answer among all offered letters; written-reasoning parse accounting
def p17_top(m):
    I = [r for r in _rows(m, "p17_interchange_conf") if not r["stype"].startswith("source") and r.get("layer") == P17_LAYER[m]]
    d = lambda r: float(r["top"] == r["vals"][r["m"]]) - float(r["top"] == r["vals"][r["o"]])
    won = np.mean([str(r["top"]).startswith("x:") for r in I if r["stype"] in ("s2cs", "s2sc")])
    return np.mean([d(r) for r in I if r["stype"] in ("s2cs", "s2sc")]) - np.mean([d(r) for r in I if r["stype"] == "sf"]), won


_READ.add("raw")
_t = {m: p17_top(m) for m in M4}
check("P17 H29b all letters, InternVL", "+0.21", _t["IVL"][0]); check("P17 H29b registered, InternVL", "+0.25", P17V["IVL"]["E"])
check("P17 InternVL source-letter wins", "0.17", _t["IVL"][1])
for m in ("7B", "GEM", "32B"):
    flag(f"P17 H29b all letters unchanged {m}", round(P17V[m]["E"], 6), round(_t[m][0], 6), abs(_t[m][0] - P17V[m]["E"]) < 1e-9)
PS17 = summary_json(f"{R}/p17_sensitivity.json")
check("P17 H29b all letters, InternVL, lower", "+0.15", PS17["internvl3.5-8b"]["all_letters"][1])
check("P17 H29b all letters, InternVL, upper", "+0.27", PS17["internvl3.5-8b"]["all_letters"][2])
_W = PS17["written, four registered models"]
flag("P17 written: 160 attempted, 144 parsed, 142 correct", (160, 144, 142), (_W["attempted"], _W["parsed"], _W["correct"]),
     (_W["attempted"], _W["parsed"], _W["correct"]) == (160, 144, 142))
flag("P17 written: no unparsed output reached the token limit", 0, _W["budget"], _W["budget"] == 0)
flag("P17 written: lenient parse 9 of 9 correct", (9, 9), (_W["lenient"], _W["lenient_correct"]), (_W["lenient"], _W["lenient_correct"]) == (9, 9))
_READ.clear()
for s in ["$+0.26$ to $+0.84$", "$+0.08$ to $+0.24$", "$+0.20$ to $+0.68$", "(0.58, 0.90)", "(0.02, 0.03)",
          "$+0.21$ [$+0.15$, $+0.27$]", "142 of the 144 parsed", "39, 30, 40 and 33 of 40 attempted",
          "Perfectly selective re-binding of the moved feature would", "this spill depends on",   # 15 Oct: contributions list compressed; the claim is stated in Sec. 6
          "$+0.58$ to $+0.86$", "$+0.11$ to $+0.31$", "$+0.16$ to $+0.74$", "$+0.43$ to $+0.92$", "0.07--0.58", "(0.81, 0.80)",
          "($+0.58$, $+0.90$)", "($+0.02$, $+0.03$)", "0.104"]:
    intex(s)

# --------------------------------------------------------------------------------------------- P19 split sources in images
# Recomputed from the raw rows (results/<model>/p19_routes_conf.jsonl), independently of analysis/p19_analysis.py.
P19_LAYER = {"IVL": 22, "7B": 22, "GEM": 37, "32B": 51}


def p19(m):
    _READ.add("raw")
    I = [r for r in _rows(m, "p19_routes_conf") if not r["stype"].startswith("source")]
    L = P19_LAYER[m]
    at = lambda r, k: float(r["pred"] == r["vals"][r[k]])
    sel = lambda *st: [r for r in I if r["stype"] in st and r["layer"] == L]
    none = [r for r in I if r["stype"] == "none"]
    s2, sf, s0, x1 = sel("s2cs", "s2sc"), sel("sf"), sel("s0"), sel("x1u")
    mn = lambda xs: float(np.mean(xs))
    dm = lambda rows: mn([at(r, "m") - at(r, "o") for r in rows])
    bad = lambda r: {r["vals"][r["m"]], r["vals"][r["o"]]}
    lval = lambda r: r["letter_val"]
    free = lambda r: r["s_pred"] not in bad(r) and (lval(r) is None or lval(r) not in bad(r))
    content = lambda r: float(r["pred"] == r["s_pred"])
    letter = lambda r: float(r["pred"] == lval(r)) if lval(r) is not None else float(r["top"] == "x:" + r["s_letter"])
    D = lambda f: (mn([at(r, "m") - f(r) for r in s2 if free(r)]) - mn([at(r, "m") - f(r) for r in sf if free(r)]))
    npred = {(r["grid"], r["t"], r["feat"]): r["pred"] for r in none}
    ident = [r["pred"] == npred[(r["grid"], r["t"], r["feat"])] for r in I if r["stype"] == "self"]
    return dict(E=dm(s2) - dm(sf), PC=mn([at(r, "b") for r in s0]) - mn([at(r, "b") for r in none]),
                OU=mn([at(r, "b") for r in x1]) - mn([at(r, "b") for r in sf]), Dc=D(content), Dl=D(letter),
                ident=(sum(ident), len(ident)))


P19V = {m: p19(m) for m in M4}
P19J = summary_json(f"{R}/p19_registered.json")
_READ.clear()
for m in M4:   # the registered summary must equal the raw-row recomputation (point estimates)
    j = P19J[MOD[m]]
    for k in ("E", "PC", "OU", "Dc", "Dl"):
        flag(f"P19 {m}: {k} equals registered summary", round(P19V[m][k], 4), j["main"][k][0],
             abs(P19V[m][k] - j["main"][k][0]) < 1e-4)
    flag(f"P19 {m}: H30a verdict feature-specific", "FEATURE-SPECIFIC ADDRESS", j["main"]["verdict"],
         j["main"]["verdict"] == "FEATURE-SPECIFIC ADDRESS")
    flag(f"P19 {m}: H30b route", "ROUTE", j["main"]["H30b"], j["main"]["H30b"] == "ROUTE")
    flag(f"P19 {m}: identity exact", (1920, 1920), P19V[m]["ident"], P19V[m]["ident"] == (1920, 1920))
TS19 = table_rows("paper/table_s_p19.tex")
COL19 = ("IVL", "GEM", "7B", "32B")   # column order of Table S-P19
for label, key in (("positive control (whole copy: share at b)", "PC"), ("E: stated - other source, split copy - control", "E"),
                   ("D_c: stated source - source's value", "Dc"), ("D_l: stated source - source's letter", "Dl"),
                   ("H30b over-update route (b share, other-feature exchange - control)", "OU")):
    for m, cell in zip(COL19, TS19[label]):
        _READ.add("raw")
        check(f"Table S-P19 {key} {m}", cell.split(" ")[0], P19V[m][key])
        _READ.clear()
        lo, hi = cell.split("[")[1].rstrip("]").split(", ")
        _READ.add("summary")
        check(f"Table S-P19 {key} {m} lower", lo, P19J[MOD[m]]["main"][key][1])
        check(f"Table S-P19 {key} {m} upper", hi, P19J[MOD[m]]["main"][key][2])
        _READ.clear()
_READ.add("raw")
for key, lo_s, hi_s in (("E", "+0.07", "+0.21"), ("Dc", "+0.24", "+0.38"), ("Dl", "+0.20", "+0.30"), ("OU", "+0.10", "+0.21")):
    check(f"P19 {key} min", lo_s, min(v[key] for v in P19V.values())); check(f"P19 {key} max", hi_s, max(v[key] for v in P19V.values()))
check("P19 E InternVL", "+0.07", P19V["IVL"]["E"]); check("P19 E Gemma", "+0.19", P19V["GEM"]["E"])
_READ.clear()
for s in ["E $+0.07$ to $+0.21$", "InternVL $+0.07$ [$+0.04$, $+0.09$]", "Gemma $+0.19$ [$+0.16$, $+0.23$], 97.5\\%",
          "($+0.24$ to $+0.38$)", "($+0.20$ to $+0.30$)", "($+0.10$ to $+0.21$)", "1,920 of 1,920 per model",
          "InternVL $+0.07$ vs $+0.25$; Gemma $+0.19$ vs $+0.68$", "($+0.31$ for the feature named last)", "the 7B ($-0.10$)",
          "readback 0.89--1.00 per feature, whole copy 0.67--0.98"]:
    intex(s)

# --------------------------------------------------------------------------------------------- P20a one answer interface
# Recomputed from the raw rows (results/<model>/p20a_conf.jsonl), independently of analysis/p20a_analysis.py.
def p20a(m):
    _READ.add("raw")
    by = defaultdict(dict)
    for r in _rows(m, "p20a_conf"):
        by[(r["cond"], r["grid"], r["t"], r["seq"])][r["qtype"]] = r
    def G(cond, seqs):
        its = [v for k, v in by.items() if k[0] == cond and k[3] in seqs]
        both = [v["C"]["correct"] and v["S"]["correct"] for v in its]
        return float(np.mean(both)) - float(np.mean([v["J"]["correct"] for v in its])), its
    gL, _ = G("L", ("S2cs", "S2sc")); gA, _ = G("A", ("S2cs", "S2sc")); gE, e2 = G("L", ("E2",))
    return dict(GL=gL, GA=gA, GE=gE, E2J=float(np.mean([v["J"]["correct"] for v in e2])))


P20AV = {m: p20a(m) for m in M4}
P20AJ = summary_json(f"{R}/p20a_registered.json")
_READ.clear()
for m in M4:
    j = P20AJ[MOD[m]]
    flag(f"P20a {m}: G equals registered summary", round(P20AV[m]["GL"], 4), j["L S2"]["G"][0], abs(P20AV[m]["GL"] - j["L S2"]["G"][0]) < 1e-4)
    flag(f"P20a {m}: H31a composition boundary", "COMPOSITION BOUNDARY", j["verdict"], j["verdict"] == "COMPOSITION BOUNDARY")
_READ.add("raw")
for i, m in enumerate(M4):
    check(f"Table 3 both features - tile {m}", T3["both features - tile\\reg"][i].replace("+.", "+0."), P20AV[m]["GL"])
check("P20a G min", "+0.18", min(v["GL"] for v in P20AV.values())); check("P20a G max", "+0.71", max(v["GL"] for v in P20AV.values()))
check("P20a E2 joint min", "0.87", min(v["E2J"] for v in P20AV.values())); check("P20a E2 joint max", "0.99", max(v["E2J"] for v in P20AV.values()))
flag("P20a images agree (G > 0 in all four)", True, all(v["GA"] > 0 for v in P20AV.values()), all(v["GA"] > 0 for v in P20AV.values()))
_READ.clear()

# --------------------------------------------------------------------------------------------- P21 CLEVR
# Recomputed from the raw rows (results/<model>/p21_conf.jsonl), independently of analysis/p21_analysis.py.
def p21(m):
    _READ.add("raw")
    R21 = _rows(m, "p21_conf")
    sel = lambda seq, attr=None: [r for r in R21 if r["cond"] == "A" and r["seq"].startswith(seq) and (attr is None or r["attr"] == attr)]
    src = {"color": ("B", "C"), "shape": ("C", "B")}
    s2 = [r for r in sel("S2") if r["attr"] in src]
    delta = float(np.mean([(r["pred"] == r["vals"][src[r["attr"]][0]][r["attr"]]) - (r["pred"] == r["vals"][src[r["attr"]][1]][r["attr"]]) for r in s2]))
    bmat = lambda rows: float(np.mean([r["pred"] == r["vals"]["B"]["material"] for r in rows]))
    ou = bmat(sel("S2", "material")) - bmat(sel("M0", "material"))
    rb_mat = float(np.mean([r["correct"] for r in sel("RB", "material")]))
    return dict(delta=delta, ou=ou, rb_mat=rb_mat)


P21V = {m: p21(m) for m in M4}
P21J = summary_json(f"{R}/p21_registered.json")
_READ.clear()
for m in M4:
    j = P21J[MOD[m]]
    flag(f"P21 {m}: Delta equals registered summary", round(P21V[m]["delta"], 4), j["H32a Delta"][0], abs(P21V[m]["delta"] - j["H32a Delta"][0]) < 1e-4)
    flag(f"P21 {m}: OU equals registered summary", round(P21V[m]["ou"], 4), j["H32b OU material"][0], abs(P21V[m]["ou"] - j["H32b OU material"][0]) < 1e-4)
    flag(f"P21 {m}: H32a feature-following", "FEATURE-FOLLOWING", j["H32a"], j["H32a"] == "FEATURE-FOLLOWING")
for m, v in (("IVL", "INCONCLUSIVE"), ("7B", "OVER-UPDATE"), ("GEM", "NOT MEASURABLE"), ("32B", "OVER-UPDATE")):
    flag(f"P21 {m}: H32b verdict", v, P21J[MOD[m]]["H32b"], P21J[MOD[m]]["H32b"] == v)
_READ.add("raw")
for i, m in enumerate(M4):
    check(f"Table 3 CLEVR own - other {m}", T3["own - other source\\reg"][i].replace("+.", "+0."), P21V[m]["delta"])
check("P21 Delta min", "+0.61", min(v["delta"] for v in P21V.values())); check("P21 Delta max", "+0.95", max(v["delta"] for v in P21V.values()))
check("P21 OU 7B", "+0.11", P21V["7B"]["ou"]); check("P21 OU 32B", "+0.13", P21V["32B"]["ou"]); check("P21 OU InternVL", "+0.01", P21V["IVL"]["ou"])
check("P21 Gemma material readback", "0.71", P21V["GEM"]["rb_mat"])
for i, m in enumerate(M4):   # Table 3 image interchange row (P19)
    check(f"Table 3 interchange, image {m}", T3["interchange, image\\reg"][i].replace("+.", "+0."), P19V[m]["E"])
_READ.clear()
for s_ in ["($+0.18$ to $+0.71$ in text)", "(0.87--0.99)", "($+0.61$ to $+0.95$; on fresh scenes", "($+0.11$, $+0.13$ over mention only; H32b)",
           "material readback (0.71) makes H32b not measurable", "H32b cannot identify the source of the errors",
           "Three further lineages failed the competence check"]:
    intex(s_)

# --------------------------------------------------------------------------------------------- P20a / P20b / P21 supplement
_READ.add("summary")
TSA = table_rows("paper/table_s_p20a.tex")
TSC = table_rows("paper/table_s_p21.tex")
COLS = ("IVL", "7B", "GEM", "32B")
for label, cond in (("\\quad G = both - tile", "L"),):
    for m, cell in zip(COLS, TSA[label]):
        est, rest = cell.split(" [")
        lo, hi = rest.rstrip("]").split(", ")
        g = P20AJ[MOD[m]][f"{cond} S2"]["G"]
        check(f"Table S-P20a G {m}", est, g[0]); check(f"Table S-P20a G {m} lower", lo, g[1]); check(f"Table S-P20a G {m} upper", hi, g[2])
for m, cell in zip(COLS, TSC["H32b material from B, split copy - mention only"]):
    est, rest = cell.split(" [")
    lo, hi = rest.rstrip("]").split(", ")
    o = P21J[MOD[m]]["H32b OU material"]
    check(f"Table S-P21 OU {m}", est, o[0]); check(f"Table S-P21 OU {m} lower", lo, o[1]); check(f"Table S-P21 OU {m} upper", hi, o[2])
gi = [P20AJ[MOD[m]]["A S2"]["G"][0] for m in COLS]
check("P20a image G min", "+0.11", min(gi)); check("P20a image G max", "+0.42", max(gi))
ge = [P20AJ[MOD[m]]["L G - G_E"][0] for m in COLS]
check("P20a G-GE min", "+0.12", min(ge)); check("P20a G-GE max", "+0.61", max(ge))
jb = [P20AJ[MOD[m]]["L S2"]["J_given_both"][0] for m in COLS]
check("P20a tile|both min", "0.07", min(jb)); check("P20a tile|both max", "0.38", max(jb))
ow = [P20AJ[MOD[m]]["L S2"]["original_tile_when_wrong"][0] for m in COLS]
check("P20a original when wrong min (text)", "0.17", min(ow)); check("P20a original when wrong max (text)", "0.62", max(ow))
oa = [P20AJ[MOD[m]]["A S2"]["original_tile_when_wrong"][0] for m in COLS]
check("P20a original when wrong min (image)", "0.55", min(oa)); check("P20a original when wrong max (image)", "0.70", max(oa))
s1 = {m: [P20AJ[MOD[m]]["L S1c"]["G"][0], P20AJ[MOD[m]]["L S1s"]["G"][0]] for m in COLS}
check("P20a S1 G Gemma/32B min", "+0.43", min(s1["GEM"] + s1["32B"])); check("P20a S1 G Gemma/32B max", "+0.88", max(s1["GEM"] + s1["32B"]))
check("P20a S1 G InternVL/7B min", "-0.02", min(s1["IVL"] + s1["7B"])); check("P20a S1 G InternVL/7B max", "+0.11", max(s1["IVL"] + s1["7B"]))
ao = [P21J[MOD[m]]["AO readback"][0] for m in COLS]
check("P21 AO min", "0.88", min(ao)); check("P21 AO max", "0.95", max(ao))
check("P21 InternVL OU lower", "-0.04", P21J[MOD["IVL"]]["H32b OU material"][1]); check("P21 InternVL OU upper", "+0.05", P21J[MOD["IVL"]]["H32b OU material"][2])
check("P21 S1c material InternVL", "+0.28", P21J[MOD["IVL"]]["S1c over-update material"][0])
check("P21 S1c material 7B", "+0.49", P21J[MOD["7B"]]["S1c over-update material"][0])
_READ.clear()
_READ.add("raw")
def p20b(m, f):
    R20 = _rows(m, f)
    return [float(np.mean([r["correct"] for r in R20 if r["arm"] == a and r["cond"] == "A" and r["nops"] == 3]))
            for a in ("silent", "cot", "ledger", "oracle")]
for m, f, txt in (("IVL", "p20b_dev2", "0.15 / 0.40 / 0.33 / 0.22"), ("GEM", "p20b_dev", "0.12 / 0.55 / 0.57 / 0.28")):
    for v, t in zip(p20b(m, f), txt.split(" / ")):
        check(f"P20b development {m}", t, v)
_dev = _rows("GEM", "p21_dev")
check("P21 development Gemma material readback", "0.73",
      float(np.mean([r["correct"] for r in _dev if r["cond"] == "A" and r["seq"] == "RB" and r["attr"] == "material"])))
_READ.clear()
for s_ in ["$G$ is $+0.18$ to $+0.71$", "($+0.12$ to $+0.61$)", "($+0.11$ to $+0.42$)", "only 0.07--0.38 of the time",
           "0.49--0.62 of the time in text for InternVL, the 7B and Gemma, but only 0.17 for the 32B, and 0.55--0.70 with\nimages",
           # 15 Oct: the P20a one-feature-copy sentence ((+0.43 to +0.88), (-0.02 to +0.11)) was dropped when P20a became a
           # short precursor of P22 in the supplement; the numeric checks on those values remain above.
           "0.15 / 0.40 / 0.33 / 0.22", "0.12 / 0.55 / 0.57 / 0.28", "(0.88--0.95)", "($+0.01$ [$-0.04$, $+0.05$], inconclusive)",
           "($+0.28$, $+0.49$)", "Gemma fails on material (0.73)"]:
    intex(s_)

# --------------------------------------------------------------------------------------------- 11 Oct review corrections
# Recomputed from the raw rows (post hoc numbers in the supplement; analysis/post_review_sensitivity.py prints the same).
_READ.add("raw")
def p19_feat(m, feat):
    I = [r for r in _rows(m, "p19_routes_conf") if r["stype"] in ("s2cs", "s2sc", "sf") and r["layer"] == P19_LAYER[m]
         and r["feat"] == feat]
    at = lambda r, k: float(r["pred"] == r["vals"][r[k]])
    s2 = [at(r, "m") - at(r, "o") for r in I if r["stype"] != "sf"]
    sf = [at(r, "m") - at(r, "o") for r in I if r["stype"] == "sf"]
    return float(np.mean(s2)) - float(np.mean(sf))
check("P19 colour E InternVL", "+0.04", p19_feat("IVL", "color")); check("P19 colour E 7B", "-0.06", p19_feat("7B", "color"))
check("P19 shape E 7B", "+0.20", p19_feat("7B", "shape"))
def p20a_marg(m):
    by = defaultdict(dict)
    for r in _rows(m, "p20a_conf"):
        if r["cond"] == "L" and r["seq"] in ("S2cs", "S2sc"):
            by[(r["grid"], r["t"], r["seq"])][r["qtype"]] = r
    marg, joint, sep = [], [], []
    for d in by.values():
        J = d["J"]
        z = max(J["scores"].values())
        pr = {k: np.exp(v - z) for k, v in J["scores"].items()}
        pc, ps = defaultdict(float), defaultdict(float)
        for k, v in pr.items():
            c_, s_ = k.split(" ", 1); pc[c_] += v; ps[s_] += v
        marg.append(max(pc, key=pc.get) == J["final"][0] and max(ps, key=ps.get) == J["final"][1])
        joint.append(J["correct"]); sep.append(d["C"]["correct"] and d["S"]["correct"])
    return float(np.mean(marg)), float(np.mean(joint)), float(np.mean(sep))
_pm = {m: p20a_marg(m) for m in M4}
for k, txt in ((0, "0.22 / 0.06 / 0.08 / 0.34"), (1, "0.24 / 0.06 / 0.08 / 0.36"), (2, "0.44 / 0.24 / 0.79 / 0.64")):
    for m, t in zip(("IVL", "7B", "GEM", "32B"), txt.split(" / ")):
        check(f"P20a post hoc {k} {m}", t, _pm[m][k])
    intex(txt)
def p20b_tokens(m, f, arm):
    R20 = [r for r in _rows(m, f) if r["arm"] == arm]
    return (float(np.mean([r["n_gen"] for r in R20])), float(np.mean([bool(r.get("hit_limit")) for r in R20])),
            float(np.mean([not r["parsed"] for r in R20])))
for m, f, arm, tok in (("IVL", "p20b_dev2", "cot", "574"), ("IVL", "p20b_dev2", "ledger", "633"), ("GEM", "p20b_dev", "cot", "364"),
                       ("GEM", "p20b_dev", "ledger", "385")):
    check(f"P20b tokens {m} {arm}", tok, p20b_tokens(m, f, arm)[0])
check("P20b InternVL CoT at limit (%)", "13", 100 * p20b_tokens("IVL", "p20b_dev2", "cot")[1])
check("P20b InternVL ledger at limit (%)", "7", 100 * p20b_tokens("IVL", "p20b_dev2", "ledger")[1])
def p21_binary(m):
    R21 = [r for r in _rows(m, "p21_conf") if r["cond"] == "A" and r["attr"] == "material" and r["seq"] in ("S2cs", "S2sc")]
    wrong = [r for r in R21 if not r["correct"]]
    return all(r["pred"] == r["vals"]["B"]["material"] for r in wrong), float(np.mean([r["vals"]["C"]["material"] == r["vals"]["B"]["material"] for r in R21]))
for m in M4:
    ok, frac = p21_binary(m)
    flag(f"P21 {m}: every wrong split-copy material answer is B's material", True, ok, ok)
check("P21 C material = B material (%)", "58", 100 * p21_binary("IVL")[1])
_READ.clear()
for s_ in ["574 (reasoning) vs 633 (ledger)", "364 vs 385", "13\\% and\n7\\%", "58\\% of the selected rows"]:
    intex(s_)

# --------------------------------------------------------------------------------------------- P22 (amendment 33)
# Point estimates recomputed from the raw rows (results/<model>/p22_conf.jsonl), independently of analysis/p22_analysis.py;
# intervals and verdicts from results/p22_registered.json.
_READ.add("raw")
def p22(m, cond):
    by = defaultdict(dict)
    for r in _rows(m, "p22_conf"):
        if r["cond"] == cond:
            by[(r["grid"], r["t"], r["seq"])][r["iface"]] = r
    v = defaultdict(list)
    for (g, t, seq), d in by.items():
        if seq in ("S2cs", "S2sc"):
            v["B_sep"].append(float(d["C"]["correct"] and d["S"]["correct"]))
            v["J2f"].append((d["TFcs"]["correct"] + d["TFsc"]["correct"]) / 2)
            v["JX"].append((d["TXcs"]["correct"] + d["TXsc"]["correct"]) / 2)
            v["J9"].append(float(d["J9"]["correct"]))
        if seq == "S1c":   # colour copied: the shape is unchanged
            v["S1c_shape_alone"].append(float(d["S"]["correct"]))
            v["S1c_shape_field"].append(np.mean([d[o]["correct%d" % (d[o]["order"].index("shape") + 1)] for o in ("TFcs", "TFsc")]))
    out = {k: float(np.mean(x)) for k, x in v.items()}
    out["Delta1"], out["Delta2"], out["DX"] = out["J2f"] - out["J9"], out["B_sep"] - out["J2f"], out["JX"] - out["J2f"]
    return out
_p22 = {(m, c): p22(m, c) for m in ("IVL", "GEM") for c in ("L", "A")}
for (m, c), txt in ((("IVL", "L"), "0.59 0.84 0.25 +0.59 -0.25 +0.03 0.63 0.99"), (("GEM", "L"), "0.89 0.87 0.07 +0.79 +0.02 +0.00 1.00 1.00"),
                    (("IVL", "A"), "0.30 0.43 0.11 +0.32"), (("GEM", "A"), "0.57 0.64 0.07 +0.57")):
    for k, t in zip(("B_sep", "J2f", "J9", "Delta1", "Delta2", "DX", "S1c_shape_alone", "S1c_shape_field"), txt.split()):
        check(f"P22 {m} {c} {k}", t, _p22[(m, c)][k])
_READ.clear()
P22J = json.load(open("results/p22_registered.json"))
for m, key, lo, hi in (("IVL", "Delta1", "+0.55", "+0.63"), ("GEM", "Delta1", "+0.76", "+0.82"), ("IVL", "Delta2", "-0.29", "-0.21"),
                       ("GEM", "Delta2", "-0.00", "+0.05")):
    _READ.add("summary"); check(f"P22 {m} L {key} lower", lo, P22J[f"{MOD[m]}|L"][key][1])
    _READ.add("summary"); check(f"P22 {m} L {key} upper", hi, P22J[f"{MOD[m]}|L"][key][2])
_READ.add("summary"); check("P22 InternVL K split", "-0.14", P22J[f"{MOD['IVL']}|L"]["K_split"][0])
_READ.add("summary"); check("P22 Gemma K split", "-0.03", P22J[f"{MOD['GEM']}|L"]["K_split"][0])
for m, h, v in (("IVL", "H33a", "JOINT-CODE COST"), ("GEM", "H33a", "JOINT-CODE COST"), ("GEM", "H33b", "NO ONE-RESPONSE COST"),
                ("IVL", "H33b", "INCONCLUSIVE"), ("GEM", "H33c", "INDEPENDENT FIELDS")):
    _READ.add("summary"); flag(f"P22 {m} {h}", v, P22J[f"{MOD[m]}|L"][h], P22J[f"{MOD[m]}|L"][h].startswith(v))
for s_ in ["$+0.59$ [$+0.55$, $+0.63$] in InternVL, $+0.79$ [$+0.76$, $+0.82$] in Gemma", "0.84 (InternVL) and 0.87 (Gemma) of\ntwo-field responses, against 0.59 and 0.89",
           "0.25 and 0.07 for the tile code", "two fields 0.43 and 0.64, separate questions 0.30 and 0.57, tile code 0.11 and 0.07",
           "two fields 0.43 / 0.64, separate questions 0.30 / 0.57, tile code 0.11 / 0.07 (InternVL / Gemma; H33a $+0.32$ and $+0.57$; the 7B $+0.43$)"]:   # 15 Oct: sentence extended with the 7B
    intex(s_)

P23J = json.load(open("results/p23_registered.json"))
P23A = json.load(open("results/p23_addendum.json"))
# --------------------------------------------------------------------------------------------- P23 scenes (amendment 34)
# Behaviour rates from the raw rows (results/<model>/p23_behaviour_conf.jsonl); route estimates from the registered summary.
_READ.add("raw")
def p23b(m, seq, col="at_b"):
    rr = [r for r in _rows(m, "p23_behaviour_conf") if r["cond"] == "A" and r["seq"] == seq and r["feat"] == "color"]
    return float(np.mean([bool(r[col]) for r in rr]))
check("P23 InternVL shape exchange: colour = partner's", "0.64", p23b("IVL", "X1u"))
check("P23 InternVL mention only: colour = partner's", "0.01", p23b("IVL", "M1"))
check("P23 Gemma shape exchange: colour = partner's", "0.03", p23b("GEM", "X1u"))
_READ.clear()
_P23M = [m for m in M4 if MOD[m] in P23J and "B_split_follow" in P23J[MOD[m]]]
_sf = [P23J[MOD[m]]["B_split_follow"][f][0] for m in _P23M for f in ("color", "shape")]
_READ.add("summary"); check("P23 split following min (models with data)", "+0.53", min(_sf))
_READ.add("summary"); check("P23 split following max (models with data)", "+0.95", max(_sf))
for m, key, sub, t in (("IVL", "C_profile_none", "correct", "0.91"), ("IVL", "C_profile_sf", "correct", "0.17"),
                       ("GEM", "C_profile_none", "correct", "0.90"), ("GEM", "C_profile_sf", "correct", "0.11"),
                       ("GEM", "C_profile_sf", "content", "0.43"), ("IVL", "C_profile_sf", "content", "0.17")):
    _READ.add("summary"); check(f"P23 {m} {key} {sub}", t, P23J[MOD[m]][key][sub])
for m, key, t in (("IVL", "C_location", "+0.20"), ("GEM", "C_location", "+0.07"), ("IVL", "C_swap_tagfollow_s0", "-0.21"),
                  ("GEM", "C_swap_tagfollow_s0", "-0.16"), ("IVL", "C_A0", "+0.08"), ("GEM", "C_A0", "+0.13"),
                  ("IVL", "B_intrusion", "+0.63"), ("GEM", "B_intrusion", "+0.01")):
    _READ.add("summary"); check(f"P23 {m} {key}", t, P23J[MOD[m]][key][0])
_READ.add("summary"); check("P23 InternVL H34h lower", "+0.56", P23J[MOD["IVL"]]["B_intrusion"][1])
_READ.add("summary"); check("P23 InternVL H34h upper", "+0.69", P23J[MOD["IVL"]]["B_intrusion"][2])
_READ.add("summary"); check("P23 Gemma H34h lower", "-0.02", P23J[MOD["GEM"]]["B_intrusion"][1])
_READ.add("summary"); check("P23 Gemma H34h upper", "+0.04", P23J[MOD["GEM"]]["B_intrusion"][2])
for m, key, t in (("GEM", "H34j_SK", "+0.09"), ("GEM", "H34j_SK", "+0.085"), ("IVL", "H34j_SK", "+0.10"), ("IVL", "H34i_IR_C_s0", "+0.48"),
                  ("GEM", "H34i_IR_C_s0", "+0.08"), ("GEM", "IR_C_s2cs", "+0.14")):
    _READ.add("summary"); check(f"P23 addendum {m} {key} ({t})", t, P23A[MOD[m]][key][0])
_READ.add("summary"); check("P23 Gemma H34i lower", "-0.04", P23A[MOD["GEM"]]["H34i_IR_C_s0"][1])
_READ.add("summary"); check("P23 Gemma H34i upper", "+0.20", P23A[MOD["GEM"]]["H34i_IR_C_s0"][2])
for s_ in [
           "on fresh scenes $+0.53$ to\n$+0.95$"]:
    intex(s_)

# --------------------------------------------------------------------------------------------- P24 (amendment 35)
# Recomputed from the raw rows (results/<model>/p24_conf.jsonl), independently of analysis/p24_analysis.py.
_READ.add("raw")
def p24(m, cond):
    by = defaultdict(dict)
    for r in _rows(m, "p24_conf"):
        if r["cond"] == cond:
            by[(r["grid"], r["t"], r["seq"])][r["iface"]] = r
    out = defaultdict(list)
    for (g, t, seq), d in by.items():
        if seq not in ("X1c", "X1s", "M2"):
            continue
        for u in (("shape", "color"), ("color", "shape")) if seq == "M2" else ((("shape", "color"),) if seq == "X1c" else (("color", "shape"),)):
            un, mv = u
            partner = d["C"]["svals"][1] if un == "shape" else d["C"]["cvals"][1]   # b's value of the untouched feature
            single = d["S" if un == "shape" else "C"]
            fields = []
            for o in ("TFcs", "TFsc"):
                r = d[o]
                k = r["order"].index(un) + 1
                fields.append((float(r[f"pred{k}"] == partner), k == 1, float(r[f"correct{3 - k}"])))
            key = "M2" if seq == "M2" else "X"
            out[key + "_single"].append(float(single["pred"] == partner))
            out[key + "_field"].append(np.mean([f[0] for f in fields]))
            out[key + "_first"] += [f[0] for f in fields if f[1]]
            out[key + "_second"] += [f[0] for f in fields if not f[1]]
            out[key + "_mv_single"].append(float(d["C" if mv == "color" else "S"]["correct"]))
            out[key + "_mv_field"].append(np.mean([f[2] for f in fields]))
    v = {k: float(np.mean(x)) for k, x in out.items()}
    v["D"] = (v["X_single"] - v["X_field"]) - (v["M2_single"] - v["M2_field"])
    return v
_p24 = {(m, c): p24(m, c) for m in ("IVL", "GEM") for c in ("L", "A")}
for (m, c), txt in ((("IVL", "L"), "0.443 0.244 0.026 0.015 +0.19 0.64 0.74 0.23 0.26"),
                    (("GEM", "L"), "0.143 0.040 0.000 0.001 +0.10 0.88 0.85 0.078 0.001"),
                    (("GEM", "A"), "0.083 0.093 0.019 0.015 -0.01"),
                    (("IVL", "A"), "0.30 0.21 0.21 0.13 +0.01")):
    keys = ("X_single", "X_field", "M2_single", "M2_field", "D", "X_mv_single", "X_mv_field", "X_first", "X_second")
    for k, t in zip(keys, txt.split()):
        check(f"P24 {m} {c} {k}", t, _p24[(m, c)][k])
for i, m in enumerate(M4):   # Table 3 row "asked as a field" (P24, labelled text): alone -> field, from the raw rows
    cell = T3["asked as a field\\reg"][i]
    if cell.startswith("\\TBD"):
        flag(f"Table 3 P24 {m} pending", "pending", cell, True)
    elif cell != "n.c.":
        a_, b_ = cell.split("^")[0].split("\\to")
        check(f"Table 3 P24 {m} alone", a_.replace(".", "0.", 1), p24(m, "L")["X_single"])
        check(f"Table 3 P24 {m} field", b_.replace(".", "0.", 1), p24(m, "L")["X_field"])
_p247 = {c: p24("7B", c) for c in ("L", "A")}
for c, txt in (("L", "0.131 0.254 0.000 0.008 -0.12 0.23 0.36 0.29 0.22"), ("A", "0.093 0.161 0.018 0.039 -0.05")):
    keys = ("X_single", "X_field", "M2_single", "M2_field", "D", "X_mv_single", "X_mv_field", "X_first", "X_second")
    for k, t in zip(keys, txt.split()):
        check(f"P24 7B {c} {k}", t, _p247[c][k])
_READ.clear()
P24J = json.load(open("results/p24_registered.json"))
for m, c, lo, hi in (("IVL", "L", "+0.14", "+0.23"), ("GEM", "L", "+0.08", "+0.13"), ("GEM", "A", "-0.03", "+0.00")):
    _READ.add("summary"); check(f"P24 {m} {c} D lower", lo, P24J[f"{MOD[m]}|{c}"]["D"][1])
    _READ.add("summary"); check(f"P24 {m} {c} D upper", hi, P24J[f"{MOD[m]}|{c}"]["D"][2])
for c, lo, hi in (("L", "-0.15", "-0.09"), ("A", "-0.07", "-0.02")):
    _READ.add("summary"); check(f"P24 7B {c} D lower", lo, P24J[f"{MOD['7B']}|{c}"]["D"][1])
    _READ.add("summary"); check(f"P24 7B {c} D upper", hi, P24J[f"{MOD['7B']}|{c}"]["D"][2])
    _READ.add("summary"); flag(f"P24 7B {c} verdict", "INCONCLUSIVE", P24J[f"{MOD['7B']}|{c}"]["H35a"], P24J[f"{MOD['7B']}|{c}"]["H35a"] == "INCONCLUSIVE")
flag("P24 32B: no confirmation (gate failed)", "absent", f"{MOD['32B']}|L" in P24J, f"{MOD['32B']}|L" not in P24J)
if os.path.exists("logs/p24_gate_qwen2.5-vl-32b-4bit.txt"):   # logs are local (not in git or the package)
    _g32 = open("logs/p24_gate_qwen2.5-vl-32b-4bit.txt").read()
    flag("P24 32B gate L failed", "FAIL", "FAIL" in _g32.split("GATE L:")[1][:6], "FAIL" in _g32.split("GATE L:")[1][:6])
intex("(0.25 vs.\\ 0.13; $-0.12$ [$-0.15$, $-0.09$])")
for m, c, verdict in (("IVL", "L", "FIELD REMOVES"), ("GEM", "L", "FIELD REMOVES"), ("GEM", "A", "NO DIFFERENCE")):
    _READ.add("summary"); flag(f"P24 {m} {c} verdict", verdict, P24J[f"{MOD[m]}|{c}"]["H35a"], P24J[f"{MOD[m]}|{c}"]["H35a"] == verdict)
for s_ in ["from 0.44 to 0.24 in InternVL and from 0.14 to 0.04 in Gemma", "control:\n$+0.19$ [$+0.14$, $+0.23$] and $+0.10$ [$+0.08$, $+0.13$]",
           # 15 Oct: "changes little" corrected after the review
           "(0.64 to 0.74) and with a slight decline in Gemma (0.88 to 0.85)", "(0.08 vs.\\ 0.09)"]:
    intex(s_)

# --------------------------------------------------------------------------------------------- P23 arm G shares
# Recomputed from the raw rows (results/<model>/p23g_routes_conf.jsonl; whole-copy source s0 at L*).
_READ.add("raw")
def p23g(m, ov, clean):
    rr = [r for r in _rows(m, "p23g_routes_conf") if r["stype"] == "s0" and r["overlay"] == ov and r["layer"] == r["lstar"]]
    if clean:
        rr = [r for r in rr if r["src_pos"] != r["own_pos"] and (ov == "aligned" or r["name_pos"] != r["own_pos"])]
    return {k: float(np.mean([bool(r[k]) for r in rr])) for k in ("at_src_pos", "at_name_pos", "at_content")}
check("P23 arm G InternVL position share (deranged, clean)", "0.46", p23g("IVL", "permuted", True)["at_src_pos"])
check("P23 arm G InternVL name share (deranged, clean)", "0.05", p23g("IVL", "permuted", True)["at_name_pos"])
check("P23 arm G Gemma value share (aligned)", "0.53", p23g("GEM", "aligned", False)["at_content"])
check("P23 arm G Gemma value share (deranged)", "0.51", p23g("GEM", "permuted", False)["at_content"])
_READ.clear()
P23J = json.load(open("results/p23_registered.json"))
P23A = json.load(open("results/p23_addendum.json"))
for i, m in enumerate(M4):   # Table 3 row "over-update" in CLEVR (P23, H34h), from the registered summary
    cell = T3["over-update\\reg"][i]
    if cell.startswith("\\TBD"):
        flag(f"Table 3 H34h {m} pending", "pending", cell, True)
    else:
        _READ.add("summary"); check(f"Table 3 H34h {m}", cell.split("^")[0].replace("+.", "+0.").replace("-.", "-0."), P23J[MOD[m]]["B_intrusion"][0])
        _READ.add("summary"); flag(f"Table 3 H34h {m} mark", "x" if "times" in cell else "", P23J[MOD[m]]["H34h"],
                                   ("times" in cell) == (P23J[MOD[m]]["H34h"] != "INTRUSION"))
_READ.add("summary"); check("P23 H34f InternVL", "+0.28", P23J[MOD["IVL"]]["G_PN_s0"][0])
_READ.add("summary"); check("P23 H34f Gemma", "-0.06", P23J[MOD["GEM"]]["G_PN_s0"][0])
_READ.add("summary"); check("P23 H34f Gemma lower", "-0.13", P23J[MOD["GEM"]]["G_PN_s0"][1])
_READ.add("summary"); check("P23 H34f Gemma upper", "+0.01", P23J[MOD["GEM"]]["G_PN_s0"][2])
_READ.add("summary"); check("P23 aligned gate InternVL", "+0.46", P23J[MOD["IVL"]]["G_gate_A0"][0])
_READ.add("summary"); check("P23 aligned gate Gemma", "+0.15", P23J[MOD["GEM"]]["G_gate_A0"][0])
_READ.add("summary"); check("P23 control damage deranged Gemma", "0.86", P23J[MOD["GEM"]]["G_damage_sf"][0])
_READ.add("summary"); check("P23 control damage aligned Gemma", "0.67", P23J[MOD["GEM"]]["G_damage_sf_aligned"][0])
_READ.add("summary"); check("P23 control damage deranged InternVL", "0.83", P23J[MOD["IVL"]]["G_damage_sf"][0])
_READ.add("summary"); check("P23 control damage aligned InternVL", "0.33", P23J[MOD["IVL"]]["G_damage_sf_aligned"][0])
_READ.add("summary"); check("P23 H34k Gemma", "+0.06", P23A[MOD["GEM"]]["H34k_IR_G"][0])
_READ.add("summary"); check("P23 H34k InternVL", "+0.17", P23A[MOD["IVL"]]["H34k_IR_G"][0])
_rbmin = min(P23J[MOD[m]]["G_readback"] for m in ("IVL", "GEM"))
_READ.add("summary"); flag("P23 arm G readback >= 0.98 (primary)", ">= 0.98", round(_rbmin, 4), _rbmin >= 0.98)
intex("(readback $\\ge 0.98$)")

# 32B (secondary model; amendment 34, addendum 34c): arm G and scene numbers in the text
_READ.add("raw")
check("P23 arm G 32B position share (deranged, clean)", "0.39", p23g("32B", "permuted", True)["at_src_pos"])
check("P23 arm G 32B name share (deranged, clean)", "0.09", p23g("32B", "permuted", True)["at_name_pos"])
check("P23 32B shape exchange: colour = partner's", "0.32", p23b("32B", "X1u"))
check("P23 32B mention only: colour = partner's", "0.00", p23b("32B", "M1"))
_READ.clear()
J3 = P23J[MOD["32B"]]
for key, i, t in (("G_PN_s0", 0, "+0.17"), ("G_PN_s0", 1, "+0.10"), ("G_PN_s0", 2, "+0.24"), ("G_gate_A0", 0, "+0.36"),
                  ("G_damage_sf", 0, "0.90"), ("G_damage_sf_aligned", 0, "0.53"), ("B_intrusion", 0, "+0.33"), ("B_intrusion", 1, "+0.27"),
                  ("B_intrusion", 2, "+0.38"), ("C_location", 0, "+0.24"), ("C_swap_tagfollow_s0", 0, "-0.25"), ("C_A0", 0, "+0.14")):
    _READ.add("summary"); check(f"P23 32B {key}[{i}]", t, J3[key][i])
for sub, t in (("none", "0.94"), ("sf", "0.16")):
    _READ.add("summary"); check(f"P23 32B profile {sub} correct", t, J3[f"C_profile_{sub}"]["correct"])
_READ.add("summary"); check("P23 32B source value (sf)", "0.18", J3["C_profile_sf"]["content"])
A3 = P23A[MOD["32B"]]
for key, i, t in (("H34j_SK", 0, "+0.10"), ("H34j_SK", 1, "+0.05"), ("H34j_SK", 2, "+0.16"), ("H34i_IR_C_s0", 0, "+0.03"),
                  ("H34i_IR_C_s0", 1, "-0.06"), ("H34i_IR_C_s0", 2, "+0.13"), ("H34k_IR_G", 0, "+0.03"), ("H34k_IR_G", 1, "-0.01"),
                  ("H34k_IR_G", 2, "+0.06")):
    _READ.add("summary"); check(f"P23 32B addendum {key}[{i}]", t, A3[key][i])
for h, v in (("H34f", "POSITION"), ("H34h", "INTRUSION")):
    _READ.add("summary"); flag(f"P23 32B {h}", v, J3[h], J3[h] == v)
for h, v in (("H34j", "SHAPE-KEYED"), ("H34i", "NOT SHOWN"), ("H34k", "NOT SHOWN")):
    _READ.add("summary"); flag(f"P23 32B {h}", v, A3[h], A3[h].startswith(v))
for s_ in [
           "the 32B 0.32 ($+0.33$ [$+0.27$, $+0.38$])"]:
    intex(s_)

# 7B (secondary model) and four-model ranges in the scene paragraph (amendment 34; addenda 34a, 34b)
_READ.add("raw")
check("P23 arm G 7B position share (deranged, clean)", "0.48", p23g("7B", "permuted", True)["at_src_pos"])
check("P23 arm G 7B name share (deranged, clean)", "0.08", p23g("7B", "permuted", True)["at_name_pos"])
check("P23 7B shape exchange: colour = partner's", "0.07", p23b("7B", "X1u"))
check("P23 7B mention only: colour = partner's", "0.01", p23b("7B", "M1"))
_READ.clear()
J7, A7 = P23J[MOD["7B"]], P23A[MOD["7B"]]
for key, i, t in (("G_PN_s0", 0, "+0.29"), ("G_PN_s0", 1, "+0.22"), ("G_PN_s0", 2, "+0.36"), ("G_gate_A0", 0, "+0.62"),
                  ("G_damage_sf", 0, "0.88"), ("G_damage_sf_aligned", 0, "0.39"), ("B_intrusion", 0, "+0.06"), ("B_intrusion", 1, "+0.03"),
                  ("B_intrusion", 2, "+0.09"), ("C_location", 0, "+0.25"), ("C_swap_tagfollow_s0", 0, "-0.34"), ("C_A0", 0, "+0.17")):
    _READ.add("summary"); check(f"P23 7B {key}[{i}]", t, J7[key][i])
for key, i, t in (("H34i_IR_C_s0", 0, "+0.12"), ("H34i_IR_C_s0", 1, "+0.03"), ("H34i_IR_C_s0", 2, "+0.21"), ("H34j_SK", 0, "+0.12"),
                  ("H34j_SK", 1, "+0.07"), ("H34j_SK", 2, "+0.17"), ("H34k_IR_G", 0, "-0.03"), ("H34k_IR_G", 1, "-0.05"), ("H34k_IR_G", 2, "-0.01")):
    _READ.add("summary"); check(f"P23 7B addendum {key}[{i}]", t, A7[key][i])
for h, v in (("H34f", "POSITION"), ("H34h", "INTRUSION")):
    _READ.add("summary"); flag(f"P23 7B {h}", v, J7[h], J7[h] == v)
for h, v in (("H34i", "ROLE POINTER"), ("H34j", "SHAPE-KEYED"), ("H34k", "NOT SHOWN")):
    _READ.add("summary"); flag(f"P23 7B {h}", v, A7[h], A7[h].startswith(v))
_rng = lambda key, sub=None: [(P23J[MOD[m]][key][sub] if sub else P23J[MOD[m]][key][0]) for m in M4]
for name, vals, lo, hi in (("control none correct", _rng("C_profile_none", "correct"), "0.90", "0.94"),
                           ("control sf correct", _rng("C_profile_sf", "correct"), "0.11", "0.17"),
                           ("location", _rng("C_location"), "+0.07", "+0.25"), ("tag-following", _rng("C_swap_tagfollow_s0"), "-0.34", "-0.16"),
                           ("address A0", _rng("C_A0"), "+0.08", "+0.17")):
    _READ.add("summary"); check(f"P23 scene range {name} min", lo, min(vals))
    _READ.add("summary"); check(f"P23 scene range {name} max", hi, max(vals))
_cv = [P23J[MOD[m]]["C_profile_sf"]["content"] for m in ("IVL", "7B", "32B")]
_READ.add("summary"); check("P23 source value min (not Gemma)", "0.12", min(_cv)); _READ.add("summary"); check("P23 source value max (not Gemma)", "0.18", max(_cv))
_sk = [P23A[MOD[m]]["H34j_SK"][0] for m in ("GEM", "7B", "32B")]
_READ.add("summary"); check("P23 shape key min (prospective)", "+0.09", min(_sk)); _READ.add("summary"); check("P23 shape key max (prospective)", "+0.12", max(_sk))
# TMLR revision: the P23 scene numbers (main text of the WACV version) now appear only in the appendix
for s_ in ["(0.48 vs.\\ 0.08, $+0.29$ [$+0.22$, $+0.36$]; 0.39 vs.\\ 0.09, $+0.17$ [$+0.10$, $+0.24$])",
           "the 7B 0.07 ($+0.06$ [$+0.03$, $+0.09$])", "(H34e,\n$+0.20$, $+0.07$, $+0.25$, $+0.24$)",
           "(tag-following $-0.21$,\n$-0.16$, $-0.34$, $-0.25$)"]:
    intex(s_)
# P22, 7B (secondary): from the raw rows
_READ.add("raw")
_p7 = p22("7B", "L"); _p7a = p22("7B", "A")
for k, t in (("J2f", "0.65"), ("B_sep", "0.22"), ("J9", "0.08"), ("Delta1", "+0.57"), ("Delta2", "-0.43"), ("S1c_shape_alone", "0.60")):
    check(f"P22 7B L {k}", t, _p7[k])
check("P22 7B A Delta1", "+0.43", _p7a["Delta1"])
def _s1c_order(m):
    by = defaultdict(dict)
    for r in _rows(m, "p22_conf"):
        if r["cond"] == "L" and r["seq"] == "S1c" and r["iface"] in ("TFcs", "TFsc"):
            by[r["iface"]][(r["grid"], r["t"])] = r
    after = np.mean([r["correct2"] for r in by["TFcs"].values()])    # colour first, shape second
    before = np.mean([r["correct1"] for r in by["TFsc"].values()])   # shape first
    return float(after), float(before)
_a7, _b7 = _s1c_order("7B")
check("P22 7B S1c shape field after colour", "0.94", _a7); check("P22 7B S1c shape field before colour", "0.52", _b7)
_READ.clear()
_R7 = P22J[f"{MOD['7B']}|L"]
for key, i, t in (("Delta1", 1, "+0.54"), ("Delta1", 2, "+0.60"), ("K_split", 0, "-0.14")):
    _READ.add("summary"); check(f"P22 7B {key}[{i}]", t, _R7[key][i])
_READ.add("summary"); flag("P22 7B H33a", "JOINT-CODE COST", _R7["H33a"], _R7["H33a"].startswith("JOINT-CODE COST"))
intex("the 7B $+0.57$ [$+0.54$, $+0.60$]")

# --------------------------------------------------------------------------------------------- text snippets
for s in ["$+0.218$ [$+0.180$, $+0.260$]", "0.40\nto 0.58", "(0.37 to 0.61)", "(0.29 to 0.50 in\ntext", "0.09 to 0.40 with images", "0.44 to 0.79",
          "0.00 to 0.15", "$+0.23$ to $+0.45$", "$+0.44$ to $+0.65$", "$+0.40$ to $+0.68$", "$+0.28$ to\n$+0.48$",
          "0.53--0.73", "0.00--0.04", "$+0.21$ to $+0.63$", "(0.94 to 1.00)", "(0.89\nto 1.00)", "0.25--0.79", "(0.02 to 0.33)",
          "(0.01 to 0.07)", "0.22 to 0.40 of the time", "$+0.11$ to $+0.29$", "0.6--0.8 of depth", "at most 0.002", "($+0.14$ above"]:
    intex(s)

# --------------------------------------------------------------------------------------------- P25 (TMLR revision)
_P25 = {p["pair"]: p for p in json.load(open("data/clevr/p25_pairs.json"))["pairs"]}


def _p25_raw(m):
    """Shares of patched answers at the tagged / nearest / role object and the source's answer, recomputed from rows."""
    G = defaultdict(dict)
    for line in open(f"{R}/{MOD[m]}/p25_routes_conf.jsonl"):
        r = json.loads(line)
        if r.get("stype") in ("s0", "sf"):
            G[(r["pair"], r["dir"])][r["stype"]] = r
    out = {}
    for sub in ("all", "incongruent"):
        cnt = defaultdict(float); n = 0
        for (pid, d), g in G.items():
            p = _P25[pid]
            if sub != "all" and p["cond"] != sub:
                continue
            T = p["members"][1 if d == "01" else 0]
            col = lambda i: T["objects"][i]["color"]
            n += 1
            for st in ("s0", "sf"):
                v = g[st]["pred"]
                cnt[(st, "name")] += v == col(T["roles"]["b"]); cnt[(st, "pos")] += v == col(T["pos_as_target"])
                cnt[(st, "role")] += v == col(T["roles"]["e"]); cnt[(st, "content")] += v == g[st]["s_pred"]
        out[sub] = {k: c / n for k, c in cnt.items()}
    return out


_p25m = [m for m in ("IVL", "7B", "32B", "GEM") if os.path.exists(f"{R}/{MOD[m]}/p25_summary.json")]
_PR = {m: _p25_raw(m) for m in _p25m}
_PS = {m: json.load(open(f"{R}/{MOD[m]}/p25_summary.json")) for m in _p25m}
for m in _p25m:
    _n0 = _PR[m]["incongruent"][("s0", "name")] - _PR[m]["incongruent"][("sf", "name")]
    check(f"P25 {m} H36a estimate (raw)", f"{_PS[m]['H36a']['est']:+.3f}", _n0)
    for st in ("s0", "sf"):
        for k in ("name", "pos", "role", "content"):
            check(f"P25 {m} {st} {k} share (raw vs summary)", f"{_PS[m]['descriptive']['all'][st][k]:.3f}", _PR[m]["all"][(st, k)])
if "IVL" in _p25m:
    check("P25 IVL H36a", "-0.04", _PR["IVL"]["incongruent"][("s0", "name")] - _PR["IVL"]["incongruent"][("sf", "name")])
    _READ.add("summary"); check("P25 IVL H36a lo", "-0.09", _PS["IVL"]["H36a"]["lo"]); _READ.add("summary"); check("P25 IVL H36a hi", "+0.01", _PS["IVL"]["H36a"]["hi"])
    check("P25 IVL role s0", "0.56", _PR["IVL"]["all"][("s0", "role")]); check("P25 IVL role sf", "0.20", _PR["IVL"]["all"][("sf", "role")])
    check("P25 IVL pos s0", "0.15", _PR["IVL"]["all"][("s0", "pos")]); check("P25 IVL pos sf", "0.12", _PR["IVL"]["all"][("sf", "pos")])
    for k, t in (("role", "+0.33"), ("shape", "+0.10")):
        _READ.add("summary"); check(f"P25 IVL H36c {k}", t, _PS["IVL"]["H36c"][k]["est"])
    _READ.add("summary"); check("P25 IVL role lo", "+0.07", _PS["IVL"]["H36c"]["role"]["lo"]); _READ.add("summary"); check("P25 IVL role hi", "+0.57", _PS["IVL"]["H36c"]["role"]["hi"])
    _READ.add("summary"); check("P25 IVL H36b", "-0.04", _PS["IVL"]["H36b"]["est"])
if "7B" in _p25m:
    check("P25 7B H36a", "-0.01", _PR["7B"]["incongruent"][("s0", "name")] - _PR["7B"]["incongruent"][("sf", "name")])
    _READ.add("summary"); check("P25 7B H36a lo", "-0.06", _PS["7B"]["H36a"]["lo"]); _READ.add("summary"); check("P25 7B H36a hi", "+0.05", _PS["7B"]["H36a"]["hi"])
    check("P25 7B pos s0", "0.35", _PR["7B"]["all"][("s0", "pos")]); check("P25 7B pos sf", "0.12", _PR["7B"]["all"][("sf", "pos")])
    check("P25 7B role sf", "0.18", _PR["7B"]["all"][("sf", "role")])
    for k, t in (("shape", "+0.17"), ("size", "+0.12"), ("material", "+0.16")):
        _READ.add("summary"); check(f"P25 7B H36c {k}", t, _PS["7B"]["H36c"][k]["est"])
    _READ.add("summary"); check("P25 7B H36b", "-0.02", _PS["7B"]["H36b"]["est"])
if "GEM" in _p25m:
    check("P25 GEM H36a", "+0.005", _PR["GEM"]["incongruent"][("s0", "name")] - _PR["GEM"]["incongruent"][("sf", "name")])
    _READ.add("summary"); check("P25 GEM H36a lo", "-0.045", _PS["GEM"]["H36a"]["lo"]); _READ.add("summary"); check("P25 GEM H36a hi", "+0.060", _PS["GEM"]["H36a"]["hi"])
    check("P25 GEM content s0", "0.42", _PR["GEM"]["all"][("s0", "content")])
    check("P25 GEM pos s0", "0.11", _PR["GEM"]["all"][("s0", "pos")]); check("P25 GEM pos sf", "0.07", _PR["GEM"]["all"][("sf", "pos")])
    _READ.add("summary"); check("P25 GEM H36c shape", "+0.08", _PS["GEM"]["H36c"]["shape"]["est"])
    _READ.add("summary"); check("P25 GEM H36b", "+0.06", _PS["GEM"]["H36b"]["est"])
if "32B" in _p25m:
    check("P25 32B H36a", "-0.06", _PR["32B"]["incongruent"][("s0", "name")] - _PR["32B"]["incongruent"][("sf", "name")])
    _READ.add("summary"); check("P25 32B H36a lo", "-0.12", _PS["32B"]["H36a"]["lo"]); _READ.add("summary"); check("P25 32B H36a hi", "-0.01", _PS["32B"]["H36a"]["hi"])
    _READ.add("summary"); flag("P25 32B H36a verdict", "NO NAME TRANSFER", _PS["32B"]["H36a"]["verdict"], _PS["32B"]["H36a"]["verdict"] == "NO NAME TRANSFER")
    check("P25 32B pos s0", "0.30", _PR["32B"]["all"][("s0", "pos")]); check("P25 32B pos sf", "0.09", _PR["32B"]["all"][("sf", "pos")])
    for k, t in (("shape", "+0.20"), ("size", "+0.10"), ("material", "+0.12"), ("pos", "+0.14")):
        _READ.add("summary"); check(f"P25 32B H36c {k}", t, _PS["32B"]["H36c"][k]["est"])
    _READ.add("summary"); check("P25 32B pos lo", "-0.00", _PS["32B"]["H36c"]["pos"]["lo"]); _READ.add("summary"); check("P25 32B pos hi", "+0.27", _PS["32B"]["H36c"]["pos"]["hi"])
    _READ.add("summary"); check("P25 32B H36b", "+0.08", _PS["32B"]["H36b"]["est"])
    _READ.add("summary"); check("P25 readback max", "0.95", max(_PS[m]["readback"] for m in _p25m)); _READ.add("summary"); check("P25 readback min", "0.93", min(_PS[m]["readback"] for m in _p25m))
    _READ.add("summary"); check("P25 s0 source max", "0.96", max(_PS[m]["s0_source_acc"] for m in _p25m)); _READ.add("summary"); check("P25 s0 source min", "0.92", min(_PS[m]["s0_source_acc"] for m in _p25m))
_READ.add("summary"); check("P25 shape max over models", "+0.20", max(_PS[m]["H36c"]["shape"]["est"] for m in _p25m))
_READ.add("summary"); check("P25 shape min over models", "+0.08", min(_PS[m]["H36c"]["shape"]["est"] for m in _p25m))
for m in _p25m:
    _READ.add("summary"); flag(f"P25 {m} shape PRESENT", "PRESENT", _PS[m]["H36c"]["shape"]["verdict"], _PS[m]["H36c"]["shape"]["verdict"] == "PRESENT")
for s_ in ["$-0.04$ [$-0.09$, $+0.01$] in InternVL", "$-0.01$ [$-0.06$, $+0.05$] in the 7B", "$+0.01$ [$-0.05$, $+0.06$] in Gemma",
           "(0.56 of patched answers, against 0.20 under the control)", "(0.35 vs.\\ 0.12 and 0.30 vs.\\ 0.09)",
           "0.42 of its patched answers", "$-0.06$ [$-0.12$, $-0.01$] in the 32B", "(regression, $+0.08$ to $+0.20$)",
           "(largest: the 32B, $+0.14$ [$-0.00$, $+0.27$])", "the 32B $+0.20$,", "the 32B 0.30 vs.\\ 0.09"]:
    intex(s_)

# --------------------------------------------------------------------------------------------- LVR-7B pilot (raw rows)
_LV = defaultdict(lambda: defaultdict(list))
for line in open(f"{R}/lvr-7b/esc_lvr_controls_pilot.jsonl"):
    r = json.loads(line)
    if r["family"] == "readback":
        _LV[r["arm"]]["readback"].append(r["correct"])
    else:
        _LV[r["arm"]]["stale"].append(r["pred"] == r["orig"]); _LV[r["arm"]]["acc"].append(r["correct"])
_lv = lambda a, k: float(np.mean(_LV[a][k]))
for a, st, ac, rb in (("own", "0.38", "0.09", "0.79"), ("mean", "0.37", "0.08", "0.76"), ("other", "0.41", "0.10", "0.83"),
                      ("random", "0.60", "0.07", "0.95"), ("pad", "0.66", "0.05", "0.94"), ("ko", "0.67", "0.05", "0.94"),
                      ("none", "0.66", "0.05", "0.94")):
    check(f"LVR {a} stale", st, _lv(a, "stale")); check(f"LVR {a} accuracy", ac, _lv(a, "acc")); check(f"LVR {a} readback", rb, _lv(a, "readback"))
check("LVR own - none stale", "-0.29", _lv("own", "stale") - _lv("none", "stale"))
check("LVR own - none readback", "-0.15", _lv("own", "readback") - _lv("none", "readback"))
check("LVR own - mean stale", "+0.01", _lv("own", "stale") - _lv("mean", "stale"))
_LS = summary_json(f"{R}/lvr_pilot_summary.json")["contrasts"]
for k, lo, hi in (("stale: own - none", "-0.36", "-0.20"), ("readback: own - none", "-0.22", "-0.08"), ("stale: own - mean", "-0.02", "+0.03")):
    _READ.add("summary"); check(f"LVR {k} lo", lo, _LS[k][1]); _READ.add("summary"); check(f"LVR {k} hi", hi, _LS[k][2])
for s_ in ["0.38 with it; difference $-0.29$ [$-0.36$, $-0.20$]", "(0.94 to 0.79; $-0.15$ [$-0.22$, $-0.08$])", "own minus mean $+0.01$ [$-0.02$, $+0.03$]"]:
    intex(s_)

# --------------------------------------------------------------------------------------------- error control across the paper
_FW = summary_json(f"{R}/familywise.json")
_READ.add("summary"); flag("familywise: every registered pass survives Holm", 0,
                           sum(f["nominal"] and not f["holm"] for f in _FW), all(f["holm"] for f in _FW if f["nominal"]))
_READ.add("summary"); check("familywise: number of tests", str(len(_FW)), len(_FW))

_tbd = len(re.findall(r"\\TBD\{", TEX + open("paper/table_p15.tex").read()))
print(f"pending \\TBD markers in the paper: {_tbd}" + (" (the paper is NOT final)" if _tbd else ""))
if SKIPPED:
    print(f"skipped {SKIPPED} checks that need the local attention arrays (results/*/*.npy, not distributed)")
by = Counter(c[4] for c in checks)
print(f"{sum(c[3] for c in checks)} / {len(checks)} checks pass ("
      + ", ".join(f"{by[k]} {k}" for k in ("raw", "summary", "arrays", "report", "text") if by[k]) + ")")
for f in fails:
    print("FAIL", f)
sys.exit(1 if fails else 0)
