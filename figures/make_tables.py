"""Paper tables, generated from the result files. Writes figures/table_summary.tex (and prints it).

Usage: python figures/make_tables.py"""
import os

import numpy as np
import pandas as pd

from gridsim.stats import Boot

MODELS = [("qwen2.5-vl-32b-4bit", "Qwen2.5-VL-32B"), ("internvl3.5-8b", "InternVL3.5-8B"),
          ("qwen2.5-vl-7b", "Qwen2.5-VL-7B"), ("gemma3-27b-4bit", "Gemma-3-27B")]
P = ["minimal", "noncancel3"]


def load(path):
    if not os.path.exists(path):
        return None
    d = pd.read_json(path, lines=True)
    for c in ("correct", "capture"):
        if c in d:
            d[c] = d[c].astype(bool)
    return d


def est(v, digits=2):
    lo, hi = np.percentile(v[1:], [2.5, 97.5])
    star = r"$^\ast$" if lo > 0 or hi < 0 else ""
    return f"{v[0]:+.{digits}f}{star}"


rows = []
for m, name in MODELS:
    r = {"model": name}
    d = load(f"results/{m}/p1_labelled.jsonl")
    x = d[d["mode"] == "code"]
    B = Boot(x)
    r["A-B"] = est(B.rate("A_img_grid", P) - B.rate("B_txt_rows", P))
    r["A-L"] = est(B.rate("A_img_grid", P) - B.rate("L_txt_labelled", P))
    r["acc L 3"] = f"{B.rate('L_txt_labelled', ['noncancel3'])[0]:.2f}"
    r["stale L 3"] = f"{B.rate('L_txt_labelled', ['noncancel3'], 'capture')[0]:.2f}"
    r["stale A 3"] = f"{B.rate('A_img_grid', ['noncancel3'], 'capture')[0]:.2f}"
    k = load(f"results/{m}/p3c_knockout.jsonl")
    if k is not None:
        k["layer"] = k.layer.fillna(-1).astype(int)
        k["route"] = k.route.fillna("none")
        z = k[(k.cond == "L_txt_labelled") & (k.family == "noncancel3")]
        t = z.groupby(["cell", "route", "layer"])[["correct", "capture"]].mean()
        r["KO stale"] = f"{t.loc[('none', 'none', -1), 'capture']:.2f}$\\to${t.loc[('source', 'readout', 0), 'capture']:.2f}"
    else:
        r["KO stale"] = "--"
    s11 = load(f"results/{m}/p11_split.jsonl")   # P11a: the read-out split into code list and question (amendment 21)
    if s11 is not None:
        s11["layer"] = s11.layer.fillna(-1).astype(int)
        z = s11[s11.cond == "L_txt_labelled"].groupby(["key", "route", "layer"]).capture.mean()
        r["CL"], r["Q"] = f"{z[('q', 'codelist', 0)]:.2f}", f"{z[('q', 'question', 0)]:.2f}"
        r["no steps stale"] = f"{z[('steps', 'question', 0)]:.2f}"
    else:
        r["CL"] = r["Q"] = r["no steps stale"] = "--"
    c = load(f"results/{m}/p5b_cot_labelled.jsonl")
    if c is not None:
        z = c[(c.cond == "L_txt_labelled") & (c.family == "noncancel3")]
        r["CoT stale"] = f"{z.capture.mean():.2f}"
    else:
        r["CoT stale"] = "--"
    rows.append(r)

cols = [("model", "Model"), ("A-B", "img$-$rows"), ("A-L", "img$-$lab."), ("acc L 3", "acc"), ("stale L 3", "stale"),
        ("stale A 3", "stale (img)"), ("KO stale", "read-out"), ("CL", "code list"), ("Q", "question"),
        ("no steps stale", "from question"), ("CoT stale", "stale")]
head = (r"\begin{tabular}{l rr rrr rrr r r}" "\n" r"\toprule" "\n"
        r" & \multicolumn{2}{c}{format (P1)} & \multicolumn{3}{c}{3 swaps, silent} & \multicolumn{3}{c}{stale, queried entry hidden from}"
        r" & steps hidden & written \\" "\n"
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-10}\cmidrule(lr){11-11}" "\n"
        + " & ".join(c[1] for c in cols) + r" \\" "\n" r"\midrule" "\n")
body = "\n".join(" & ".join(r[c[0]] for c in cols) + r" \\" for r in rows)
tex = head + body + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"
open("figures/table_summary.tex", "w").write(tex)
print(tex)


# ------------------------------------------------------------------ P11a / P11b / P9c tables for the supplement (amendment 21)
def p11_table():
    arms = [("internvl3.5-8b", "InternVL", "L_txt_labelled", "text"), ("internvl3.5-8b", "InternVL", "A_img_grid", "image"),
            ("qwen2.5-vl-7b", "Qwen-7B", "L_txt_labelled", "text"), ("gemma3-27b-4bit", "Gemma", "L_txt_labelled", "text"),
            ("gemma3-27b-4bit", "Gemma", "A_img_grid", "image")]
    lines = []
    for m, name, cond, fmt in arms:
        d = load(f"results/{m}/p11_split.jsonl")
        if d is None or (d.cond == cond).sum() != 13 * 600:
            continue
        d["layer"] = d.layer.fillna(-1).astype(int)
        t = d[d.cond == cond].groupby(["key", "route", "layer"])[["correct", "capture"]].mean()
        half = int(d.layer[d.layer > 0].min())
        g = lambda k, r, l, c: f"{t.loc[(k, r, l), c]:.2f}"
        none = d[(d.cond == cond) & (d.key == "none")]
        cells = [f"{none.correct.mean():.2f}/{none.capture.mean():.2f}"]
        for r in ("codelist", "question"):
            cells.append(g("q", r, 0, "capture"))
        for r in ("codelist", "question"):
            cells.append(g("src", r, 0, "correct"))
        for r in ("codelist", "question"):
            cells.append(g("steps", r, 0, "capture"))
        cells += [g("q", "codelist", half, "capture"), g("ctl", "codelist", 0, "capture"), g("ctl", "question", 0, "capture")]
        lines.append(f"{name}, {fmt} & " + " & ".join(cells) + r" \\")
    head = (r"\begin{tabular}{@{}l c cc cc cc c cc@{}}" "\n" r"\toprule" "\n"
            r" & none & \multicolumn{2}{c}{queried hidden (stale)} & \multicolumn{2}{c}{correct hidden (acc.)} & "
            r"\multicolumn{2}{c}{steps hidden (stale)} & queried, CL & \multicolumn{2}{c}{control hidden (stale)} \\" "\n"
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){10-11}" "\n"
            r" & acc/stale & CL & Q & CL & Q & CL & Q & from $\frac12$ & CL & Q \\" "\n" r"\midrule" "\n")
    tex = head + "\n".join(lines) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"
    open("figures/table_p11.tex", "w").write(tex)
    print(tex)


if os.environ.get("P11_TABLE", "1") == "1":
    p11_table()
