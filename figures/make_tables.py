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
        r["KO acc"] = f"{t.loc[('none', 'none', -1), 'correct']:.2f}$\\to${t.loc[('source', 'readout', 0), 'correct']:.2f}"
        r["KO stale"] = f"{t.loc[('none', 'none', -1), 'capture']:.2f}$\\to${t.loc[('source', 'readout', 0), 'capture']:.2f}"
    else:
        r["KO acc"] = r["KO stale"] = "--"
    f = load(f"results/{m}/p3f_pointer.jsonl")
    if f is not None:
        f["layer"] = f.layer.fillna(-1).astype(int)
        z = f[(f.cond == "L_txt_labelled") & (f.keyset == "steps") & (f.layer == 0)]
        r["no steps stale"] = f"{z.capture.mean():.2f}" if len(z) else "--"
    else:
        r["no steps stale"] = "--"
    c = load(f"results/{m}/p5b_cot_labelled.jsonl")
    if c is not None:
        z = c[(c.cond == "L_txt_labelled") & (c.family == "noncancel3")]
        r["CoT stale"] = f"{z.capture.mean():.2f}"
    else:
        r["CoT stale"] = "--"
    rows.append(r)

cols = [("model", "Model"), ("A-B", "img$-$rows"), ("A-L", "img$-$lab."), ("acc L 3", "acc"), ("stale L 3", "stale"),
        ("stale A 3", "stale (img)"), ("KO acc", "acc"), ("KO stale", "stale"), ("no steps stale", "stale"),
        ("CoT stale", "stale")]
head = (r"\begin{tabular}{l rr rrr rr r r}" "\n" r"\toprule" "\n"
        r" & \multicolumn{2}{c}{format (P1)} & \multicolumn{3}{c}{3 swaps, silent} & \multicolumn{2}{c}{queried entry hidden from question}"
        r" & steps hidden & written \\" "\n"
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}\cmidrule(lr){9-9}\cmidrule(lr){10-10}" "\n"
        + " & ".join(c[1] for c in cols) + r" \\" "\n" r"\midrule" "\n")
body = "\n".join(" & ".join(r[c[0]] for c in cols) + r" \\" for r in rows)
tex = head + body + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"
open("figures/table_summary.tex", "w").write(tex)
print(tex)
