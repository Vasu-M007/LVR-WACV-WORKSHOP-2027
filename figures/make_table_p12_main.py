"""Compact P12 table for the main paper (Table 2), from results/p12_summary.json (written by analysis section p12).

The full table (figures/table_p12.tex, also the supplement's Table S3) has eight columns and only fits one column of
the main paper at about 5 pt. This version keeps the five registered outcomes per arm, drops the depth and the
where-then-what columns (both are stated in the caption), and marks only the cells whose registered rule fails, so it
fits one column at the paper's table size. Values: the largest effect over the layers where the rule passed, or over
the window if it failed (as in the full table).
Writes figures/table_p12_main.tex and paper/table_p12_main.tex (minus signs typeset).
Usage (repository root): python figures/make_table_p12_main.py"""
import json

S = json.load(open("results/p12_summary.json"))
MODELS = [("internvl3.5-8b", "InternVL"), ("qwen2.5-vl-7b", "Qwen-7B"), ("gemma3-27b-4bit", "Gemma"),
          ("qwen2.5-vl-32b-4bit", "Qwen-32B")]
FAIL = r"$^{\times}$"
rows = []
for m, name in MODELS:
    first = True
    for mode in ("code", "colour"):
        for cond in ("L_txt_labelled", "A_img_grid"):
            a = next((x for x in S if (x["model"], x["mode"], x["cond"]) == (m, mode, cond)), None)
            if a is None:
                continue
            pr, W = a["profiles"], a["window"]
            best = lambda key, col, ok: max(pr[key][str(l)][col] for l in (ok or W))
            cell = lambda v, ok: f"{v:+.2f}" + ("" if ok else FAIL)
            lbest = max(a["H12a"] or W, key=lambda l: pr["diff->minimal"][str(l)]["address"])
            rows.append(" & ".join([
                name if first else "",
                f"{'codes' if mode == 'code' else 'colour'}, {'text' if cond[0] == 'L' else 'image'}",
                cell(best("diff->minimal", "address", a["H12a"]), a["H12a"]),
                f"{pr['diff->minimal'][str(lbest)]['content']:+.2f}",
                cell(best("self->minimal", "stale", a["H12b"]), a["H12b"]),
                cell(best("same->noncancel3", "acc", a["H12c"]), a["H12c"]),
                cell(best("xdiff->minimal", "address", a["H12d"]), a["H12d"]),
            ]) + r" \\")
            first = False
G = r"@{\hspace{4pt}}"
tex = (r"\begin{tabular}{@{}l" + G + "l" + G + "r" + G + "r" + G + "r" + G + "r" + G + r"r@{}}" "\n"
       r"\toprule" "\n"
       r" & answers, & address & content & own cell & rescue & other \\" "\n"
       r"model & state & & & stale & acc. & format \\" "\n"
       r"\midrule" "\n" + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
open("figures/table_p12_main.tex", "w").write(tex)
open("paper/table_p12_main.tex", "w").write(tex.replace(" -", " $-$"))   # every negative value follows a space
print(tex)
