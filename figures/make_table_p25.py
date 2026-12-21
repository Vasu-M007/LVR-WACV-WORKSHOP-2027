"""Table for P25 (main text): what a transplanted question state follows across scene layouts.
Reads results/<model>/p25_summary.json (analysis/p25_analysis.py) and writes paper/table_p25.tex.
Rows: the registered tag test on shape-incongruent pairs (95%) and the four regression effects (98.75%)."""
import json

MODELS = [("internvl3.5-8b", "InternVL"), ("qwen2.5-vl-7b", "7B"), ("qwen2.5-vl-32b-4bit", "32B"), ("gemma3-27b-4bit", "Gemma")]


def f(x):
    """Two decimals, half away from zero after rounding to three (the rounding used in the text and the verifier)."""
    from decimal import Decimal, ROUND_HALF_UP
    v = Decimal(str(round(abs(x), 3))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return ("$-$" if x < 0 and v != 0 else ("$-$" if x < 0 else "+")) + f"{v:.2f}"


def cell(d, bold):
    s = f"{f(d['est'])} [{f(d['lo'])}, {f(d['hi'])}]"
    return f"\\textbf{{{s}}}" if bold else s


S = {m: json.load(open(f"results/{m}/p25_summary.json")) for m, _ in MODELS}
rows = [r"\begin{tabular}{@{}l cccc@{}}", r"\toprule",
        " & " + " & ".join(n for _, n in MODELS) + r" \\", r"\midrule",
        r"\multicolumn{5}{@{}l}{\emph{Answers at the tagged object, copying minus control source (shape-incongruent pairs; 95\%)}} \\",
        "tag & " + " & ".join(cell(S[m]["H36a"], S[m]["H36a"]["verdict"] == "NAME TRANSFERS") for m, _ in MODELS) + r" \\",
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\emph{Separate effects on how often a target object is named (regression; 98.75\%)}} \\"]
for k, lab in (("name", "carries the source object's tag"), ("pos", "nearest to the source object's position"),
               ("shape", "has the source object's shape"), ("role", "is what the target's instruction copies from")):
    rows.append(lab + " & " + " & ".join(cell(S[m]["H36c"][k], S[m]["H36c"][k]["verdict"] == "PRESENT") for m, _ in MODELS)
                + r" \\")
rows += [r"\midrule",
         r"\multicolumn{5}{@{}l}{\emph{Share of patched answers, copying / control source (all pairs; descriptive)}} \\"]
for k, lab in (("name", "the tagged object"), ("pos", "the object nearest the source object"),
               ("role", "the object the target's instruction copies from"), ("content", "the source's own answer")):
    rows.append(lab + " & " + " & ".join(f"{S[m]['descriptive']['all']['s0'][k]:.2f} / {S[m]['descriptive']['all']['sf'][k]:.2f}"
                                          for m, _ in MODELS) + r" \\")
rows += [r"\bottomrule", r"\end{tabular}"]
open("paper/table_p25.tex", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
