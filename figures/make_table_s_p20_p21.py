"""Supplement tables for P20a and P21 from results/p20a_registered.json and results/p21_registered.json:
paper/table_s_p20a.tex and paper/table_s_p21.tex. Usage: PYTHONPATH=$PWD python figures/make_table_s_p20_p21.py"""
import json

M = ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit", "qwen2.5-vl-32b-4bit"]
HEAD = ["InternVL", "7B", "Gemma", "32B"]
f2 = lambda x: f"{x:.2f}"
s2 = lambda x: f"{x:+.2f}".replace("-", "$-$")
ci = lambda t: f"{s2(t[0])} [{s2(t[1])}, {s2(t[2])}]"


def table(rows, path):
    out = ["\\begin{tabular}{@{}l cccc@{}}", "\\toprule", " & " + " & ".join(HEAD) + " \\\\", "\\midrule"]
    for label, cells in rows:
        out.append(label + (" \\\\" if cells is None else " & " + " & ".join(cells) + " \\\\"))
    out += ["\\bottomrule", "\\end{tabular}"]
    open(path, "w").write("\n".join(out) + "\n")


A = json.load(open("results/p20a_registered.json"))
rows = []
for cond, name in (("L", "labelled text"), ("A", "image")):
    rows.append((f"\\multicolumn{{5}}{{l}}{{\\emph{{{name}}}}}", None))
    rows.append(("split copy: colour / shape / both / tile right",
                 [f"{f2(A[m][f'{cond} S2']['C'][0])} / {f2(A[m][f'{cond} S2']['S'][0])} / {f2(A[m][f'{cond} S2']['both'][0])} / "
                  f"{f2(A[m][f'{cond} S2']['J'][0])}" for m in M]))
    rows.append(("\\quad G = both $-$ tile", [ci(A[m][f"{cond} S2"]["G"]) for m in M]))
    rows.append(("\\quad G $-$ G$_E$ (stated new combination)", [ci(A[m][f"{cond} G - G_E"]) for m in M]))
    rows.append(("\\quad tile right $|$ both right", [f2(A[m][f"{cond} S2"]["J_given_both"][0]) for m in M]))
    rows.append(("\\quad wrong tile answers naming an original tile", [f2(A[m][f"{cond} S2"]["original_tile_when_wrong"][0]) for m in M]))
    rows.append(("stated new combination (E2): tile right", [f2(A[m][f"{cond} E2"]["J"][0]) for m in M]))
    rows.append(("readback: tile right", [f2(A[m][f"{cond} RB"]["J"][0]) for m in M]))
    rows.append(("one-feature copy (colour / shape): G", [f"{s2(A[m][f'{cond} S1c']['G'][0])} / {s2(A[m][f'{cond} S1s']['G'][0])}" for m in M]))
rows.append(("H31a verdict (labelled text)", ["C" if A[m]["verdict"] == "COMPOSITION BOUNDARY" else A[m]["verdict"][:1] for m in M]))
table(rows, "paper/table_s_p20a.tex")

C = json.load(open("results/p21_registered.json"))
rows = [("readback, image: colour / shape / material",
         [f"{f2(C[m]['readback A color'][0])} / {f2(C[m]['readback A shape'][0])} / {f2(C[m]['readback A material'][0])}" for m in M]),
        ("readback, no image (chance .13 / .33 / .50)",
         [f"{f2(C[m]['readback N color'][0])} / {f2(C[m]['readback N shape'][0])} / {f2(C[m]['readback N material'][0])}" for m in M]),
        ("readback, another scene's image", [f2(C[m]["AO readback"][0]) for m in M]),
        ("whole copy: colour / shape / material",
         [f"{f2(C[m]['S0 A color'][0])} / {f2(C[m]['S0 A shape'][0])} / {f2(C[m]['S0 A material'][0])}" for m in M]),
        ("H32a stated $-$ other source", [ci(C[m]["H32a Delta"]) for m in M]),
        ("\\quad named last $-$ named first", [ci(C[m]["H32a named last - first"]) for m in M]),
        ("H32b material from B, split copy $-$ mention only", [ci(C[m]["H32b OU material"]) for m in M]),
        ("\\quad material right after split copy", [f2(C[m]["S2 material correct"][0]) for m in M]),
        ("one-feature colour copy: shape / material from B",
         [f"{s2(C[m]['S1c over-update shape'][0])} / {s2(C[m]['S1c over-update material'][0])}" for m in M]),
        ("verdicts H32a / H32b", [{"FEATURE-FOLLOWING": "F", "NOT SHOWN": "--"}.get(C[m]["H32a"], "n.m.") + " / " +
                                  {"OVER-UPDATE": "O", "NONE": "N", "INCONCLUSIVE": "I"}.get(C[m]["H32b"], "n.m.") for m in M])]
table(rows, "paper/table_s_p21.tex")
print(open("paper/table_s_p20a.tex").read())
print(open("paper/table_s_p21.tex").read())
