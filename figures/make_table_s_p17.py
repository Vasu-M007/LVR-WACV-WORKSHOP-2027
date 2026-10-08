"""P17 tables from results/p17_registered.json (written by analysis/p17_analysis.py):
paper/table_s_p17.tex (supplement, every registered estimate) and the P17 rows added to the main over-update table.
Usage: PYTHONPATH=$PWD python figures/make_table_s_p17.py"""
import json
import os

J = json.load(open("results/p17_registered.json"))
if os.path.exists("results/p17_exploratory.json"):   # addendum 29a: Idefics3-8B, failed the gate (exploratory column)
    J.update(json.load(open("results/p17_exploratory.json")))
M = ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit", "qwen2.5-vl-32b-4bit"]
HEAD = ["InternVL", "7B", "Gemma", "32B"]
EXPL = "idefics3-8b" in J


def f2(x, sign=True):
    s = f"{x:+.2f}" if sign else f"{x:.2f}"
    return s.replace("-", "$-$")


def ci(t, sign=True):
    return f"{f2(t[0], sign)} [{f2(t[1], sign)}, {f2(t[2], sign)}]"


def mark(v):
    return {"FEATURE-CONDITIONED": "F", "SINGLE ADDRESS": "S", "PARTIAL": "P", "FEATURE-SPECIFIC ADDRESS": "F",
            "INCONCLUSIVE": "I"}.get(v, "n.m.")


cols = M + (["idefics3-8b"] if EXPL else [])
heads = HEAD + (["Idefics3\\expl"] if EXPL else [])
rows = []


def row(label, fn):
    cells = []
    for m in cols:
        try:
            cells.append(fn(J[m]))
        except (KeyError, TypeError, IndexError):
            cells.append("--")
    rows.append(label + " & " + " & ".join(cells) + " \\\\")


S2 = "S2 grid, labelled text"
row("readback (text)", lambda d: f2(d[S2]["readback"][0], False))
row("split sources: stated / other", lambda d: f"{f2(d[S2]['matched_rate'][0], False)} / {f2(d[S2]['other_rate'][0], False)}")
row("\\quad H29a stated $-$ other", lambda d: ci(d[S2]["delta"]))
row("\\quad intrusion (other $-$ bystander)", lambda d: ci(d[S2]["intrusion"]))
row("\\quad named last $-$ named first", lambda d: ci(d[S2]["order_effect"]))
row("\\quad registered verdict", lambda d: mark(d[S2]["verdict"]))
row("one-feature copy: over-update", lambda d: ci(d["S1 over-update, grid, labelled text"][0]))
row("\\quad spill reduction (over-update $-$ intrusion)", lambda d: ci(d["spill reduction (S1 over-update - S2 intrusion), grid, labelled text"]))
row("images: stated $-$ other / intrusion", lambda d: f"{f2(d['S2 grid, image']['delta'][0])} / {f2(d['S2 grid, image']['intrusion'][0])}" + ("" if d["S2 grid, image"]["measurable"] else "$^\\dagger$"))
row("question ``the shape in the X cell'': stated $-$ other", lambda d: f2(d["S2 grid, text, alternative question"]["delta"][0]))
row("boxes: stated $-$ other / intrusion", lambda d: f"{f2(d['S2 boxes, text']['delta'][0])} / {f2(d['S2 boxes, text']['intrusion'][0])}")
row("two exchanges: stated $-$ other", lambda d: f2(d["X2 grid, labelled text"]["delta"][0]) + ("" if d["X2 grid, labelled text"]["measurable"] else "$^\\dagger$"))
row("whole tile after split copy: conj.\\ / b / c / reverse", lambda d: " / ".join(
    f2(d[f"whole-tile answer after S2: {k}"][0], False).lstrip("0") for k in ("conj", "b", "c", "rev")))
row("written reasoning: correct / other (of 40)", lambda d: f"{d['written: n, parsed, correct, matched, other'][2]} / {d['written: n, parsed, correct, matched, other'][4]}")
row("interchange: layer (depth)", lambda d: f"{d['interchange']['layer']} ({d['interchange']['layer'] / d['interchange']['n_layers']:.2f})")
row("\\quad PC whole-copy source", lambda d: ci(d["interchange"]["PC"]))
row("\\quad H29b stated $-$ other source", lambda d: ci(d["interchange"]["E"]))
row("\\quad registered verdict", lambda d: mark(d["interchange"]["verdict"]))
tab = ("\\begin{tabular}{@{}l " + "c" * len(cols) + "@{}}\n\\toprule\n & " + " & ".join(heads) + " \\\\\n\\midrule\n"
       + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
open("paper/table_s_p17.tex", "w").write(tab)
print(tab)
