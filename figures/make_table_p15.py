"""Table for the over-update section (P15, amendment 27; P16, amendment 28; coupling, exploratory).
Reads results/p15_registered.json, results/<model>/esc_featctl_conf.jsonl, results/p15_coupling.json and, if present,
results/p16_registered.json. Writes figures/table_p15.tex (copy into paper/ with typeset minus signs)."""
import json
import os

MODELS = ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit", "qwen2.5-vl-32b-4bit"]
R = json.load(open("results/p15_registered.json"))
C = json.load(open("results/p15_coupling.json"))
P16 = json.load(open("results/p16_registered.json")) if os.path.exists("results/p16_registered.json") else None
f2 = lambda x: f"{x:.2f}".replace("0.", ".", 1) if x >= 0 else f"-{-x:.2f}".replace("0.", ".", 1)
s2 = lambda x: ("+" if x >= 0 else "") + f2(x)


def task(key):
    out = []
    for m in MODELS:
        d = R[m][key]
        leak, moved = d["leak"][0], d["moved"][0]
        cell = (f"\\textbf{{{f2(leak)}}}" if d["measurable"] and d["b_pass"] else f2(leak)) + f"/{f2(moved)}"
        out.append(cell if d["measurable"] else f"({cell})")
    return out


def ko():
    out = []
    for m in MODELS:
        K = [json.loads(l) for l in open(f"results/{m}/esc_featctl_conf.jsonl")]
        K = [r for r in K if r["part"] == "ko" and not r["changed"]]
        mean = lambda arm: sum(r["leak"] for r in K if r["arm"] == arm) / sum(r["arm"] == arm for r in K)
        out.append(f"{f2(mean('ko_control'))}$\\to${f2(mean('ko_partner'))}")
    return out


P24 = json.load(open("results/p24_registered.json")) if os.path.exists("results/p24_registered.json") else {}


def p24_cells():
    """Amendment 35: over-update asked alone -> as a field of a two-field answer (labelled text; fresh grids).
    Pending models print \\TBD{?}; a model whose own development gate failed prints n.c. (not confirmed)."""
    out = []
    for m in MODELS:
        d = P24.get(f"{m}|L")
        if d:
            out.append(f"{f2(d['OU_single'])}$\\to${f2(d['OU_field'])}" + ("" if d["H35a"] == "FIELD REMOVES" else "$^\\times$"))
        elif os.path.exists(f"logs/p24_gate_{m}.txt") and "GATE L: FAIL" in open(f"logs/p24_gate_{m}.txt").read():
            out.append("n.c.")
        else:
            out.append("\\TBD{?}")
    return out


rows = [("\\multicolumn{5}{l}{\\emph{over-update / moved feature correct (one exchange)}}", None),
        ("grid, text", task("grid L")), ("grid, image", task("grid A")), ("boxes, text", task("boxes")),
        ("framed photos, text", task("photo L")), ("framed photos, image", task("photo A")),
        ("\\midrule\\multicolumn{5}{l}{\\emph{grid, text}}", None),
        ("partner entry hidden", ko()),
        ("asked as a field\\reg", p24_cells()),
        ("``changed?'' $\\to$ no", [f2(R[m]["H27d"]["est"][0]) for m in MODELS]),
        ("re-addressed / stale\\expl", [f"{f2(C[m]['all_correct']['est'])}/{f2(C[m]['all_stale']['est'])}" for m in MODELS]),
        ("possessions $-$ bystander", [s2(R[m]["H27i"]["est"][0]) for m in MODELS])]
if P16:
    def p16(m):
        d = P16[m]
        best = max(d["by_layer"].values(), key=lambda v: v["H28a_lk_minus_sf"][0])
        return s2(best["H28a_lk_minus_sf"][0]) + ("" if d["H28a"] else "$^\\times$")
    rows.append(("interchange: address\\reg", [p16(m) for m in MODELS]))
P17 = json.load(open("results/p17_registered.json")) if os.path.exists("results/p17_registered.json") else None
P19 = json.load(open("results/p19_registered.json"))      # amendment 30: interchange with the grid only as an image
P20A = json.load(open("results/p20a_registered.json"))    # amendment 31: one answer interface
P21 = json.load(open("results/p21_registered.json"))      # amendment 32: CLEVR scenes
if P17:   # amendment 29: one operation gives the colour and the shape different source tiles
    rows.append(("\\midrule\\multicolumn{5}{l}{\\emph{split sources}}", None))
    rows.append(("own / other, text\\reg", [f"{f2(P17[m]['S2 grid, labelled text']['matched_rate'][0])}/"
                                            f"{f2(P17[m]['S2 grid, labelled text']['other_rate'][0])}" for m in MODELS]))
    rows.append(("interchange, text\\reg", [s2(P17[m]["interchange"]["E"][0]) for m in MODELS]))
    rows.append(("interchange, image\\reg", [s2(P19[m]["main"]["E"][0]) for m in MODELS]))
    rows.append(("both features $-$ tile\\reg", [s2(P20A[m]["L S2"]["G"][0]) for m in MODELS]))
    rows.append(("\\midrule\\multicolumn{5}{l}{\\emph{CLEVR scenes}}", None))
    rows.append(("own $-$ other source\\reg", [s2(P21[m]["H32a Delta"][0]) for m in MODELS]))
    P23 = json.load(open("results/p23_registered.json"))    # amendment 34: identifiable over-update in scenes (H34h)
    rows.append(("over-update\\reg", [(s2(P23[m]["B_intrusion"][0]) + ("" if P23[m]["H34h"] == "INTRUSION" else "$^\\times$"))
                                             if m in P23 and "B_intrusion" in P23[m] else "\\TBD{?}" for m in MODELS]))
lines = ["\\setlength{\\tabcolsep}{5pt}", "\\begin{tabular}{@{}l@{\\hspace{4pt}}cccc@{}}", "\\toprule",
         " & InternVL & 7B & Gemma & 32B \\\\", "\\midrule"]
for name, vals in rows:
    lines.append(name + " \\\\" if vals is None else name + " & " + " & ".join(vals) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
open("figures/table_p15.tex", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
