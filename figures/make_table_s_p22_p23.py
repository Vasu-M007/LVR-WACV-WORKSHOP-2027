"""Supplement tables for P22 (amendment 33) and P23 (amendment 34, addenda 34a/34b), from the registered result files.
Writes paper/table_s_p22.tex and paper/table_s_p23.tex. Usage: python figures/make_table_s_p22_p23.py"""
import json

MODELS = [("internvl3.5-8b", "InternVL$^\\dagger$"), ("gemma3-27b-4bit", "Gemma$^\\dagger$"), ("qwen2.5-vl-7b", "Qwen 7B"),
          ("qwen2.5-vl-32b-4bit", "Qwen 32B")]
SHORT = {"JOINT-CODE COST": "J", "NO JOINT-CODE COST": "N", "ONE-RESPONSE COST": "O", "NO ONE-RESPONSE COST": "N",
         "OBJECT CARRY-OVER": "K", "INDEPENDENT FIELDS": "I", "INSTRUCTION EFFECT": "X", "NO INSTRUCTION EFFECT": "N",
         "INCONCLUSIVE": "?", "ADDRESS TRANSFERS": "A", "NO TRANSFER": "N", "NOT MEASURABLE": "n.m.",
         "FEATURE-SPECIFIC ADDRESS": "F", "MIXED ROUTING": "M", "CONTENT CARRIED": "C", "DAMAGE": "D",
         "LOCATION-FOLLOWING": "L", "POSITION": "P", "NAME": "Nm", "MIXED": "M", "INTRUSION": "I", "NONE": "N",
         "ROLE POINTER": "R", "SHAPE-KEYED": "S", "NOT SHOWN": "--"}


def ci(x, d=2):
    s = lambda v: (f"{v:+.{d}f}").replace("-", "$-$")
    return f"{s(x[0])} [{s(x[1])}, {s(x[2])}]"


def short(v):
    v = v.split(" (")[0]
    return SHORT.get(v, v)


def p22():
    R = json.load(open("results/p22_registered.json"))
    rows = []
    for cond, lab in (("L", "labelled text"), ("A", "image")):
        rows.append(f"\\midrule\\multicolumn{{7}}{{l}}{{\\emph{{{lab}}}}} \\\\")
        for m, name in MODELS:
            r = R.get(f"{m}|{cond}")
            if not r:
                continue
            sp = lambda k: (r[f"S2cs:{k}"] + r[f"S2sc:{k}"]) / 2
            rows.append(f"{name} & {sp('B_sep'):.2f} / {sp('J2f'):.2f} / {sp('JX'):.2f} / {sp('J9'):.2f} & "
                        f"{ci(r['Delta2'])} {short(r['H33b'])} & {ci(r['Delta1'])} {short(r['H33a'])} & "
                        f"{ci(r['K_split'])} {short(r['H33c'])} & {ci(r['K_E2'])} & {ci(r['D_split'])} {short(r['H33d'])} \\\\")
    tex = ("\\begin{tabular}{@{}l c c c c c c@{}}\n\\toprule\n"
           "model & $B_{\\mathrm{sep}}$ / $J_{2f}$ / $J_X$ / $J_9$ & $\\Delta_2 = B_{\\mathrm{sep}} - J_{2f}$ & "
           "$\\Delta_1 = J_{2f} - J_9$ & carry-over $K$ (split) & $K$ (stated) & explicit $-$ neutral \\\\\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    open("paper/table_s_p22.tex", "w").write(tex)
    print("wrote paper/table_s_p22.tex")


def p23():
    R = json.load(open("results/p23_registered.json"))
    A = json.load(open("results/p23_addendum.json"))
    have = [(m, n) for m, n in MODELS if m in R]
    def cell(m, key, verdict=None, src="R", d=2, disc=False):
        r = (R if src == "R" else A).get(m, {})
        if key not in r:
            return "--"
        v = ci(r[key], d)
        if disc:
            return v + " (disc.)"
        if verdict and verdict in r:
            v += " " + short(r[verdict])
        return v
    rows = [("\\emph{CLEVR scene pairs (layouts differ)}", None),
            ("address: at $b$, whole copy $-$ control (H34a)", lambda m: cell(m, "C_A0", "H34a")),
            ("split copy $E$, colour (H34b)", lambda m: cell(m, "C_E_colour", "H34b")),
            ("source's value carried, control patch (H34c)", lambda m: cell(m, "C_content_sf", "H34c")),
            ("accuracy lost to the control patch (H34d)", lambda m: cell(m, "C_damage_sf", "H34d")),
            ("source object's location (H34e)", lambda m: cell(m, "C_location", "H34e")),
            ("target instruction's source object (H34i)", lambda m: cell(m, "H34i_IR_C_s0", "H34i", "A", disc=(m == "internvl3.5-8b"))),
            ("source object's shape, control patch (H34j)", lambda m: cell(m, "H34j_SK", "H34j", "A", disc=(m == "internvl3.5-8b"))),
            ("tag-following, tags of $b$, $c$ exchanged (reported)", lambda m: cell(m, "C_swap_tagfollow_s0")),
            ("over-update after a shape exchange (behaviour, H34h)", lambda m: cell(m, "B_intrusion", "H34h")),
            ("\\emph{tagged grids (same layout)}", None),
            ("aligned tags: at $b$, whole copy $-$ control (gate)", lambda m: cell(m, "G_gate_A0")),
            ("tags moved: position $-$ name, whole copy (H34f)", lambda m: cell(m, "G_PN_s0", "H34f")),
            ("accuracy lost to the control patch, moved / aligned", lambda m: (f"{R[m]['G_damage_sf'][0]:.2f} / {R[m]['G_damage_sf_aligned'][0]:.2f}" if "G_damage_sf" in R.get(m, {}) else "--")),
            ("target instruction's source tile (H34k)", lambda m: cell(m, "H34k_IR_G", "H34k", "A")),
            ("split copy: position $-$ name, tags moved", lambda m: cell(m, "G_PN_s2")),
            ("split copy $E$, aligned tags", lambda m: cell(m, "G_E_aligned")),
            ("tag readback (minimum)", lambda m: (f"{R[m]['G_readback']:.3f}" if "G_readback" in R.get(m, {}) else "--"))]
    lines = []
    for lab, f in rows:
        if f is None:
            lines.append(f"\\midrule\\multicolumn{{{len(have) + 1}}}{{l}}{{{lab}}} \\\\")
        else:
            lines.append(lab + " & " + " & ".join(f(m) for m, _ in have) + " \\\\")
    tex = ("\\begin{tabular}{@{}l" + " c" * len(have) + "@{}}\n\\toprule\n & " + " & ".join(n for _, n in have) +
           " \\\\\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    open("paper/table_s_p23.tex", "w").write(tex)
    print("wrote paper/table_s_p23.tex")


if __name__ == "__main__":
    p22()
    p23()
