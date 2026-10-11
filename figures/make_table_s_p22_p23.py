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
    rows = []
    for m, name in MODELS:
        r, a = R.get(m, {}), A.get(m, {})
        if "C_A0" not in r:
            continue
        disc = m == "internvl3.5-8b"
        rows.append(
            f"{name} & {ci(r['C_A0'])} {short(r['H34a'])} & {ci(r['C_E_colour'])} {short(r['H34b'])} & "
            f"{ci(r['C_content_sf'])} & {ci(r['C_damage_sf'])} & {ci(r['C_location'])} {short(r['H34e'])} & "
            f"{ci(a['H34i_IR_C_s0'])} {'(disc.)' if disc else short(a['H34i'])} & "
            f"{ci(a['H34j_SK'])} {'(disc.)' if disc else short(a['H34j'])} & {ci(r['C_swap_tagfollow_s0'])} \\\\")
    tex = ("\\begin{tabular}{@{}l c c c c c c c c@{}}\n\\toprule\n"
           " & \\multicolumn{8}{c}{\\emph{CLEVR scene pairs (layouts differ)}} \\\\\n"
           "model & address (H34a) & split $E$ (H34b) & value (H34c) & damage (H34d) & location (H34e) & "
           "instruction role (H34i) & shape key (H34j) & tag-following \\\\\n\\midrule\n" + "\n".join(rows) +
           "\n\\midrule\n & \\multicolumn{8}{c}{\\emph{tagged grids (same layout; tags aligned or deranged)}} \\\\\n"
           "model & aligned address & position $-$ name, $s_0$ (H34f) & position $-$ name, control & damage deranged / aligned & "
           "instruction role (H34k) & split, deranged & split $E$, aligned & tag readback \\\\\n\\midrule\n")
    rows = []
    for m, name in MODELS:
        r, a = R.get(m, {}), A.get(m, {})
        if "G_gate_A0" not in r:
            continue
        rows.append(f"{name} & {ci(r['G_gate_A0'])} & {ci(r['G_PN_s0'])} {short(r['H34f'])} & {ci(r['G_PN_sf'])} & "
                    f"{r['G_damage_sf'][0]:.2f} / {r['G_damage_sf_aligned'][0]:.2f} & {ci(a['H34k_IR_G'])} {short(a['H34k'])} & "
                    f"{ci(r['G_PN_s2'])} & {ci(r['G_E_aligned'])} & {r.get('G_readback', float('nan')):.2f} \\\\")
    tex += "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    open("paper/table_s_p23.tex", "w").write(tex)
    print("wrote paper/table_s_p23.tex")


if __name__ == "__main__":
    p22()
    p23()
