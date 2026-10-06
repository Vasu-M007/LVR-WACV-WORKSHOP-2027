"""Supplement table: every registered P15 estimate (amendment 27) with its 95% interval, from results/p15_registered.json.
Writes figures/table_s_p15.tex (copy into paper/ with typeset minus signs)."""
import json

MODELS = ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit", "qwen2.5-vl-32b-4bit"]
R = json.load(open("results/p15_registered.json"))
f = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
v = lambda t: f"{t[0]:.2f}"
mk = lambda ok: "\\checkmark" if ok else "$\\times$"
rows = []
for key, name in (("grid L", "grid, text"), ("grid A", "grid, image"), ("grid word answers L (secondary)", "grid, text, words"),
                  ("boxes", "boxes, text"), ("photo L", "framed photos, text"), ("photo A", "framed photos, image")):
    cells_a, cells_b, cells_m = [], [], []
    for m in MODELS:
        d = R[m][key]
        meas = "" if d["measurable"] else "$^\\dagger$"
        cells_m.append(f"{v(d['leak'])} / {v(d['moved'])}{meas}")
        cells_a.append(f"{f(d['H_a'])} {mk(d['a_pass'])}")
        cells_b.append(f"{f(d['H_b'])} {mk(d['b_pass'])}")
    rows.append((f"{name}: over-update / moved", cells_m))
    rows.append(("\\quad H27a over-update $-$ bystander", cells_a))
    rows.append(("\\quad H27b over-update $-$ moved/2", cells_b))
rows.append(("H27c knockout: control $-$ partner", [f"{f(R[m]['H27c']['est'])} {mk(R[m]['H27c']['passed'])}" for m in MODELS]))
rows.append(("\\quad positive control (moved feature)", [f(R[m]["H27c"]["pos"]) for m in MODELS]))
rows.append(("H27d ``changed?'' answered no", [f"{v(R[m]['H27d']['est'])} [{R[m]['H27d']['est'][1]:.2f}, {R[m]['H27d']['est'][2]:.2f}] {mk(R[m]['H27d']['passed'])}" for m in MODELS]))
rows.append(("H27e novel $-$ existing value", [f"{f(R[m]['H27e']['est'])} {mk(R[m]['H27e']['passed'])}" for m in MODELS]))
rows.append(("H27f existing tile $-$ correct new", [f"{f(R[m]['H27f']['est'])} {mk(R[m]['H27f']['passed'])}" for m in MODELS]))
rows.append(("\\quad control: partner tile after a tile swap", [f"{v(R[m]['H27f']['control'])}" for m in MODELS]))
rows.append(("mention only: partner rate", [f"{R[m]['mention'][0]:.3f}" for m in MODELS]))
rows.append(("H27i possessions: over-update $-$ bystander", [f"{f(R[m]['H27i']['est'])} {mk(R[m]['H27i']['passed'])}" for m in MODELS]))
lines = ["\\begin{tabular}{@{}l cccc@{}}", "\\toprule", " & InternVL3.5-8B & Qwen2.5-VL-7B & Gemma-3-27B & Qwen2.5-VL-32B \\\\",
         "\\midrule"]
lines += [n + " & " + " & ".join(c) + " \\\\" for n, c in rows]
lines += ["\\bottomrule", "\\end{tabular}"]
open("figures/table_s_p15.tex", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
