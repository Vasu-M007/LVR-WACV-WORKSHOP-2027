"""P19 supplement table from results/p19_registered.json (written by analysis/p19_analysis.py): paper/table_s_p19.tex.
Usage: PYTHONPATH=$PWD python figures/make_table_s_p19.py"""
import json

J = json.load(open("results/p19_registered.json"))
M = ["internvl3.5-8b", "gemma3-27b-4bit", "qwen2.5-vl-7b", "qwen2.5-vl-32b-4bit"]
HEAD = ["InternVL$^\\dagger$", "Gemma$^\\dagger$", "7B", "32B"]


def f2(x):
    return f"{x:+.2f}".replace("-", "$-$")


def ci(t):
    return f"{f2(t[0])} [{f2(t[1])}, {f2(t[2])}]"


VERD = {"FEATURE-SPECIFIC ADDRESS": "F", "MIXED ROUTING": "M", "SINGLE ADDRESS": "S", "INCONCLUSIVE": "I"}
rows = [("layer (depth)", lambda j: f"{j['layer']} ({j['layer'] / j['n_layers']:.2f})"),
        ("positive control (whole copy: share at $b$)", lambda j: ci(j["main"]["PC"])),
        ("E: stated $-$ other source, split copy $-$ control", lambda j: ci(j["main"]["E"])),
        ("\\quad colour / shape asked", lambda j: f"{f2(j['main']['E_color'][0])} / {f2(j['main']['E_shape'][0])}"),
        ("\\quad named last $-$ named first", lambda j: ci(j["main"]["E_named_last_minus_first"])),
        ("\\quad collision-free items", lambda j: ci(j["main"]["E_collision_free"])),
        ("D$_c$: stated source $-$ source's value", lambda j: ci(j["main"]["Dc"])),
        ("D$_l$: stated source $-$ source's letter", lambda j: ci(j["main"]["Dl"])),
        ("any source ($b$ or $c$), split copy $-$ control", lambda j: ci(j["main"]["any_source"])),
        ("H30a verdict", lambda j: VERD.get(j["main"]["verdict"], "n.m.")),
        ("H30b over-update route ($b$ share, other-feature exchange $-$ control)", lambda j: ci(j["main"]["OU"])),
        ("identity patches unchanged", lambda j: f"{j['identity']['same']}/{j['identity']['n']}"),
        ("source runs correct: whole / split copy / exchange",
         lambda j: f"{j['source_accuracy']['source:s0']:.2f} / "
                   f"{(j['source_accuracy']['source:s2cs'] + j['source_accuracy']['source:s2sc']) / 2:.2f} / "
                   f"{j['source_accuracy']['source:x1u']:.2f}")]
out = ["\\begin{tabular}{@{}l cccc@{}}", "\\toprule", " & " + " & ".join(HEAD) + " \\\\", "\\midrule"]
for label, fn in rows:
    out.append(label + " & " + " & ".join(fn(J[m]) for m in M) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
open("paper/table_s_p19.tex", "w").write("\n".join(out) + "\n")
print("\n".join(out))
