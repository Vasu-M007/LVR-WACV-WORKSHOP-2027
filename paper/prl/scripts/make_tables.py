"""Tables 1 and 2 of the PRL paper, from prl_numbers.json and prl_tests.json (writes paper/prl/tables/*.tex).
Usage (repository root): .venv/bin/python paper/prl/scripts/make_tables.py"""
import json
from decimal import Decimal, ROUND_HALF_UP
N = json.load(open("paper/prl/scripts/prl_numbers.json")); T = json.load(open("paper/prl/scripts/prl_tests.json"))
M = ("IVL", "7B", "32B", "GEM"); NAME = {"IVL": "InternVL", "7B": "Qwen 7B", "32B": "Qwen 32B", "GEM": "Gemma"}; O = "paper/prl/tables/"


def r2(v): return Decimal(repr(round(v, 6))).quantize(Decimal("0.01"), ROUND_HALF_UP)


def num(v):
    q = r2(v); return ("$-$" if q < 0 else "") + f"{abs(q):.2f}"


def ci(e, fail=False): return f"{num(e[0])} [{num(e[1])}, {num(e[2])}]" + (r"$^{\times}$" if fail else "")


def test(m, start, fmt="text"):
    t = [t for t in T if t["model"] == NAME[m] and t["test"].startswith(start) and t["format"] == fmt]
    return t[0] if t else None


def tcell(m, start, fmt="text"):
    t = test(m, start, fmt); return "--" if t is None else ci((t["est"], t["lo"], t["hi"]), not t["passed"])


rows = [r"\multicolumn{5}{@{}l}{\emph{Found in all four models}}\\"]
add = lambda lab, f: rows.append(lab + " & " + " & ".join(f(m) for m in M) + r"\\")
add("Stale answers: three swaps minus three repaints", lambda m: ci(N[f"P8|{m}|text|diff"]))
add("Stale answers removed by hiding the queried entry$^{a}$", lambda m: ci(N[f"KO|{m}|text|stale_removed"]))
add("Address effect of the question state", lambda m: tcell(m, "Address"))
add("Stale answers added by the state of an unmoved cell", lambda m: tcell(m, "Stale share, source with an unmoved cell"))
add("Accuracy after three swaps regained with a one-swap state", lambda m: tcell(m, "Accuracy of 3-swap targets"))
add("Over-updates above any other wrong value", lambda m: tcell(m, "Partner's minus any other value"))
add("Over-updates removed by hiding the partner's entry", lambda m: tcell(m, "Partner's value, control minus partner"))
add("Scenes with a new layout: pull of the same shape", lambda m: tcell(m, "Regression effect: same shape", "scenes"))
rows += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Dependent on the model}}\\"]
add("Address effect of the question state, images", lambda m: tcell(m, "Address", "image"))
add("Tags moved: source's position minus its tag, images", lambda m: tcell(m, "Tags moved", "image"))
add("Scenes with a new layout: pull of the target's own instruction", lambda m: tcell(m, "Regression effect: copied from", "scenes"))
add("Over-updates in rendered scenes", lambda m: tcell(m, "CLEVR scenes", "scenes"))
add("Over-updates avoided when both features are asked at once", lambda m: tcell(m, "Over-update, one-feature question"))
rows += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Found in no model}}\\"]
add("Scenes with a new layout: pull of the source's tag$^{b}$", lambda m: tcell(m, "Tagged object", "scenes"))
open(O + "summary.tex", "w").write("\n".join(rows) + "\n")

C = [("IVL", "text"), ("IVL", "image"), ("7B", "text"), ("32B", "text"), ("32B", "image"), ("GEM", "text"), ("GEM", "image")]
k = lambda key: " & ".join(num(N[f"KO|{m}|{f}|{key}|stale"][0]) if f"KO|{m}|{f}|{key}|stale" in N else "--" for m, f in C)
R = [("Nothing", "none"), ("Queried entry", "queried_hidden"), ("Uninvolved entry", "control_hidden"), ("Swaps", "swaps_hidden"), None,
     ("Queried entry", "codelist|queried_hidden"), ("Swaps", "codelist|swaps_hidden"), None, ("Queried entry", "question|queried_hidden"), ("Swaps", "question|swaps_hidden")]
H = iter((r"\multicolumn{8}{@{}l}{\emph{Hidden from the letter codes only}}\\", r"\multicolumn{8}{@{}l}{\emph{Hidden from the question only}}\\"))
out = [r"\multicolumn{8}{@{}l}{\emph{Hidden from the codes and the question}}\\"]
for r in R: out.append(next(H) if r is None else r[0] + " & " + k(r[1]) + r"\\")
open(O + "knockout.tex", "w").write("\n".join(out) + "\n")
print(open(O + "summary.tex").read()); print(open(O + "knockout.tex").read())
