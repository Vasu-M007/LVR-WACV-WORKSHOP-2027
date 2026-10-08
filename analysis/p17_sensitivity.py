"""P17 post-hoc sensitivity checks (after an independent review, 8 Oct 2026; not registered, no new model runs).
The registered estimates in results/p17_registered.json are unchanged; this script only adds two checks.
1. Answer space of H29b. The registered estimator takes the target's answer among its own nine code letters (`pred`);
   letters that only the source's code book offers are added as extra options but cannot be the answer. Here the
   answer is the winner among all offered letters (`top`), so a source-only letter can win (and then counts as neither
   source). Same layer, contrast and pair-cluster bootstrap (4000 resamples, 95%).
2. Written reasoning. The registered parse takes the last code letter after "Answer:". Here: why each unparsed output
   failed (token budget, \\boxed{}, bold or "Final answer" letter, or a two-letter answer), and the accuracy of the
   single letters a lenient parse (\\boxed{X}, a final bold letter, "Final answer: X") recovers.
Usage: PYTHONPATH=$PWD python analysis/p17_sensitivity.py   ->  results/p17_sensitivity.txt / .json"""
import json
import re

import numpy as np

from experiments.escape.p17_split import grid, grid_item, triples

MODELS = {"internvl3.5-8b": 25, "qwen2.5-vl-7b": 22, "gemma3-27b-4bit": 37, "qwen2.5-vl-32b-4bit": 51}
EXPL = {"idefics3-8b": 16}   # exploratory arm (addendum 29a)
out, js = [], {}


def h29b(m, layer, key):
    R = [json.loads(l) for l in open(f"results/{m}/p17_interchange_conf.jsonl")]
    R = [r for r in R if not r["stype"].startswith("source") and r.get("layer") == layer]
    lo = min(r["grid"] for r in R)
    n = max(r["grid"] for r in R) - lo + 1
    pair = lambda g: min(g, lo + (g - lo + n // 2) % n)
    cl = {}
    for r in R:
        v, a = r["vals"], r[key]
        d = float(a == v[r["m"]]) - float(a == v[r["o"]])
        c = cl.setdefault(pair(r["grid"]), ([], []))
        if r["stype"] in ("s2cs", "s2sc"):
            c[0].append(d)
        elif r["stype"] == "sf":
            c[1].append(d)
    ks = sorted(cl)
    est = np.mean(sum((cl[k][0] for k in ks), [])) - np.mean(sum((cl[k][1] for k in ks), []))
    rng, bs = np.random.default_rng(0), []
    for _ in range(4000):
        p = rng.integers(0, len(ks), len(ks))
        bs.append(np.mean(sum((cl[ks[i]][0] for i in p), [])) - np.mean(sum((cl[ks[i]][1] for i in p), [])))
    lo_, hi_ = np.percentile(bs, [2.5, 97.5])
    won = np.mean([str(r["top"]).startswith("x:") for r in R if r["stype"] in ("s2cs", "s2sc")])
    return [round(float(est), 4), round(float(lo_), 4), round(float(hi_), 4)], round(float(won), 4)


out.append("1. H29b answer space (registered: answer among the target's letters; check: among all offered letters)")
for m, layer in {**MODELS, **EXPL}.items():
    reg, _ = h29b(m, layer, "pred")
    alt, won = h29b(m, layer, "top")
    js[m] = dict(layer=layer, registered=reg, all_letters=alt, source_letter_wins=won)
    out.append(f"  {m}{' (exploratory)' if m in EXPL else ''}, layer {layer}: registered {reg}; all letters {alt}; "
               f"source-only letter wins in {won:.3f} of split-source patched rows")

LENIENT = [r"\\boxed\{([A-Z])\}", r"(?:[Ff]inal answer|Answer)[^A-Za-z]{0,12}\**\s*([A-Z])\**\.?\s*$", r"\*\*([A-Z])\*\*\.?\s*$"]
out.append("2. Written reasoning (registered parse; reasons for unparsed outputs; lenient single-letter parse)")
tot = dict(attempted=0, parsed=0, correct=0, budget=0, two_letter=0, lenient=0, lenient_correct=0)
for m in list(MODELS) + list(EXPL):
    W = [json.loads(l) for l in open(f"results/{m}/p17_conf_written.jsonl")]
    d = dict(attempted=len(W), parsed=sum(r["parsed"] for r in W), correct=sum(r["correct"] for r in W),
             budget=sum((not r["parsed"]) and r["n_gen"] >= 600 for r in W), two_letter=0, lenient=0, lenient_correct=0)
    for r in W:
        if r["parsed"]:
            continue
        t = r["text"].strip()
        hit = next((re.findall(p, t) for p in LENIENT if re.findall(p, t)), [])
        if hit:
            it = grid_item(grid(r["grid"]), r["t"], triples(r["grid"])[r["t"]], r["seq"], r["feat"], "L")
            d["lenient"] += 1
            d["lenient_correct"] += it["opts"].get(hit[-1]) == r["target"]
        elif re.search(r"\b[A-Z]{2}\b|[A-Z][-*\s][A-Z]\b", t[-80:]):
            d["two_letter"] += 1
    js[m + " written"] = d
    if m in MODELS:
        for k in tot:
            tot[k] += d[k]
    out.append(f"  {m}{' (exploratory)' if m in EXPL else ''}: {d}")
js["written, four registered models"] = tot
out.append(f"  four registered models: {tot}")
txt = "\n".join(out)
print(txt)
open("results/p17_sensitivity.txt", "w").write(txt + "\n")
json.dump(js, open("results/p17_sensitivity.json", "w"), indent=1)
