"""P19 (PREREG amendment 30) registered analysis: is feature-conditioned retrieval causal when the grid is only an image?

Rows: results/<model>/p19_routes_<tag>.jsonl (experiments/escape/p19_image_routes.py). Cluster = source-target grid
pair (each pair of grids g <-> g + N/2 is one cluster; both directions belong to it); 4000 pair-cluster bootstrap
resamples, percentile intervals. Primary models InternVL3.5-8B and Gemma-3-27B: 97.5% intervals (two primary tests);
secondary models Qwen2.5-VL-7B and -32B: 95% intervals, reported as secondary. All estimates at the layer fixed from the
practice-grid pilot (LAYER below; the 0.5-0.9 window layer with the largest positive-control effect).
  PC   s0 sources (whole copy from b): b-share, patched minus unpatched; measurable if >= 0.10 with its interval > 0.
  E    (share at m - share at o | s2cs, s2sc sources) - (same | sf sources); m = stated source of the asked feature
       (colour: b, shape: c), o = the other source.                                                     [primary]
  Collision-free items (the value the source run answered and the value the target's code book gives the source's
  letter both differ from the target's values at m and o):
  Dc   [(at m - at content) | s2] - [(at m - at content) | sf]     address beyond copying the source's value
  Dl   [(at m - at letter) | s2] - [(at m - at letter) | sf]       address beyond copying the source's letter
  Verdict: NOT MEASURABLE if PC fails or fewer than 95% of patched s2 targets give a valid answer (answer-option mass
  >= 0.5); FEATURE-SPECIFIC ADDRESS if E's lower bound > 0 and the lower bounds of Dc and
  Dl are > 0; MIXED ROUTING if E's lower bound > 0 but Dc or Dl does not exclude 0; SINGLE ADDRESS if E's interval lies
  inside [-0.10, +0.10] while the s2 any-source effect ((b + c share) s2 - sf) has its lower bound > 0; otherwise
  INCONCLUSIVE.
  H30b (secondary, tested) over-update route in images: OU = b-share | x1u - b-share | sf (x1u: the other feature of q and
       b exchanged, the asked feature untouched); ROUTE if its lower bound > 0 (same interval level as E). Also
       reported: OU on collision-free items beyond content and letter (as Dc, Dl).
Reported, not tested: E by feature and by clause order (named last - first), content and letter effects, validity
(answer-option mass >= 0.5) per source type, the window profile (99% intervals), identity (self-patches reproduce the
unpatched answer), source-run accuracy.
Usage: PYTHONPATH=$PWD python analysis/p19_analysis.py [--tag conf] [--dry] [--models ...]"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

PRIMARY = ["internvl3.5-8b", "gemma3-27b-4bit"]
SECONDARY = ["qwen2.5-vl-7b", "qwen2.5-vl-32b-4bit"]
LAYER = {"internvl3.5-8b": 22, "qwen2.5-vl-7b": 22, "gemma3-27b-4bit": 37,   # from the practice-grid pilot,
         "qwen2.5-vl-32b-4bit": 51}                                           # before any confirmatory data (amendment 30)
WFRACS = [0.5, 0.6, 0.7, 0.8, 0.9]
NB = 4000

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="conf")
ap.add_argument("--dry", action="store_true", help="compute everything, print only row counts")
ap.add_argument("--models", nargs="+", default=PRIMARY + SECONDARY)
ap.add_argument("--out", default="results/p19_report.txt")
ap.add_argument("--json", default="results/p19_registered.json")
a = ap.parse_args()


class Est:
    def __init__(self, clusters):
        self.cl = sorted(clusters)
        rng = np.random.default_rng(0)
        self.picks = [rng.integers(0, len(self.cl), len(self.cl)) for _ in range(NB)]

    def run(self, terms, alpha):
        """terms: [(sign, {cluster: [values]})]; estimate = sum of sign * mean over all clusters' values."""
        S = [np.array([sum(t[1].get(c, [])) for c in self.cl], float) for t in terms]
        N = [np.array([len(t[1].get(c, [])) for c in self.cl], float) for t in terms]
        if any(n.sum() == 0 for n in N):
            return None
        est = sum(sg * s.sum() / n.sum() for (sg, _), s, n in zip(terms, S, N))
        bs = []
        for p in self.picks:
            den = [n[p].sum() for n in N]
            if min(den) == 0:
                continue
            bs.append(sum(sg * s[p].sum() / d for (sg, _), s, d in zip(terms, S, den)))
        lo, hi = np.percentile(bs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        return round(float(est), 4), round(float(lo), 4), round(float(hi), 4)


def by(rows, fn):
    d = defaultdict(list)
    for r in rows:
        v = fn(r)
        if v is not None:
            d[r["pair"]].append(float(v))
    return d


def collision_free(r):
    """The source's answered value and the target value its letter codes for both differ from the target's m and o."""
    tv = r["vals"]
    lv = r.get("letter_val")   # None when the source's letter is not in the target's code book
    bad = {tv[r["m"]], tv[r["o"]]}
    return r["s_pred"] not in bad and (lv is None or lv not in bad)


summary, report = {}, []
for model in a.models:
    path = f"results/{model}/p19_routes_{a.tag}.jsonl"
    if not os.path.exists(path):
        continue
    R = [json.loads(l) for l in open(path)]
    NL = R[0]["n_layers"]
    alpha = 0.025 if model in PRIMARY else 0.05
    E = Est({r["pair"] for r in R})
    none = [r for r in R if r["stype"] == "none"]
    P = [r for r in R if r["stype"] in ("s2cs", "s2sc", "s0", "sf", "x1u")]
    out = dict(n_rows=len(R), n_pairs=len(E.cl), n_layers=NL, alpha=alpha,
               role="primary" if model in PRIMARY else "secondary")

    def at(st, layer, rows=None):
        rows = P if rows is None else rows
        return [r for r in rows if (r["stype"] in st if isinstance(st, tuple) else r["stype"] == st) and r["layer"] == layer]

    def effects(L, al, rows=None):
        s2, sf, s0, x1 = at(("s2cs", "s2sc"), L, rows), at("sf", L, rows), at("s0", L, rows), at("x1u", L, rows)
        res = dict(
            PC=E.run([(1, by(s0, lambda r: r["at_b"])), (-1, by(none, lambda r: r["at_b"]))], al),
            E=E.run([(1, by(s2, lambda r: r["at_m"] - r["at_o"])), (-1, by(sf, lambda r: r["at_m"] - r["at_o"]))], al),
            any_source=E.run([(1, by(s2, lambda r: r["at_b"] + r["at_c"])), (-1, by(sf, lambda r: r["at_b"] + r["at_c"]))], al),
            OU=E.run([(1, by(x1, lambda r: r["at_b"])), (-1, by(sf, lambda r: r["at_b"]))], al))
        return res
    prof = {L: effects(L, 0.01) for L in sorted({r["layer"] for r in P})}
    L0 = LAYER.get(model)
    out["profile"] = prof
    if L0 is None or L0 not in prof:
        out["verdict"] = "NO LAYER FIXED"
    else:
        s2, sf, x1 = at(("s2cs", "s2sc"), L0), at("sf", L0), at("x1u", L0)
        main = effects(L0, alpha)
        cf2, cff, cfx = [r for r in s2 if collision_free(r)], [r for r in sf if collision_free(r)], \
            [r for r in x1 if collision_free(r)]
        main["n_collision_free"] = [len(cf2), len(cff), len(cfx)]
        main["E_collision_free"] = E.run([(1, by(cf2, lambda r: r["at_m"] - r["at_o"])),
                                          (-1, by(cff, lambda r: r["at_m"] - r["at_o"]))], alpha)
        main["Dc"] = E.run([(1, by(cf2, lambda r: r["at_m"] - r["at_content"])),
                            (-1, by(cff, lambda r: r["at_m"] - r["at_content"]))], alpha)
        main["Dl"] = E.run([(1, by(cf2, lambda r: r["at_m"] - r["at_letter"])),
                            (-1, by(cff, lambda r: r["at_m"] - r["at_letter"]))], alpha)
        main["content_effect"] = E.run([(1, by(s2, lambda r: r["at_content"])), (-1, by(sf, lambda r: r["at_content"]))], alpha)
        main["letter_effect"] = E.run([(1, by(s2, lambda r: r["at_letter"])), (-1, by(sf, lambda r: r["at_letter"]))], alpha)
        main["OU_beyond_content"] = E.run([(1, by(cfx, lambda r: r["at_b"] - r["at_content"])),
                                           (-1, by(cff, lambda r: r["at_b"] - r["at_content"]))], alpha)
        main["OU_beyond_letter"] = E.run([(1, by(cfx, lambda r: r["at_b"] - r["at_letter"])),
                                          (-1, by(cff, lambda r: r["at_b"] - r["at_letter"]))], alpha)
        for f in ("color", "shape"):
            main[f"E_{f}"] = E.run([(1, by([r for r in s2 if r["feat"] == f], lambda r: r["at_m"] - r["at_o"])),
                                    (-1, by([r for r in sf if r["feat"] == f], lambda r: r["at_m"] - r["at_o"]))], alpha)
        last = lambda r: (r["stype"] == "s2cs") == (r["feat"] == "shape")   # the asked feature's clause comes last
        main["E_named_last_minus_first"] = E.run([(1, by([r for r in s2 if last(r)], lambda r: r["at_m"] - r["at_o"])),
                                                  (-1, by([r for r in s2 if not last(r)], lambda r: r["at_m"] - r["at_o"]))], alpha)
        main["valid"] = {st: round(sum(r["option_mass"] >= 0.5 for r in at(st, L0)) / max(1, len(at(st, L0))), 4)
                         for st in ("s2cs", "s2sc", "s0", "sf", "x1u")}
        main["valid"]["none"] = round(sum(r["option_mass"] >= 0.5 for r in none) / len(none), 4)
        pc, e, dc, dl, an = main["PC"], main["E"], main["Dc"], main["Dl"], main["any_source"]
        val2 = [r["option_mass"] >= 0.5 for r in s2]
        main["valid_s2"] = round(sum(val2) / len(val2), 4)
        if not (pc[0] >= 0.10 and pc[1] > 0):
            v = "NOT MEASURABLE (positive control fails)"
        elif main["valid_s2"] < 0.95:
            v = "NOT MEASURABLE (valid answers < 0.95 among patched s2 targets)"
        elif e[1] > 0 and dc is not None and dl is not None and dc[1] > 0 and dl[1] > 0:
            v = "FEATURE-SPECIFIC ADDRESS"
        elif e[1] > 0:
            v = "MIXED ROUTING"
        elif e[1] >= -0.10 and e[2] <= 0.10 and an[1] > 0:
            v = "SINGLE ADDRESS"
        else:
            v = "INCONCLUSIVE"
        main["verdict"] = v
        main["H30b"] = "ROUTE" if main["OU"][1] > 0 else "NO ROUTE"
        out.update(layer=L0, main=main)
    S = [r for r in R if r["stype"] == "self"]
    # identity: the self-patched answer (nine-code argmax) against the unpatched row's answer. The rows' own
    # same_as_none flag compared with the harness argmax over all options (extra letters included), which differs in
    # the rare items whose unpatched top option is a letter outside the code book (reporting fix, 10 Oct, after the
    # InternVL data; no estimand uses it)
    none_pred = {(r["grid"], r["t"], r["feat"]): r["pred"] for r in none}
    out["identity"] = dict(n=len(S), same=sum(r["pred"] == none_pred[(r["grid"], r["t"], r["feat"])] for r in S),
                           max_abs_score_diff=max((r["max_abs_score_diff"] for r in S), default=None))
    src = defaultdict(list)
    for r in R:
        if r["stype"].startswith("source:"):
            src[r["stype"]].append(r["correct"])
    out["source_accuracy"] = {k: round(sum(v) / len(v), 4) for k, v in sorted(src.items())}
    summary[model] = out
    report.append(f"== {model} ({out['role']}; {out['n_pairs']} pairs; {100 * (1 - alpha):.1f}% intervals)")
    if a.dry:
        report.append(f"  rows {len(R)}: computed")
        continue
    if "main" in out:
        m = out["main"]
        report.append(f"  layer {out['layer']}/{NL}: {m['verdict']}; H30b {m['H30b']}")
        for k in ("PC", "E", "any_source", "E_collision_free", "Dc", "Dl", "content_effect", "letter_effect",
                  "E_color", "E_shape", "E_named_last_minus_first", "OU", "OU_beyond_content", "OU_beyond_letter",
                  "n_collision_free", "valid"):
            report.append(f"  {k}: {m[k]}")
    report.append(f"  identity: {out['identity']}  source accuracy: {out['source_accuracy']}")
    for L, p in prof.items():
        report.append(f"    layer {L} ({L / NL:.2f}): " + "  ".join(f"{k}={v}" for k, v in p.items()))
txt = "\n".join(report)
print(txt)
if not a.dry:
    open(a.out, "w").write(txt + "\n")
    json.dump(summary, open(a.json, "w"), indent=1, default=str)
