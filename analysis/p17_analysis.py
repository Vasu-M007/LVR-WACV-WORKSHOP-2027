"""P17 (PREREG amendment 29) registered analysis: one source per object, or one source per feature?

Behaviour (results/<model>/p17_<tag>.jsonl). Item-level indicators; grid bootstrap (sets for boxes), 4000 resamples,
95% percentile intervals. For a split-source item (S2, X2) asking feature f of q: matched value = f of the source the
instruction names for f (colour: b, shape: c); other value = f of the other source; bystander = the mean rate of the
six values of cells outside {q, b, c} (boxes: the one other box).
  measurable arm: readback >= 0.80 and S2 any-source rate P(answer in {matched, other}) >= 0.40
  H29a  Delta = P(matched) - P(other) over S2 items (both clause orders, both features), labelled text
        intrusion I = P(other) - bystander;  order effect = accuracy on the feature named last - named first
        verdict: FEATURE-CONDITIONED if Delta's lower bound > 0 and I's upper bound < 0.10;
                 SINGLE ADDRESS if Delta's interval lies inside [-0.10, +0.10] and the order-effect interval excludes 0;
                 otherwise PARTIAL (estimates reported)
  secondary: S1 over-update (source's value on the untouched feature - bystander) and spill reduction (S1 over-update -
        I); the same H29a quantities in images, under the alternative question (LQ), for the two-exchange family (X2;
        measurable if O2 accuracy >= 0.25 and X2 any-source >= 0.40), and for boxes; the whole-tile answer (LJ); X1d
        over-update with the distractor first / last and the distractor-cell rate; mention only; image dependence (AO);
        written reasoning (descriptive, 40 items).
Interchange (results/<model>/p17_interchange_<tag>.jsonl), labelled text. m = the stated source of the asked feature,
o = the other source; share at m minus share at o, patched answers.
  PC   s0 sources (whole copy from b): b-share effect (patched - unpatched) >= 0.10, 95% interval above 0, at the
       pre-specified layer (each model's P16 peak; Ministral: fixed from its practice-grid pilot before registration)
  H29b E = (share at m - share at o | s2 sources) - (same | sf sources) at that layer; pair-cluster bootstrap over
       source-target grid pairs, 95% interval. FEATURE-SPECIFIC ADDRESS if the lower bound > 0; SINGLE ADDRESS if the
       interval lies inside [-0.10, +0.10] while the s2 any-source effect (b + c share, s2 - sf) has its lower bound
       > 0; otherwise INCONCLUSIVE. Window profile (0.5-0.9 of depth) with 99% intervals: reported, not tested.
"General" = the same verdict in every measurable model and in at least three models.
Usage: PYTHONPATH=$PWD python analysis/p17_analysis.py [--tag conf] [--dry]"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np

MODELS = ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit", "qwen2.5-vl-32b-4bit", "ministral3-14b",
          "idefics3-8b"]   # idefics3-8b: exploratory arm (addendum 29a)
PRIMARY_LAYER = {"internvl3.5-8b": 25, "qwen2.5-vl-7b": 22, "gemma3-27b-4bit": 37, "qwen2.5-vl-32b-4bit": 51,
                 "ministral3-14b": None,   # failed its gate (not run)
                 "idefics3-8b": "pc_max"}   # exploratory (addendum 29a): the window layer with the largest PC, post hoc
WFRACS = [0.5, 0.6, 0.7, 0.8, 0.9]
NB = 4000

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="conf")
ap.add_argument("--dry", action="store_true", help="compute everything, print only row counts (for pilot data)")
ap.add_argument("--out", default="results/p17_report.txt")
ap.add_argument("--json", default="results/p17_registered.json")
ap.add_argument("--ministral_layer", type=int, default=None)
ap.add_argument("--models", nargs="+", default=None, help="restrict to these models")
a = ap.parse_args()
if a.ministral_layer is not None:
    PRIMARY_LAYER["ministral3-14b"] = a.ministral_layer


class Est:
    """Estimands that are differences of means of item values over subsets, with cluster bootstrap."""
    def __init__(self, clusters):
        self.cl = sorted(clusters)
        self.rng = np.random.default_rng(0)
        self.picks = [self.rng.integers(0, len(self.cl), len(self.cl)) for _ in range(NB)]

    def run(self, terms, alpha=0.05):
        """terms: [(sign, {cluster: [values]})]; estimate = sum of sign * mean(values over all clusters)."""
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


def by_cluster(rows, fn, key="grid"):
    d = defaultdict(list)
    for r in rows:
        v = fn(r)
        if v is not None:
            d[r[key]].append(float(v))
    return d


def outcome(r):
    """matched / other / bystander indicators for a split-source item (grid or boxes)."""
    vals, p = r["vals"], r["pred"]
    fsrc = {"color": r["b"], "shape": r["c"], "kind": r["c"]}
    m, o = fsrc[r["feat"]], (r["c"] if fsrc[r["feat"]] == r["b"] else r["b"])
    rest = [k for k in range(len(vals)) if k not in (r["q"], r["b"], r["c"])]
    return dict(m=p == vals[m], o=p == vals[o], by=sum(p == vals[k] for k in rest) / len(rest),
                late=None)


def named_last(r):
    """For S2/X2 items: is the asked feature the one whose clause (or exchange) comes last?"""
    first = {"S2cs": "color", "S2sc": "shape", "X2cs": "color", "X2sc": "shape", "S2ck": "color", "S2kc": "kind"}[r["seq"]]
    return r["feat"] != first


def h29a(E, rows, label):
    S2 = [r for r in rows if r["family"] in ("S2", "X2")]
    rb = [r for r in rows if r["family"] == "RB"]
    if not S2:
        return None
    res = dict(n=len(S2))
    res["readback"] = E.run([(1, by_cluster(rb, lambda r: r["correct"]))]) if rb else None
    res["any_source"] = E.run([(1, by_cluster(S2, lambda r: outcome(r)["m"] or outcome(r)["o"]))])
    res["delta"] = E.run([(1, by_cluster(S2, lambda r: outcome(r)["m"] - outcome(r)["o"]))])
    res["intrusion"] = E.run([(1, by_cluster(S2, lambda r: outcome(r)["o"] - outcome(r)["by"]))])
    res["order_effect"] = E.run([(1, by_cluster([r for r in S2 if named_last(r)], lambda r: r["correct"])),
                                 (-1, by_cluster([r for r in S2 if not named_last(r)], lambda r: r["correct"]))])
    res["matched_rate"] = E.run([(1, by_cluster(S2, lambda r: outcome(r)["m"]))])
    res["other_rate"] = E.run([(1, by_cluster(S2, lambda r: outcome(r)["o"]))])
    meas = (res["readback"] is None or res["readback"][0] >= 0.80) and res["any_source"][0] >= 0.40
    d, i, oe = res["delta"], res["intrusion"], res["order_effect"]
    if not meas:
        v = "NOT MEASURABLE"
    elif d[1] > 0 and i[2] < 0.10:
        v = "FEATURE-CONDITIONED"
    elif d[1] >= -0.10 and d[2] <= 0.10 and (oe[1] > 0 or oe[2] < 0):
        v = "SINGLE ADDRESS"
    else:
        v = "PARTIAL"
    res["measurable"], res["verdict"], res["label"] = meas, v, label
    return res


def spill(E, rows, feats):
    """S1: the source's value on the untouched feature minus bystander; boxes use colour / kind."""
    S1 = [r for r in rows if r["family"] == "S1"]
    moved = {"S1c": "color", "S1s": "shape", "S1k": "kind"}

    def ov(r):
        if r["feat"] == moved[r["seq"]]:
            return None
        vals, p = r["vals"], r["pred"]
        rest = [k for k in range(len(vals)) if k not in (r["q"], r["b"])]
        return (p == vals[r["b"]]) - sum(p == vals[k] for k in rest) / len(rest)
    return E.run([(1, by_cluster(S1, ov))]), E.run([(1, by_cluster([r for r in S1 if r["feat"] == moved[r["seq"]]],
                                                                    lambda r: r["correct"]))])


report, summary = [], {}
for model in (a.models or MODELS):
    path = f"results/{model}/p17_{a.tag}.jsonl"
    if not os.path.exists(path):
        continue
    rows = [json.loads(l) for l in open(path)]
    G = [r for r in rows if r["task"] == "grid"]
    Bx = [r for r in rows if r["task"] == "boxes"]
    EG = Est({r["grid"] for r in G})
    out = {}
    for cond, label in (("L", "grid, labelled text"), ("A", "grid, image"), ("LQ", "grid, text, alternative question")):
        R = [r for r in G if r["cond"] == cond or (cond == "LQ" and r["cond"] == "L" and r["family"] == "RB")]
        out[f"S2 {label}"] = h29a(EG, [r for r in R if r["family"] in ("S2", "RB")], f"S2 {label}")
        if cond != "LQ":
            out[f"S1 over-update, {label}"] = spill(EG, [r for r in G if r["cond"] == cond], None)
            if out[f"S2 {label}"]:
                ov = out[f"S1 over-update, {label}"][0]
                out[f"spill reduction (S1 over-update - S2 intrusion), {label}"] = EG.run(
                    [(1, by_cluster([r for r in G if r["cond"] == cond and r["family"] == "S1"],
                                    lambda r: None if r["feat"] == {"S1c": "color", "S1s": "shape"}[r["seq"]] else
                                    (r["pred"] == r["vals"][r["b"]]) - sum(r["pred"] == r["vals"][k] for k in range(9)
                                                                           if k not in (r["q"], r["b"])) / 7)),
                     (-1, by_cluster([r for r in G if r["cond"] == cond and r["family"] == "S2"],
                                     lambda r: outcome(r)["o"] - outcome(r)["by"]))])
            O2 = [r for r in G if r["cond"] == cond and r["family"] == "O2"]
            out[f"O2 accuracy, {label}"] = EG.run([(1, by_cluster(O2, lambda r: r["correct"]))]) if O2 else None
            X = [r for r in G if r["cond"] == cond and r["family"] in ("X2", "RB")]
            hx = h29a(EG, X, f"X2 {label}")
            if hx and out[f"O2 accuracy, {label}"] and out[f"O2 accuracy, {label}"][0] < 0.25:
                hx["measurable"], hx["verdict"] = False, "NOT MEASURABLE (O2 < 0.25)"
            out[f"X2 {label}"] = hx
            for pos in ("first", "last"):
                X1 = [r for r in G if r["cond"] == cond and r["family"] == "X1d" and r["seq"].endswith(pos)]
                untouched = [r for r in X1 if r["feat"] != r["seq"].split("_")[1]]
                out[f"X1d over-update, distractor {pos}, {label}"] = EG.run(
                    [(1, by_cluster(untouched, lambda r: r["pred"] == r["vals"][r["b"]]))])
                out[f"X1d distractor-cell answers, distractor {pos}, {label}"] = EG.run(
                    [(1, by_cluster(X1, lambda r: r["pred"] in (r["vals"][r["d"]], r["vals"][r["e"]])))])
            M0 = [r for r in G if r["cond"] == cond and r["family"] == "M0"]
            out[f"mention only: b or c answers, {label}"] = EG.run(
                [(1, by_cluster(M0, lambda r: r["pred"] in (r["vals"][r["b"]], r["vals"][r["c"]])))])
    AO = [r for r in G if r["cond"] == "AO"]
    out["image dependence: readback follows the image shown (AO)"] = EG.run([(1, by_cluster(AO, lambda r: r["correct"]))]) if AO else None
    LJ = [r for r in G if r["cond"] == "LJ"]
    for fam in ("S0", "S2", "X2", "O2"):
        for lab in ("conj", "b", "c", "rev", "q", "d"):
            sub = [r for r in LJ if r["family"] == fam]
            if sub:
                out[f"whole-tile answer after {fam}: {lab}"] = EG.run([(1, by_cluster(sub, lambda r, lab=lab: r["pred"] == lab))])
    for seq in ("S2cs", "S2sc", "X2cs", "X2sc"):
        sub = [r for r in LJ if r["seq"] == seq]
        if sub:
            out[f"whole-tile answer after {seq}: c tile - b tile"] = EG.run(
                [(1, by_cluster(sub, lambda r: (r["pred"] == "c") - (r["pred"] == "b")))])
    if Bx:
        EB = Est({r["grid"] for r in Bx})
        out["S2 boxes, text"] = h29a(EB, [r for r in Bx if r["family"] in ("S2", "RB")], "S2 boxes, text")
        S1b = [r for r in Bx if r["family"] == "S1"]

        def ovb(r):
            if r["feat"] == {"S1c": "color", "S1k": "kind"}[r["seq"]]:
                return None
            rest = [k for k in range(4) if k not in (r["q"], r["b"])]
            return (r["pred"] == r["vals"][r["b"]]) - sum(r["pred"] == r["vals"][k] for k in rest) / len(rest)
        out["S1 over-update, boxes, text"] = EB.run([(1, by_cluster(S1b, ovb))])
        out["S0 accuracy, boxes, text"] = EB.run([(1, by_cluster([r for r in Bx if r["family"] == "S0"], lambda r: r["correct"]))])
    wp = f"results/{model}/p17_{a.tag}_written.jsonl"
    if os.path.exists(wp):
        W = [json.loads(l) for l in open(wp)]
        out["written: n, parsed, correct, matched, other"] = [len(W), sum(r["parsed"] for r in W),
                                                               sum(r["correct"] for r in W),
                                                               sum(r["pred"] == r["vals"][{"color": r["b"], "shape": r["c"]}[r["feat"]]] for r in W),
                                                               sum(r["pred"] == r["vals"][{"color": r["c"], "shape": r["b"]}[r["feat"]]] for r in W)]
    # interchange
    ip = f"results/{model}/p17_interchange_{a.tag}.jsonl"
    if os.path.exists(ip):
        I = [json.loads(l) for l in open(ip)]
        NL = I[0]["n_layers"]
        lo_g = min(r["grid"] for r in I)
        n_g = max(r["grid"] for r in I) - lo_g + 1
        pair = lambda g: min(g, lo_g + (g - lo_g + n_g // 2) % n_g)
        for r in I:
            r["pair"] = pair(r["grid"])
        EI = Est({r["pair"] for r in I})
        none = {(r["grid"], r["t"], r["feat"]): r for r in I if r["stype"] == "none"}

        def at(st, layer, fn):
            return by_cluster([r for r in I if r["stype"] == st and r["layer"] == layer], fn, key="pair")

        def at_none(fn):
            return by_cluster(list(none.values()), fn, key="pair")
        Wl = sorted({round(f * NL) for f in WFRACS})
        prof = {}
        for layer in sorted({r["layer"] for r in I if r.get("layer") is not None}):
            s2 = [r for r in I if r["stype"] in ("s2cs", "s2sc") and r["layer"] == layer]
            alpha = 0.01 if layer in Wl else 0.05
            prof[layer] = dict(
                PC=EI.run([(1, at("s0", layer, lambda r: r["at_b"])), (-1, at_none(lambda r: r["at_b"]))], alpha),
                E=EI.run([(1, by_cluster(s2, lambda r: r["at_m"] - r["at_o"], key="pair")),
                          (-1, at("sf", layer, lambda r: r["at_m"] - r["at_o"]))], alpha),
                any=EI.run([(1, by_cluster(s2, lambda r: r["at_b"] + r["at_c"], key="pair")),
                            (-1, at("sf", layer, lambda r: r["at_b"] + r["at_c"]))], alpha),
                last_minus_first=EI.run([(1, by_cluster(s2, lambda r: (r["at_c"] - r["at_b"]) if r["stype"] == "s2cs"
                                                        else (r["at_b"] - r["at_c"]), key="pair")),
                                         (-1, at("sf", layer, lambda r: 0.0))], alpha))
        L0 = PRIMARY_LAYER[model]
        if L0 == "pc_max":
            L0 = max(Wl, key=lambda l: prof[l]["PC"][0])
        res = dict(layer=L0, n_layers=NL, profile=prof, exploratory=model == "idefics3-8b")
        if L0 is not None and L0 in prof:
            P = prof[L0]
            pc = EI.run([(1, at("s0", L0, lambda r: r["at_b"])), (-1, at_none(lambda r: r["at_b"]))], 0.05)
            e = EI.run([(1, by_cluster([r for r in I if r["stype"] in ("s2cs", "s2sc") and r["layer"] == L0],
                                       lambda r: r["at_m"] - r["at_o"], key="pair")),
                        (-1, at("sf", L0, lambda r: r["at_m"] - r["at_o"]))], 0.05)
            an = EI.run([(1, by_cluster([r for r in I if r["stype"] in ("s2cs", "s2sc") and r["layer"] == L0],
                                        lambda r: r["at_b"] + r["at_c"], key="pair")),
                         (-1, at("sf", L0, lambda r: r["at_b"] + r["at_c"]))], 0.05)
            if not (pc[0] >= 0.10 and pc[1] > 0):
                v = "NOT MEASURABLE (positive control fails)"
            elif e[1] > 0:
                v = "FEATURE-SPECIFIC ADDRESS"
            elif e[1] >= -0.10 and e[2] <= 0.10 and an[1] > 0:
                v = "SINGLE ADDRESS"
            else:
                v = "INCONCLUSIVE"
            res.update(PC=pc, E=e, any_source=an, verdict=v)
        l0 = [r for r in I if r.get("layer") == 0]
        res["layer0_changes"] = sum(r["pred"] != none[(r["grid"], r["t"], r["feat"])]["pred"] for r in l0)
        out["interchange"] = res
    summary[model] = out
    report.append(f"== {model}")
    for k, v in out.items():
        if a.dry:
            report.append(f"  {k}: computed")
        elif isinstance(v, dict) and "verdict" in v and "profile" not in v:
            report.append(f"  {k}: {v['verdict']}  " + "  ".join(f"{x}={v[x]}" for x in
                          ("n", "readback", "any_source", "delta", "intrusion", "order_effect", "matched_rate", "other_rate")))
        elif k == "interchange":
            report.append(f"  interchange: layer {v['layer']}/{v['n_layers']}: {v.get('verdict')}  PC={v.get('PC')}  "
                          f"E={v.get('E')}  any={v.get('any_source')}  layer-0 changes={v['layer0_changes']}")
            for layer, P in v["profile"].items():
                report.append(f"    layer {layer}: PC={P['PC']} E={P['E']} any={P['any']} last-first={P['last_minus_first']}")
        else:
            report.append(f"  {k}: {v}")
txt = "\n".join(report)
print(txt)
if not a.dry:
    open(a.out, "w").write(txt + "\n")
    json.dump(summary, open(a.json, "w"), indent=1, default=str)
