"""P14 analysis (where vs what; address hints; answer-interface position). Grid bootstrap (4000) throughout.

Usage: PYTHONPATH=$PWD .venv/bin/python analysis/p14_analysis.py [suffix]   (suffix: "" confirmatory, "_pilot")
Writes results/p14_summary.json (confirmatory only) and prints the report."""
import json
import os
import sys

import numpy as np
import pandas as pd

SUF = sys.argv[1] if len(sys.argv) > 1 else ""
MODELS = ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit", "qwen2.5-vl-32b-4bit"]
NB = 4000


def gb(df, num, den=None, seed=0):
    """Grid bootstrap of sum(num)/sum(den); row 0 = observed."""
    grids = np.array(sorted(df.grid.unique()))
    gi = df.grid.map({g: i for i, g in enumerate(grids)}).to_numpy()
    s = np.bincount(gi, weights=df[num].to_numpy(float), minlength=len(grids))
    n = np.bincount(gi, weights=(df[den].to_numpy(float) if den else np.ones(len(df))), minlength=len(grids))
    w = np.vstack([np.ones(len(grids)), np.random.default_rng(seed).multinomial(len(grids), [1 / len(grids)] * len(grids), size=NB)])
    return (w @ s) / np.maximum(w @ n, 1e-9)


def ci(v, a=0.05):
    return dict(est=float(v[0]), lo=float(np.percentile(v[1:], 100 * a / 2)), hi=float(np.percentile(v[1:], 100 * (1 - a / 2))))


fmt = lambda c: f"{c['est']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"
OUT = []
for m in MODELS:
    p = f"results/{m}/p14_compose{SUF}.jsonl"
    if not os.path.exists(p):
        continue
    d = pd.read_json(p, lines=True).drop_duplicates("id", keep="last")
    d["item"] = d.cond + "|" + d.fam + "|" + d.grid.astype(str) + "|" + d.seq.astype(str) + "|" + d.q.astype(str)
    for c in ("correct", "ident", "inverse", "partial", "follows_hint"):
        d[c] = d[c].astype(bool)
    d["other"] = ~(d.correct | d.ident | d.inverse | d.partial | d.follows_hint)
    print(f"\n## {m}  (n rows {len(d)})")
    for (cond, fam), x in d.groupby(["cond", "fam"]):
        print(f"  [{cond} | {fam}]")
        for t, y in x.groupby("task"):
            print(f"    {t:9s} n={len(y):4d} acc {y.correct.mean():.3f} ident {y.ident.mean():.3f} inverse {y.inverse.mean():.3f} "
                  f"partial {y.partial.mean():.3f} hint {y.follows_hint.mean():.3f} other {y.other.mean():.3f}")
        w = x.pivot_table(index=["item", "grid"], columns="task", values=["correct", "ident"], aggfunc="first").reset_index()
        w.columns = ["_".join(c).strip("_") for c in w.columns]
        res = dict(model=m, cond=cond, fam=fam, n_items=len(w))
        if {"correct_coord", "correct_payload"} <= set(w.columns):
            w["d_coord"] = w.correct_coord.astype(float) - w.correct_payload.astype(float)
            res["T1_coord_minus_payload"] = ci(gb(w, "d_coord"))
            k = w[w.correct_coord.astype(bool)]
            k = k.assign(err=(~k.correct_payload.astype(bool)).astype(float), st=(k.ident_payload.astype(bool) & ~k.correct_payload.astype(bool)).astype(float))
            res["coord_correct_items"] = int(len(k))
            res["payload_acc_given_coord_correct"] = float(k.correct_payload.astype(float).mean()) if len(k) else None
            res["T2_stale_share_of_errors_given_coord_correct"] = ci(gb(k, "st", "err")) if k.err.sum() > 0 else None
            tab = pd.crosstab(w.correct_coord.astype(bool), w.correct_payload.astype(bool))
            print(f"    paired: coord - payload accuracy {fmt(res['T1_coord_minus_payload'])}; payload accuracy when coord "
                  f"correct {res['payload_acc_given_coord_correct'] if res['payload_acc_given_coord_correct'] is None else round(res['payload_acc_given_coord_correct'], 3)}"
                  + (f"; stale share of payload errors when coord correct {fmt(res['T2_stale_share_of_errors_given_coord_correct'])}"
                     if res.get("T2_stale_share_of_errors_given_coord_correct") else ""))
            print("    crosstab (rows coord correct, cols payload correct):", tab.to_dict())
        for t in ("hint", "qfirst", "cbfirst", "colour"):
            if {f"correct_{t}", "correct_payload"} <= set(w.columns):
                w[f"dacc_{t}"] = w[f"correct_{t}"].astype(float) - w.correct_payload.astype(float)
                w[f"dst_{t}"] = w[f"ident_{t}"].astype(float) - w.ident_payload.astype(float)
                res[f"{t}_acc_minus_payload"] = ci(gb(w, f"dacc_{t}"))
                res[f"{t}_stale_minus_payload"] = ci(gb(w, f"dst_{t}"))
                print(f"    {t:9s} vs payload: acc {fmt(res[f'{t}_acc_minus_payload'])}  stale {fmt(res[f'{t}_stale_minus_payload'])}")
        y = x[x.task == "hint"]
        if len(y):
            res["hint_stale"] = ci(gb(y.assign(v=y.ident.astype(float)), "v"))
        y = x[x.task == "wronghint"]
        if len(y):
            res["wronghint_follows"] = ci(gb(y.assign(v=y.follows_hint.astype(float)), "v"))
            print(f"    wrong hint followed {fmt(res['wronghint_follows'])} (chance 1/9)")
        OUT.append(res)
if not SUF:
    json.dump(OUT, open("results/p14_summary.json", "w"), indent=1)
