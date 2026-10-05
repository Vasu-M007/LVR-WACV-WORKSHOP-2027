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

# ---------------------------------------------------------------- registered primaries (Amendment 26), families pooled
print("\n" + "=" * 100 + "\nREGISTERED (Amendment 26): families pooled, per model and format\n" + "=" * 100)
REG = []
for m in MODELS:
    p = f"results/{m}/p14_compose{SUF}.jsonl"
    if not os.path.exists(p):
        continue
    d = pd.read_json(p, lines=True).drop_duplicates("id", keep="last")
    for c in ("correct", "ident", "follows_hint"):
        d[c] = d[c].astype(float)
    d["base"] = d.fam + "|" + d.grid.astype(str) + "|" + d.seq.astype(str) + "|" + d.q.astype(str)
    W = d.pivot_table(index=["base", "grid", "cond"], columns="task", values=["correct", "ident", "follows_hint"], aggfunc="first")
    W.columns = [f"{a}_{b}" for a, b in W.columns]
    W = W.reset_index()
    print(f"\n## {m}")
    for cond, w in W.groupby("cond"):
        r = dict(model=m, cond=cond)
        need = lambda *t: all(f"correct_{x}" in w and w[f"correct_{x}"].notna().all() for x in t)
        if need("coord", "payload"):
            r["H14a"] = ci(gb(w.assign(v=w.correct_coord - w.correct_payload), "v"))
            co = d[(d.cond == cond) & (d.task == "coord")]
            r["H14b"] = ci(gb(co.assign(v=co.ident - (1 - co.correct - co.ident) / 7), "v"))
            r["H14b"]["pass"] = r["H14b"]["lo"] > 0
        if need("hint", "payload", "wronghint"):
            r["H14c_acc"] = ci(gb(w.assign(v=w.correct_hint - w.correct_payload), "v"))
            r["H14c_follow"] = ci(gb(w.assign(v=w.follows_hint_wronghint), "v"))
            r["H14c_pass"] = r["H14c_acc"]["lo"] > 0 and r["H14c_follow"]["lo"] > 1 / 9
        if need("hint_koq", "hint_koctl", "hint_kosrc", "hint"):
            r["H14e"] = ci(gb(w.assign(v=w.correct_hint_koq - w.correct_hint_koctl), "v"))
            r["H14e_ctl"] = ci(gb(w.assign(v=w.correct_hint - w.correct_hint_kosrc), "v"))
            r["H14e_stale"] = ci(gb(w.assign(v=w.ident_hint_koctl - w.ident_hint_koq), "v"))
            r["H14e_pass"] = r["H14e"]["lo"] > 0 and r["H14e_ctl"]["lo"] > 0
        for t in ("qfirst", "cbfirst"):
            if need(t, "payload"):
                r[f"H14f_{t}"] = ci(gb(w.assign(v=w[f"ident_{t}"] - w.ident_payload), "v"), a=0.025)
                r[f"H14f_{t}"]["pass"] = r[f"H14f_{t}"]["lo"] > 0 or r[f"H14f_{t}"]["hi"] < 0
        for t in ("payload", "coord", "hint", "readback", "hint_koq", "hint_koctl", "hint_kosrc", "colour", "qfirst", "cbfirst"):
            if f"correct_{t}" in w:
                r[f"acc_{t}"] = float(w[f"correct_{t}"].mean())
                r[f"stale_{t}"] = float(w[f"ident_{t}"].mean())
        REG.append(r)
        g = lambda k: fmt(r[k]) if k in r else "--"
        print(f"  [{cond}] acc: " + ", ".join(f"{t} {r[f'acc_{t}']:.3f}" for t in ("payload", "coord", "hint", "readback", "colour") if f"acc_{t}" in r))
        print(f"    H14a coord - payload {g('H14a')}")
        print(f"    H14b identity default in coord {g('H14b')} -> {'PASS' if r.get('H14b', {}).get('pass') else 'fails'}")
        print(f"    H14c hint - payload {g('H14c_acc')}; wrong hint followed {g('H14c_follow')} -> {'PASS' if r.get('H14c_pass') else 'fails'}")
        print(f"    H14e hint_koq - hint_koctl (acc) {g('H14e')}; stale ctl - q {g('H14e_stale')}; positive control hint - kosrc "
              f"{g('H14e_ctl')} -> {'PASS' if r.get('H14e_pass') else 'fails'}")
        for t in ("qfirst", "cbfirst"):
            print(f"    H14f stale({t}) - stale(payload) {g(f'H14f_{t}')} (97.5%) -> {'PASS' if r.get(f'H14f_{t}', {}).get('pass') else 'fails'}")
    # H14d: [readback - hint](image) - [readback - hint](text), paired by base item
    if {"correct_readback", "correct_hint"} <= set(W.columns):
        L = W[W.cond == "L_txt_labelled"].set_index("base")
        A = W[W.cond == "A_img_grid"].set_index("base")
        j = L[["grid", "correct_readback", "correct_hint"]].join(A[["correct_readback", "correct_hint"]], rsuffix="_A", how="inner")
        if len(j):
            j["v"] = (j.correct_readback_A - j.correct_hint_A) - (j.correct_readback - j.correct_hint)
            h = ci(gb(j.reset_index(), "v"))
            h["pass"] = h["lo"] > 0
            REG.append(dict(model=m, cond="both", H14d=h))
            print(f"  H14d (readback - hint) image minus text {fmt(h)} -> {'PASS' if h['pass'] else 'fails'}")
if not SUF:
    json.dump(REG, open("results/p14_registered.json", "w"), indent=1)
