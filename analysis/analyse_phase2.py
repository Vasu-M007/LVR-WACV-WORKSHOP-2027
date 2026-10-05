"""Phase-2 analyses (PREREG amendment 5), each applying its pre-registered decision rule. Sections run only when their
data exist. Writes results/phase2_report.txt. Usage: python analysis/analyse_phase2.py [p1 p2 p3 p4 p5 p6 p7]"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd

from gridsim.stats import Boot

MODELS = ["qwen2.5-vl-32b-4bit", "internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit"]
P = ["minimal", "noncancel3"]
out = io.StringIO()
log = lambda *a: print(*a, file=out, flush=True)
want = set(sys.argv[1:]) or {"p1", "p2", "p3", "p3c", "p3e", "p3f", "p4", "p5", "p6", "p7", "p8", "p9", "p9b", "p10", "p11", "p11b", "p9c", "p12", "p13"}


def load(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    d = pd.read_json(path, lines=True)
    d["correct"], d["capture"] = d.correct.astype(bool), d.capture.astype(bool)
    return d


def ci(v):
    lo, hi = np.percentile(v[1:], [2.5, 97.5])
    return v[0], lo, hi


def fmt(v):
    e, lo, hi = ci(v)
    return f"{e:+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("  *" if lo > 0 or hi < 0 else "")


# ------------------------------------------------------------------ P1
if "p1" in want:
    log("=" * 100 + "\nP1: labelled-text baseline (fresh grids 160-219)\n" + "=" * 100)
    for m in MODELS:
        d = load(f"results/{m}/p1_labelled.jsonl")
        if d is None:
            continue
        log(f"\n## {m}  ({len(d)} items; conds {sorted(d.cond.unique())})")
        for mode in ("code", "colour"):
            x = d[d["mode"] == mode]
            if x.cond.nunique() < 2:
                continue
            fams = [f for f in ["readback", "minimal", "filler3", "noop3", "chain2", "noncancel3", "noncancel5"] if f in set(x.family)]
            t = x.pivot_table(index="cond", columns="family", values="correct", aggfunc="mean")[fams]
            log(f"  {mode} accuracy:\n" + "\n".join("    " + l for l in t.round(3).to_string().splitlines()))
            B = Boot(x)
            have = set(x.cond)
            r = lambda c1, c2: B.rate(c1, P) - B.rate(c2, P)
            if {"A_img_grid", "B_txt_rows", "L_txt_labelled"} <= have:
                dL, dB = r("A_img_grid", "L_txt_labelled"), r("A_img_grid", "B_txt_rows")
                eL, loL, _ = ci(dL)
                verdict = ("indexing does NOT explain it" if loL > 0 and eL >= 0.5 * dB[0] else
                           "indexing EXPLAINS it" if (loL <= 0 <= ci(dL)[2]) or eL < 0 else "PARTIALLY explained")
                tag = "P1a" if mode == "code" else "P1b"
                log(f"  {tag}: A - L {fmt(dL)} | A - B {fmt(dB)} | ratio {eL / dB[0] if dB[0] else float('nan'):.2f} -> {verdict}")
                log(f"       L - B {fmt(r('L_txt_labelled', 'B_txt_rows'))}")
            if {"L_txt_labelled", "L2_txt_labelled_shuf"} <= have:
                log(f"  P1c: L2 - L {fmt(r('L2_txt_labelled_shuf', 'L_txt_labelled'))}")
            # H10 (Amendment 7): does the image gain ground on labelled text as genuine updates accumulate?
            if {"A_img_grid", "L_txt_labelled"} <= have:
                gap = lambda f: B.rate("A_img_grid", [f]) - B.rate("L_txt_labelled", [f])
                tag = "H10a" if mode == "code" else "H10b"
                log(f"  {tag}: [A - L](noncancel3) - [A - L](minimal) {fmt(gap('noncancel3') - gap('minimal'))}"
                    f" | (exploratory, noncancel5) {fmt(gap('noncancel5') - gap('minimal'))}")
                # exploratory scale check (not registered): an absolute-difference interaction can be produced by the
                # starting level alone, so compare the share of above-chance accuracy each format keeps from 1 swap
                ret = lambda c, f: (B.rate(c, [f]) - 1 / 9) / (B.rate(c, ["minimal"]) - 1 / 9)
                log("  (exploratory) chance-corrected retention vs minimal, R_A - R_L: " + " | ".join(
                    f"{f} {fmt(ret('A_img_grid', f) - ret('L_txt_labelled', f))} (R_A {ret('A_img_grid', f)[0]:+.2f},"
                    f" R_L {ret('L_txt_labelled', f)[0]:+.2f})" for f in ("noncancel3", "noncancel5")))
                if mode == "code":
                    cap = lambda c: B.rate(c, ["noncancel3"], "capture")
                    log(f"  H10c: capture(L) - capture(A), noncancel3 {fmt(cap('L_txt_labelled') - cap('A_img_grid'))}"
                        f" | capture L {cap('L_txt_labelled')[0]:.3f}, A {cap('A_img_grid')[0]:.3f}")
            # row-position profile (minimal + filler3): does labelling remove the position effect?
            y = x[x.family.isin(["minimal", "filler3"])].assign(col=lambda z: z.q % 3)
            prof = y.pivot_table(index="cond", columns="col", values="correct", aggfunc="mean").round(3)
            log("  accuracy by position of the queried cell in its row (0 = first):\n" + "\n".join("    " + l for l in prof.to_string().splitlines()))
            if mode == "code":
                ce = lambda c: B.rate(c, P, "cap_err", "err")
                log("  capture | error: " + "  ".join(f"{c[:6]} {ce(c)[0]:.3f}" for c in sorted(have)))

# ------------------------------------------------------------------ P4
if "p4" in want:
    log("\n" + "=" * 100 + "\nP4: inert-step wording (grids 100-159)\n" + "=" * 100)
    for m in MODELS:
        w = load(f"results/{m}/p4_wording.jsonl")
        c = load(f"results/{m}/swap_confirm.jsonl")
        if w is None or c is None:
            continue
        c = c[(c["mode"] == "colour") & c.cond.isin(["A_img_grid", "B_txt_rows"]) & c.family.isin(["minimal", "noop3"])]
        base = c[c.family == "minimal"].assign(family="minimal")
        w0 = c[c.family == "noop3"].assign(family="noop3_W0")
        ws = [w[w.wording == k].assign(family=f"noop3_{k}") for k in ("W1", "W2")]
        x = pd.concat([base, w0] + ws, ignore_index=True)
        B = Boot(x)
        gap = lambda f: B.rate("A_img_grid", [f]) - B.rate("B_txt_rows", [f])
        log(f"\n## {m}")
        t = x.pivot_table(index="cond", columns="family", values=["correct", "capture"], aggfunc="mean").round(3)
        log("\n".join("    " + l for l in t.to_string().splitlines()))
        for k in ("W0", "W1", "W2"):
            log(f"  H6 with {k}: [A-B](noop3_{k}) - [A-B](minimal) {fmt(gap(f'noop3_{k}') - gap('minimal'))}"
                + ("   <- PRIMARY (32B)" if k == "W1" and m.startswith("qwen2.5-vl-32b") else ""))

# ------------------------------------------------------------------ P3a (masking, code mode)
if "p3" in want:
    log("\n" + "=" * 100 + "\nP3a: answer-position masking, code mode (32B, grids 160-219)\n" + "=" * 100)
    for m in MODELS:
        d = load(f"results/{m}/p3_mask.jsonl")
        if d is None:
            continue
        d["layer"] = d.layer.fillna(-1).astype(int)
        d["cm"] = d["mask"] + "@" + d.layer.astype(str)
        layers = sorted(d.layer[d.layer >= 0].unique())
        order = ["none@-1"] + [f"{k}@{l}" for l in layers for k in ("state", "control")]
        for v in ("correct", "capture"):
            t = d.pivot_table(index="cond", columns="cm", values=v, aggfunc="mean")
            log(f"  {v} (capture = source-code answer):\n" + "\n".join("    " + l for l in t[[c for c in order if c in t]].round(3).to_string().splitlines()))
        x = d.assign(cond=d.cond + "|" + d.cm, family="pooled")
        B = Boot(x)
        rate = lambda c, cm, col: B.rate(f"{c}|{cm}", ["pooled"], col)
        for c in ("B_txt_rows", "A_img_grid"):
            for l in layers:
                cap = rate(c, f"control@{l}", "capture") - rate(c, f"state@{l}", "capture")
                acc_state = rate(c, f"state@{l}", "correct")[0]
                tag = "  <- PRIMARY" if c == "B_txt_rows" and l == 32 else ""
                guard = "  GUARD (state-mask accuracy <= 0.15): wording = access necessary" if c == "B_txt_rows" and l == 32 and acc_state <= 0.15 else ""
                log(f"  {c[:5]} l>={l:2d}: source-code(control) - source-code(state) {fmt(cap)}; acc state {acc_state:.3f} / "
                    f"control {rate(c, f'control@{l}', 'correct')[0]:.3f} / none {rate(c, 'none@-1', 'correct')[0]:.3f}{tag}{guard}")
        if os.path.exists(f"results/{m}/p3_probe.txt"):
            log("  P3b probes:\n" + open(f"results/{m}/p3_probe.txt").read())

# ------------------------------------------------------------------ P3a' (queried-line masking, InternVL)
if "p3" in want:
    for m in MODELS:
        d = load(f"results/{m}/p3_line_mask.jsonl")
        if d is None:
            continue
        log("\n" + "=" * 100 + f"\nP3a': single-cell masking ({m}, code mode, grids 160-219)\n" + "=" * 100)
        d["layer"] = d.layer.fillna(-1).astype(int)
        layers = sorted(d.layer[d.layer >= 0].unique())
        for cond in ("L_txt_labelled", "A_img_grid"):
            for fam in ("noncancel3", "minimal"):
                x = d[(d.cond == cond) & (d.family == fam)]
                if x.empty:
                    continue
                x = x.assign(cond=x["mask"] + "@" + x.layer.astype(str), family="all")
                B = Boot(x)
                rate = lambda cm, col: B.rate(cm, ["all"], col)
                log(f"  {cond} / {fam}: none acc {rate('none@-1', 'correct')[0]:.3f} capture {rate('none@-1', 'capture')[0]:.3f}")
                for l in layers:
                    pos = rate(f"control@{l}", "correct") - rate(f"target@{l}", "correct")
                    cap = rate(f"control@{l}", "capture") - rate(f"source@{l}", "capture")
                    acc = rate(f"source@{l}", "correct") - rate(f"control@{l}", "correct")
                    prim = "  <- PRIMARY" if cond == "L_txt_labelled" and fam == "noncancel3" and l == 18 else ""
                    log(f"    l>={l:2d} positive control acc(ctl)-acc(tgt) {fmt(pos)} | capture(ctl)-capture(src) {fmt(cap)} | "
                        f"acc(src)-acc(ctl) {fmt(acc)}{prim}")

# ------------------------------------------------------------------ P3c (attention knockout, amendment 10)
if "p3c" in want:
    log("\n" + "=" * 100 + "\nP3c: attention knockout (fresh grids 220-279; amendments 10-11)\n" + "=" * 100)
    for m, mode in [(m, mode) for m in MODELS for mode in ("code", "colour")]:
        d = load(f"results/{m}/p3c_knockout{'_colour' if mode == 'colour' else ''}.jsonl")
        if d is None:
            continue
        d["layer"] = d.layer.fillna(-1).astype(int)
        d["route"] = d.route.fillna("none")
        d["cm"] = d.cell + "|" + d.route + "@" + d.layer.astype(str)
        layers = sorted(int(v) for v in d.layer[d.layer >= 0].unique())
        per_arm = d.groupby("cond").cm.nunique()
        if not layers or (per_arm != 1 + 3 * len(set(d.route) - {"none"}) * len(layers)).any():
            log(f"\n## {m}, {mode} mode: run incomplete ({len(d)} rows), skipped")
            continue
        l0 = layers[0]
        routes = [x for x in ("all", "steps", "readout") if x in set(d.route)]
        log(f"\n## {m}, {mode} mode  ({len(d)} passes; knockout layers {layers}; routes {routes})")
        for cond in ("L_txt_labelled", "A_img_grid"):
            x = d[d.cond == cond]
            if x.empty:
                continue
            B = Boot(x.assign(cond=x.cm))
            r = lambda cm, fams, col="correct": B.rate(cm, fams, col)
            # share of non-stale answers that are correct (chance 1/8): correct / (n - capture), ratio of sums
            u = lambda cm, fams: B.tot(cm, fams, "correct") / np.maximum(B.tot(cm, fams, "n") - B.tot(cm, fams, "capture"), 1e-9)
            NC, ALL = ["noncancel3"], ["minimal", "noncancel3"]
            log(f"  {cond}: unmasked accuracy minimal {r('none|none@-1', ['minimal'])[0]:.3f}, noncancel3 "
                f"{r('none|none@-1', NC)[0]:.3f}; capture {r('none|none@-1', ['minimal'], 'capture')[0]:.3f} / "
                f"{r('none|none@-1', NC, 'capture')[0]:.3f}; non-stale answers correct (noncancel3) {fmt(u('none|none@-1', NC))}")
            pos = r(f"control|all@{l0}", ALL) - r(f"target|all@{l0}", ALL)
            ok = ci(pos)[1] > 0
            log(f"  GATE positive control, acc(control) - acc(target), route all, l>={l0}: {fmt(pos)} -> {'PASS' if ok else 'FAIL: no conclusion for this arm'}")
            for fam in (NC, ["minimal"]):
                for l in layers:
                    for route in routes:
                        dacc = r(f"source|{route}@{l}", fam) - r(f"control|{route}@{l}", fam)
                        dcap = r(f"control|{route}@{l}", fam, "capture") - r(f"source|{route}@{l}", fam, "capture")
                        us = u(f"source|{route}@{l}", fam)
                        tag = "  <- PRIMARY" if cond == "L_txt_labelled" and fam == NC and l == l0 and route == "all" else ""
                        verdict = ""
                        if tag:
                            verdict = (" => computed but overridden" if ci(dacc)[1] > 0 and ci(us)[1] > 1 / 8 else
                                       " => not computed (stale label is a fallback)") if ok else " => gate failed"
                        log(f"    {fam[0]:10s} l>={l:2d} {route:7s}: acc(src) - acc(ctl) {fmt(dacc)} | cap(ctl) - cap(src) "
                            f"{fmt(dcap)} | non-stale correct under src knockout {us[0]:.3f} [{ci(us)[1]:.3f}, {ci(us)[2]:.3f}]{tag}{verdict}")
            # exploratory: in the unmasked pass, on capture items, is the correct colour the model's next choice?
            z = x[(x.cm == "none|none@-1") & x.capture & (x.family == "noncancel3")]
            if len(z):
                nxt = z.apply(lambda w: max((c for c in w.scores if c != w.orig), key=w.scores.get) == w.target, axis=1)
                log(f"  (exploratory) capture items, noncancel3: correct colour is the next choice in {nxt.mean():.3f} (n={len(z)}; chance 1/8)")
        # confirmatory replication on fresh grids (unmasked pass): the labelled-text collapse (H10c; accuracy below chance)
        u0 = d[d.cm == "none|none@-1"]
        if set(u0.cond) >= {"L_txt_labelled", "A_img_grid"}:
            B = Boot(u0)
            cap = B.rate("L_txt_labelled", ["noncancel3"], "capture") - B.rate("A_img_grid", ["noncancel3"], "capture")
            accL = B.rate("L_txt_labelled", ["noncancel3"])
            log(f"  REPLICATION H10c capture(L) - capture(A), noncancel3: {fmt(cap)} | accuracy(L, noncancel3) "
                f"{accL[0]:.3f}, upper 95% bound {np.percentile(accL[1:], 95):.3f} vs chance 1/9 -> "
                f"{'below chance' if np.percentile(accL[1:], 95) < 1 / 9 else 'not shown below chance'}")

# ------------------------------------------------------------------ P3e (lookup heads, amendment 13)
if "p3e" in want:
    log("\n" + "=" * 100 + "\nP3e: lookup heads (code mode; heads chosen on grids 220-249, tested on 250-279)\n" + "=" * 100)
    SETS = ["q", "src", "ctl", "state", "steps"]

    def auc(pos, neg):
        if len(pos) == 0 or len(neg) == 0:
            return float("nan")
        allv = np.concatenate([pos, neg])
        ranks = pd.Series(allv).rank().to_numpy()
        return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

    for m in MODELS:
        if not os.path.exists(f"results/{m}/p3e_items.jsonl"):
            continue
        meta = pd.read_json(f"results/{m}/p3e_items.jsonl", lines=True)
        ko = load(f"results/{m}/p3e_knockout.jsonl")
        log(f"\n## {m}")
        if (meta.split == "eval").sum() == 0:   # selection only (the 32B, amendment 19): head overlap across formats
            from scipy.stats import spearmanr
            sc_ = {}
            for cond in sorted(meta.cond.unique()):
                A = np.load(f"results/{m}/p3e_attention_{cond}.npy").astype(np.float32)
                mc = meta[meta.cond == cond]
                sc_[cond] = (A[mc.row, :, :, 0] + A[mc.row, :, :, 1]).mean(0)
            if len(sc_) == 2:
                T, I = sc_["L_txt_labelled"], sc_["A_img_grid"]
                ov = len(set(np.argsort(-T, axis=None)[:16]) & set(np.argsort(-I, axis=None)[:16]))
                log(f"  selection grids only (amendment 19): Spearman rho of head lookup scores, text vs image "
                    f"{spearmanr(T.ravel(), I.ravel()).correlation:.3f}; top-16 overlap {ov} of 16 "
                    f"({T.size} heads; chance {16 * 16 / T.size:.2f})")
                json.dump({c: {"lookup": np.round(v, 5).tolist()} for c, v in sc_.items()},
                          open(f"results/{m}/p3e_head_scores.json", "w"))
            continue
        scores = {}
        for cond in sorted(meta.cond.unique()):
            A = np.load(f"results/{m}/p3e_attention_{cond}.npy").astype(np.float32)   # items x layers x heads x sets
            mc = meta[meta.cond == cond]
            sel, ev = mc[mc.split == "sel"], mc[mc.split == "eval"]
            look = (A[sel.row, :, :, 0] + A[sel.row, :, :, 1]).mean(0)                # lookup score per (layer, head)
            scores[cond] = (A[mc.row, :, :, 0] + A[mc.row, :, :, 1]).mean(0)
            hs_path = f"results/{m}/p3e_head_scores.json"   # compact per-head summary (the .npy arrays are not in git)
            hs = json.load(open(hs_path)) if os.path.exists(hs_path) else {}
            hs[cond] = {"lookup": np.round(scores[cond], 5).tolist(),
                        "queried": np.round(A[mc.row, :, :, 0].mean(0), 5).tolist(),
                        "source": np.round(A[mc.row, :, :, 1].mean(0), 5).tolist()}
            json.dump(hs, open(hs_path, "w"))
            top = np.argsort(-look, axis=None)[:16]
            tl = [divmod(int(x), A.shape[2]) for x in top]
            delta = sum(A[ev.row, l, h, 1] - A[ev.row, l, h, 0] for l, h in tl)          # source minus queried, top-16 heads
            ev = ev.assign(delta=delta)
            ok = ev[ev.correct | ev.capture]
            grids = np.array(sorted(ok.grid.unique()))
            rng = np.random.default_rng(0)
            boots = []
            for _ in range(2000):
                gs = rng.choice(grids, len(grids))
                z = pd.concat([ok[ok.grid == g] for g in gs])
                boots.append(auc(z[z.correct].delta.to_numpy(), z[z.capture].delta.to_numpy()))
            a0 = auc(ok[ok.correct].delta.to_numpy(), ok[ok.capture].delta.to_numpy())
            lo_, hi_ = np.nanpercentile(boots, [2.5, 97.5])
            tag = "PRIMARY " if cond == "L_txt_labelled" else ""
            log(f"  {cond}: lookup heads (top 16 by attention to the queried + source entries, selection grids): {tl[:8]} ...")
            log(f"    {tag}pointer index (source - queried attention, top-16 heads) predicts correct vs stale answer: AUC "
                f"{a0:.3f} [{lo_:.3f}, {hi_:.3f}] (n correct {int(ok.correct.sum())}, stale {int(ok.capture.sum())}) -> "
                f"{'where the lookup heads look predicts the answer' if lo_ > 0.5 else 'not shown'}")
            for fam in ("minimal", "noncancel3"):
                z = ok[ok.family == fam]
                log(f"      {fam:10s} AUC {auc(z[z.correct].delta.to_numpy(), z[z.capture].delta.to_numpy()):.3f}")
            if ko is not None:
                k = ko[ko.cond == cond]
                base = ev
                for fam_set, name in ((["noncancel3"], "noncancel3"), (["minimal", "noncancel3"], "pooled")):
                    b0 = base[base.family.isin(fam_set)]
                    gr = np.array(sorted(b0.grid.unique()))
                    def rates(df):
                        g = df.groupby("grid")[["capture", "correct"]].agg(["sum", "count"])
                        return g
                    def boot_red(kind, kk):
                        x = k[(k.kind == kind) & (k.k.fillna(-1) == kk) & k.family.isin(fam_set)]
                        cap0 = b0.groupby("grid").capture.agg(["sum", "count"]).reindex(gr)
                        cap1 = x.groupby("grid").capture.agg(["sum", "count"]).reindex(gr)
                        acc0 = b0.groupby("grid").correct.agg(["sum", "count"]).reindex(gr)
                        acc1 = x.groupby("grid").correct.agg(["sum", "count"]).reindex(gr)
                        W = np.vstack([np.ones(len(gr)), np.random.default_rng(1).multinomial(len(gr), [1 / len(gr)] * len(gr), 4000)])
                        red = W @ cap0["sum"].to_numpy() / (W @ cap0["count"].to_numpy()) - W @ cap1["sum"].to_numpy() / (W @ cap1["count"].to_numpy())
                        dacc = W @ acc1["sum"].to_numpy() / (W @ acc1["count"].to_numpy()) - W @ acc0["sum"].to_numpy() / (W @ acc0["count"].to_numpy())
                        return red, dacc
                    r_all, a_all = boot_red("all", -1)
                    log(f"    knockout of the queried entry from the readout, {name}: all heads: stale reduction {fmt(r_all)} | accuracy change {fmt(a_all)}")
                    for kk in sorted(k.k.dropna().unique()):
                        r_top, a_top = boot_red("top", kk)
                        r_rnd, a_rnd = boot_red("rand", kk)
                        prim = "  <- PRIMARY" if (kk == 16 and name == "noncancel3" and cond == "L_txt_labelled") else ""
                        share = r_top - 0.5 * r_all
                        verdict = ""
                        if prim:
                            verdict = (" => a small set of heads carries the stale lookup" if ci(share)[1] > 0 and ci(r_top - r_rnd)[1] > 0
                                       else " => not shown")
                        log(f"      k={int(kk):3d}: top heads: stale reduction {r_top[0]:+.3f} (acc {a_top[0]:+.3f}) | random heads: stale reduction {r_rnd[0]:+.3f} "
                            f"(acc {a_rnd[0]:+.3f}) | top - random {fmt(r_top - r_rnd)} | top - half of all {fmt(share)}{prim}{verdict}")
        tr = load(f"results/{m}/p3e_transfer.jsonl")
        if tr is not None and ko is not None:
            log("  cross-modal transfer (amendment 14): hide the queried entry from the readout in the OTHER arm's top heads")
            for cond in sorted(tr.cond.unique()):
                ev = meta[(meta.cond == cond) & (meta.split == "eval") & (meta.family == "noncancel3")]
                gr = np.array(sorted(ev.grid.unique()))
                W = np.vstack([np.ones(len(gr)), np.random.default_rng(1).multinomial(len(gr), [1 / len(gr)] * len(gr), 4000)])
                rate = lambda df, col: (W @ df.groupby("grid")[col].sum().reindex(gr, fill_value=0).to_numpy()) / (
                    W @ df.groupby("grid").size().reindex(gr, fill_value=0).to_numpy())
                base = rate(ev, "capture")
                kk_ = ko[(ko.cond == cond) & (ko.family == "noncancel3")]
                tt = tr[(tr.cond == cond) & (tr.family == "noncancel3")]
                for k in sorted(tt.k.unique()):
                    r_tr = base - rate(tt[tt.k == k], "capture")
                    r_own = base - rate(kk_[(kk_.kind == "top") & (kk_.k == k)], "capture")
                    r_rnd = base - rate(kk_[(kk_.kind == "rand") & (kk_.k == k)], "capture")
                    prim = "  <- PRIMARY" if (k == 64 and m == "internvl3.5-8b") else ""
                    verdict = ""
                    if prim:
                        verdict = (" => shared heads, causally" if ci(r_tr - r_rnd)[1] > 0 and ci(r_tr - 0.5 * r_own)[1] > 0
                                   else " => not shown")
                    log(f"    {cond[:5]} noncancel3, k={int(k)}: stale reduction with the other arm's heads {fmt(r_tr)} | own heads "
                        f"{r_own[0]:+.3f} | random {r_rnd[0]:+.3f} | transferred - random {fmt(r_tr - r_rnd)} | transferred - "
                        f"half of own {fmt(r_tr - 0.5 * r_own)}{prim}{verdict}")
        if {"L_txt_labelled", "A_img_grid"} <= set(scores):
            from scipy.stats import hypergeom, spearmanr
            a_, b_ = scores["L_txt_labelled"].ravel(), scores["A_img_grid"].ravel()
            rho = spearmanr(a_, b_).correlation
            t1, t2 = set(np.argsort(-a_)[:16]), set(np.argsort(-b_)[:16])
            ov = len(t1 & t2)
            p = hypergeom.sf(ov - 1, len(a_), 16, 16)
            log(f"  cross-modal: Spearman rho of head lookup scores, text vs image arm {rho:.3f}; top-16 overlap {ov} "
                f"(chance {16 * 16 / len(a_):.2f}, hypergeometric p {p:.2g}); shared heads "
                f"{[divmod(int(x), scores['A_img_grid'].shape[1]) for x in sorted(t1 & t2)]}")

# ------------------------------------------------------------------ P3f (move information to the question, amendment 13)
if "p3f" in want:
    log("\n" + "=" * 100 + "\nP3f: the question without the swap steps (code mode, grids 220-279)\n" + "=" * 100)
    for m in MODELS:
        d = load(f"results/{m}/p3f_pointer.jsonl")
        if d is None:
            continue
        d["layer"] = d.layer.fillna(-1).astype(int)
        d["cm"] = d.keyset + "@" + d.layer.astype(str)
        layers = sorted(int(v) for v in d.layer[d.layer >= 0].unique())
        if (d.groupby("cond").cm.nunique() != 1 + 2 * len(layers)).any():
            log(f"\n## {m}: run incomplete, skipped")
            continue
        log(f"\n## {m}  (layers {layers})")
        for cond in sorted(d.cond.unique()):
            x = d[d.cond == cond]
            B = Boot(x.assign(cond=x.cm))
            for fams, name in ((["minimal", "noncancel3"], "pooled"), (["noncancel3"], "noncancel3"), (["minimal"], "minimal")):
                r = lambda cm, col="correct": B.rate(cm, fams, col)
                l0 = layers[0]
                dst = r(f"steps@{l0}", "capture") - r(f"instruction@{l0}", "capture")
                dac = r(f"instruction@{l0}") - r(f"steps@{l0}")
                tag = "  <- PRIMARY" if name == "pooled" else ""
                verdict = (" => without the steps, the lookup lands on the queried cell's original value"
                           if tag and ci(dst)[1] > 0 and ci(dac)[1] > 0 else (" => not shown" if tag else ""))
                log(f"  {cond[:5]} {name:10s}: none acc {r('none@-1')[0]:.3f} stale {r('none@-1', 'capture')[0]:.3f} | steps hidden "
                    f"from l>={l0}: acc {r(f'steps@{l0}')[0]:.3f} stale {r(f'steps@{l0}', 'capture')[0]:.3f} | stale(steps) - "
                    f"stale(instruction) {fmt(dst)} | acc(instruction) - acc(steps) {fmt(dac)}{tag}{verdict}")
                if name == "pooled":
                    log("      by layer (steps hidden from l>=): " + " | ".join(
                        f"l>={l}: acc {r(f'steps@{l}')[0]:.2f} stale {r(f'steps@{l}', 'capture')[0]:.2f}" for l in layers))

# ------------------------------------------------------------------ P2 (state format x codebook format)
if "p2" in want:
    log("\n" + "=" * 100 + "\nP2: state format x codebook format (code mode, grids 160-219)\n" + "=" * 100)
    for m in MODELS:
        leg, p1 = load(f"results/{m}/p2_legend.jsonl"), load(f"results/{m}/p1_labelled.jsonl")
        if leg is None or p1 is None:
            continue
        w = p1[(p1["mode"] == "code") & p1.cond.isin(["A_img_grid", "L_txt_labelled"]) & p1.family.isin(["readback"] + P)]
        w = w.assign(cond=w.cond.map({"A_img_grid": "A_words", "L_txt_labelled": "L_words"}))
        x = pd.concat([w, leg], ignore_index=True)
        t = x.pivot_table(index="cond", columns="family", values=["correct", "capture"], aggfunc="mean").round(3)
        log(f"\n## {m}\n" + "\n".join("    " + l for l in t.to_string().splitlines()))
        B = Boot(x)
        r = lambda c: B.rate(c, P)
        inter = (r("L_legend") - r("L_words")) - (r("A_legend") - r("A_words"))
        log(f"  PRIMARY interaction [L_legend - L_words] - [A_legend - A_words] {fmt(inter)}  (lexical copying predicts > 0)")
        log(f"  L_legend - L_words {fmt(r('L_legend') - r('L_words'))};  A_legend - A_words {fmt(r('A_legend') - r('A_words'))}")
        for c in ("A_words", "L_words", "A_legend", "L_legend"):
            rb = x[(x.cond == c) & (x.family == "readback")].correct.mean()
            mn = x[(x.cond == c) & (x.family == "minimal")].correct.mean()
            log(f"    {c:9s} readback {rb:.3f}  minimal {mn:.3f}")

# ------------------------------------------------------------------ P5 (CoT)
if "p5" in want:
    log("\n" + "=" * 100 + "\nP5: CoT vs silent on the same items (code mode, grids 160-219)\n" + "=" * 100)
    for m in MODELS:
      for fname, T in (("p5_cot", "B_txt_rows"), ("p5b_cot_labelled", "L_txt_labelled")):
        c, s = load(f"results/{m}/{fname}.jsonl"), load(f"results/{m}/p1_labelled.jsonl")
        if c is None or s is None:
            continue
        s = s[s["mode"] == "code"]
        key = lambda z: z.grid.astype(str) + "|" + z.q.astype(str) + "|" + z.seq.astype(str) + "|" + z.cond
        c["k"], s["k"] = key(c), key(s)
        mm = c.merge(s[["k", "correct", "capture"]], on="k", suffixes=("_cot", "_silent"))
        log(f"\n## {m} [{fname}: A vs {T}]: {len(mm)} paired items, CoT parsed {c.parsed.mean():.3f}")
        log("\n".join("    " + l for l in mm.groupby(["family", "cond"])[["correct_cot", "correct_silent", "capture_cot", "capture_silent"]].mean().round(3).to_string().splitlines()))
        mm["item"] = mm.grid.astype(str) + "|" + mm.q.astype(str) + "|" + mm.seq.astype(str)
        fams = [["minimal", "noncancel3"]] + ([["noncancel3"]] if T == "L_txt_labelled" else [])
        for fs in fams:
            w = mm[mm.family.isin(fs)].pivot_table(index="item", columns="cond", values=["correct_cot", "correct_silent"]).astype(float).dropna()
            g_s = (w[("correct_silent", "A_img_grid")] - w[("correct_silent", T)]).to_numpy()
            g_c = (w[("correct_cot", "A_img_grid")] - w[("correct_cot", T)]).to_numpy()
            idx = np.random.default_rng(0).integers(0, len(w), (4000, len(w)))
            prim = "PRIMARY " if (T == "L_txt_labelled") == (fs == ["noncancel3"]) else ""
            for name, v in ((f"silent A-{T[:1]}", g_s), (f"CoT A-{T[:1]}", g_c), (f"{prim}silent gap - CoT gap", g_s - g_c)):
                b = v[idx].mean(1)
                log(f"  {'+'.join(fs):19s} {name:30s} {v.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]")
        if T == "L_txt_labelled":
            # Amendment 12: on the same noncancel3 items, do stale answers fall when the model writes its reasoning?
            # Primary for the 7B and Gemma (labelled arm); image arm secondary. Guard: >= 90% of CoT outputs parse.
            for cond in ("L_txt_labelled", "A_img_grid"):
                z = mm[(mm.family == "noncancel3") & (mm.cond == cond)]
                pr = c[(c.family == "noncancel3") & (c.cond == cond)].parsed.mean()
                v = (z.capture_silent.astype(float) - z.capture_cot.astype(float)).to_numpy()
                b = v[np.random.default_rng(0).integers(0, len(v), (4000, len(v)))].mean(1)
                lo_, hi_ = np.percentile(b, [2.5, 97.5])
                tag = "PRIMARY (Am. 12) " if cond == "L_txt_labelled" else ""
                verdict = ("parse rate < 0.90: no conclusion" if pr < 0.9 else
                           "stale answers fall with written reasoning" if lo_ > 0 else "no reduction shown")
                log(f"  noncancel3 {cond[:5]} {tag}stale silent - stale CoT {v.mean():+.3f} [{lo_:+.3f}, {hi_:+.3f}] "
                    f"(parsed {pr:.2f}) -> {verdict}")

# ------------------------------------------------------------------ P6 (robustness)
if "p6" in want:
    log("\n" + "=" * 100 + "\nP6: robustness (code mode, grids 160-219, pooled)\n" + "=" * 100)
    for m in MODELS:
        r6, p1 = load(f"results/{m}/p6_robust.jsonl"), load(f"results/{m}/p1_labelled.jsonl")
        if r6 is None or p1 is None:
            continue
        p1c = p1[(p1["mode"] == "code") & p1.family.isin(P)]
        Bp = Boot(p1c[p1c.cond.isin(["A_img_grid", "B_txt_rows"])])
        ref = (Bp.rate("A_img_grid", P) - Bp.rate("B_txt_rows", P))
        log(f"\n## {m}: reference P1 A - B {fmt(ref)}")
        for v in ("para", "misalign", "digits"):
            x = r6[r6.variant == v]
            if x.empty:
                continue
            if v == "misalign":   # text arm unchanged: use P1's B
                x = pd.concat([x, p1c[p1c.cond == "B_txt_rows"]], ignore_index=True)
            B = Boot(x)
            dv = B.rate("A_img_grid", P) - B.rate("B_txt_rows", P)
            e, lo, _ = ci(dv)
            ok = lo > 0 and e >= 0.5 * ref[0]
            log(f"  {v:9s} A {x[x.cond == 'A_img_grid'].correct.mean():.3f} B {x[x.cond == 'B_txt_rows'].correct.mean():.3f} "
                f"A - B {fmt(dv)}  ({e / ref[0]:.0%} of reference) -> {'HOLDS' if ok else 'FAILS'}")

# ------------------------------------------------------------------ P7 (shapes)
if "p7" in want:
    log("\n" + "=" * 100 + "\nP7: shapes instead of colours (code mode, grids 160-219)\n" + "=" * 100)
    for m in MODELS:
        x = load(f"results/{m}/p7_shapes.jsonl")
        if x is None:
            continue
        t = x.pivot_table(index="cond", columns="family", values=["correct", "capture"], aggfunc="mean").round(3)
        log(f"\n## {m}\n" + "\n".join("    " + l for l in t.to_string().splitlines()))
        B = Boot(x)
        for c in ("B_shape", "L_shape"):
            log(f"  PRIMARY A_shape - {c} {fmt(B.rate('A_shape', P) - B.rate(c, P))}")

# ------------------------------------------------------------------ P8 (repainted vs moved tiles, amendment 15)
if "p8" in want:
    log("\n" + "=" * 100 + "\nP8: stated (repaint) vs traced (swap) updates (code mode, fresh grids 280-339)\n" + "=" * 100)
    for m in MODELS:
        d = load(f"results/{m}/p8_paint.jsonl")
        if d is None:
            continue
        d["intermediate"] = d.intermediate.astype(bool)
        log(f"\n## {m}")
        fams = ["minimal", "noncancel3", "paint1", "paint3_other", "paint3_same"]
        t = d.groupby(["cond", "family"])[["correct", "capture", "intermediate"]].mean().round(3)
        log("\n".join("    " + l for l in t.to_string().splitlines()))
        B = Boot(d)
        for cond in sorted(d.cond.unique()):
            diff = B.rate(cond, ["noncancel3"], "capture") - B.rate(cond, ["paint3_other"], "capture")
            tag = "  <- PRIMARY" if cond == "L_txt_labelled" else ""
            verdict = ((" => stale answers are specific to traced (moved) updates" if ci(diff)[1] > 0 else " => not shown")
                       if tag else "")
            log(f"  {cond[:5]}: stale(3 swaps) - stale(3 repaints, one of the queried cell) {fmt(diff)}{tag}{verdict}")
            z = d[(d.cond == cond) & (d.family == "paint3_same") & ~d.correct]
            if len(z):
                log(f"        3 repaints of the queried cell: errors = original colour {z.capture.mean():.2f}, an earlier "
                    f"repaint {z.intermediate.mean():.2f} (n errors {len(z)})")
        if {"L_txt_labelled", "A_img_grid"} <= set(d.cond):
            vis = B.rate("A_img_grid", ["paint1", "paint3_other"], "capture") - B.rate("L_txt_labelled", ["paint1", "paint3_other"], "capture")
            log(f"  image - labelled, stale answers under repaints (paint1 + paint3_other): {fmt(vis)}")

# ------------------------------------------------------------------ P9 (question known before the swaps, amendment 16)
if "p9" in want:
    log("\n" + "=" * 100 + "\nP9: question known before the swaps (code mode, grids 280-339)\n" + "=" * 100)
    for m in MODELS:
        d = load(f"results/{m}/p9_query_first.jsonl")
        base = load(f"results/{m}/p8_paint.jsonl")
        if d is None or d.groupby(["cond", "variant", "family"]).size().pipe(lambda n: len(n) < 8 or n.nunique() > 1):
            continue   # missing or still running
        frames = [d.assign(cond=d.cond + "|" + d.variant)]
        if base is not None:
            b = base[base.family.isin(["minimal", "noncancel3"])].copy()
            frames.append(b.assign(cond=b.cond + "|none"))
        x = pd.concat(frames, ignore_index=True)
        log(f"\n## {m}")
        t = x.groupby(["cond", "family"])[["correct", "capture"]].mean().round(3)
        log("\n".join("    " + l for l in t.to_string().splitlines()))
        B = Boot(x)
        for cond in sorted(d.cond.unique()):
            for fam in (["noncancel3"], ["minimal"]):
                ds = B.rate(f"{cond}|neutral", fam, "capture") - B.rate(f"{cond}|query_first", fam, "capture")
                da = B.rate(f"{cond}|query_first", fam) - B.rate(f"{cond}|neutral", fam)
                tag = "  <- PRIMARY" if (cond == "L_txt_labelled" and fam == ["noncancel3"]) else ""
                verdict = ((" => knowing the question first reduces stale answers" if ci(ds)[1] > 0 else " => not shown")
                           if tag else "")
                log(f"  {cond[:5]} {fam[0]:10s}: stale(neutral) - stale(question first) {fmt(ds)} | accuracy gain {fmt(da)}{tag}{verdict}")

# ------------------------------------------------------------------ P9b (where the question is named, amendment 17)
if "p9b" in want:
    log("\n" + "=" * 100 + "\nP9b: naming the queried cell before vs after the state (code mode, grids 280-339)\n" + "=" * 100)
    P9_POS = {"L_txt_labelled": "before", "A_img_grid": "after"}   # where P9 put the preface (the image comes first)
    for m in MODELS:
        d9, d9b = load(f"results/{m}/p9_query_first.jsonl"), load(f"results/{m}/p9b_position.jsonl")
        if d9 is None or d9b is None or any(len(z.groupby(["cond", "variant", "family"]).size().unique()) != 1
                                             or z.groupby(["cond", "variant", "family"]).ngroups < 8 for z in (d9, d9b)):
            continue   # missing or still running
        d9 = d9.assign(position=d9.cond.map(P9_POS))
        x = pd.concat([d9, d9b], ignore_index=True)
        x = x.assign(cond=x.cond + "|" + x.position + "|" + x.variant)
        log(f"\n## {m}")
        t = x.groupby(["cond", "family"])[["correct", "capture"]].mean().round(3)
        log("\n".join("    " + l for l in t.to_string().splitlines()))
        B = Boot(x)
        for arm in ("L_txt_labelled", "A_img_grid"):
            if not {f"{arm}|before|neutral", f"{arm}|after|neutral"} <= set(x.cond):
                continue
            for fam in (["noncancel3"], ["minimal"]):
                ben = {pos: B.rate(f"{arm}|{pos}|neutral", fam, "capture") - B.rate(f"{arm}|{pos}|query_first", fam, "capture")
                       for pos in ("before", "after")}
                acc = {pos: B.rate(f"{arm}|{pos}|query_first", fam) - B.rate(f"{arm}|{pos}|neutral", fam)
                       for pos in ("before", "after")}
                inter = ben["before"] - ben["after"]
                tag = "  <- PRIMARY" if (arm == "L_txt_labelled" and fam == ["noncancel3"]) else ""
                verdict = ((" => where the cell is named matters: before the state helps more" if ci(inter)[1] > 0
                            else " => not shown") if tag else "")
                log(f"  {arm[:5]} {fam[0]:10s}: stale reduction from naming the cell, before the state {fmt(ben['before'])}"
                    f" | after the state {fmt(ben['after'])}")
                log(f"  {'':5s} {'':10s}  accuracy gain, before {fmt(acc['before'])} | after {fmt(acc['after'])}")
                log(f"  {'':5s} {'':10s}  before - after {fmt(inter)}{tag}{verdict}")

# ------------------------------------------------------------------ P10 (photos of objects in the tiles, amendment 18)
if "p10" in want:
    log("\n" + "=" * 100 + "\nP10: natural photos of objects in the tiles (code mode)\n" + "=" * 100)
    P10_REG = {"qwen2.5-vl-32b-4bit"}   # passed the pilot rules (amendment 18); the others are exploratory
    P10_WHY = {"internvl3.5-8b": "pilot recognition 0.844 < 0.85", "qwen2.5-vl-7b": "pilot accuracy 0.040 < 1/9",
               "gemma3-27b-4bit": "pilot accuracy 0.050 < 1/9"}
    for tag0, title0 in (("_pilot", "pilot, practice grids 900-919 (not registered)"), ("", "grids 400-459")):
        for m in MODELS:
            tag = tag0
            reg = not tag0 and m in P10_REG
            title = title0 if tag0 else f"{title0}, " + ("REGISTERED" if reg else f"EXPLORATORY: excluded by the pilot rule ({P10_WHY.get(m)})")
            tag = tag0 if (tag0 or reg) else "_x"   # "_x": exploratory, not registered (no PRIMARY tags)
            path_tag = tag0
            d = load(f"results/{m}/p10_behaviour{path_tag}.jsonl")
            if d is None or d.groupby(["cond", "family"]).size().pipe(lambda n: len(n) < 6 or n[n.index.get_level_values(1) != "readback"].nunique() > 1):
                continue   # missing or still running
            log(f"\n## {m} ({title})")
            t = d.groupby(["cond", "family"])[["correct", "capture"]].mean().round(3)
            log("\n".join("    " + l for l in t.to_string().splitlines()))
            B = Boot(d)
            for cond in ("A_img_grid", "L_txt_labelled"):
                rb = ci(B.rate(cond, ["readback"]))
                st = B.rate(cond, ["noncancel3"], "capture")
                ac = ci(B.rate(cond, ["noncancel3"]))
                tag_ = "  <- PRIMARY" if cond == "A_img_grid" and not tag else ""
                verdict = ((" => stale answers occur with photo states" if ci(st)[1] > 1 / 9 else " => not shown") if tag_ else "")
                go = (f" | pilot go: recognition {'ok' if rb[0] >= 0.85 else 'FAIL'}, range {'ok' if 1 / 9 < ac[0] < 0.9 else 'FAIL'}"
                      if tag == "_pilot" and cond == "A_img_grid" else "")
                log(f"  {cond[:5]}: readback {rb[0]:.3f} | noncancel3 acc {ac[0]:.3f} | stale(noncancel3) {fmt(st)} vs chance 0.111"
                    f"{tag_}{verdict}{go}")
                log(f"  {'':5s}  stale(noncancel3) - stale(minimal) {fmt(st - B.rate(cond, ['minimal'], 'capture'))}")
            # per-class breakdown of the image-arm stale share (no single object class should drive P10a)
            z = d[(d.cond == "A_img_grid") & (d.family == "noncancel3")]
            log("  image noncancel3 stale share by the queried cell's original object: " + ", ".join(
                f"{o} {v:.2f}" for o, v in z.groupby("orig").capture.mean().sort_values().items()))
            rbz = d[(d.cond == "A_img_grid") & (d.family == "readback")]
            log("  image readback accuracy by object: " + ", ".join(
                f"{o} {v:.2f}" for o, v in rbz.groupby("target").correct.mean().sort_values().items()))
            k = load(f"results/{m}/p10_knockout{path_tag}.jsonl")
            if k is None:
                continue
            k["layer"] = k.layer.fillna(-1).astype(int)
            k = k.assign(run=k.cell + "|" + k.layer.astype(str))
            has_heads = k.cell.isin(["img64", "rand64", "txt64"]).any()
            n_dose = 3 if k.cell.isin(["img256", "rand256", "txt256"]).any() else 0
            if k.groupby(["cond", "run", "family"]).size().nunique() > 1 or k.run.nunique() < (13 if has_heads else 10) + n_dose:
                continue   # still running
            half = int(k[(k.cell == "steps") & (k.layer > 0)].layer.iloc[0])
            k = k.assign(cond=k.cond + "|" + k.run)
            K = Boot(k)
            R = lambda cond, run, fam, key="correct": K.rate(f"{cond}|{run}", fam, key)
            log(f"  knockout (readout positions; half depth = layer {half})")
            for cond in ("A_img_grid", "L_txt_labelled"):
                for fam in (["noncancel3"], ["minimal"]):
                    ds = R(cond, "none|-1", fam, "capture") - R(cond, "source|0", fam, "capture")
                    dt = R(cond, "none|-1", fam) - R(cond, "target|0", fam)
                    dc = R(cond, "none|-1", fam, "capture") - R(cond, "control|0", fam, "capture")
                    da = R(cond, "source|0", fam) - R(cond, "none|-1", fam)
                    prim = cond == "A_img_grid" and fam == ["noncancel3"] and not tag
                    verdict = ((" => the question reads the original photo state" if ci(ds)[1] > 0 and ci(dt)[1] > 0
                                else " => not shown") if prim else "")
                    log(f"  {cond[:5]} {fam[0]:10s} tiles from l>=0: queried hidden: stale reduction {fmt(ds)}, accuracy change"
                        f" {fmt(da)} | correct hidden: accuracy drop {fmt(dt)} | control hidden: stale reduction {fmt(dc)}"
                        f"{'  <- PRIMARY P10b (both)' if prim else ''}{verdict}")
                both = ["minimal", "noncancel3"]
                sv = R(cond, "steps|0", both, "capture") - R(cond, "instruction|0", both, "capture")
                prim = cond == "A_img_grid" and not tag
                verdict = ((" => without the steps the answer is the original object" if ci(sv)[1] > 0 else " => not shown")
                           if prim else "")
                log(f"  {cond[:5]} pooled     steps hidden from l>=0: stale {ci(R(cond, 'steps|0', both, 'capture'))[0]:.3f},"
                    f" acc {ci(R(cond, 'steps|0', both))[0]:.3f} | stale(steps) - stale(instruction) {fmt(sv)}"
                    f"{'  <- PRIMARY P10c' if prim else ''}{verdict}")
                if cond != "A_img_grid":
                    continue
                for fam in (["noncancel3"], both):
                    s0 = R(cond, "none|-1", fam, "capture") - R(cond, "source|0", fam, "capture")
                    sh = R(cond, "none|-1", fam, "capture") - R(cond, f"source|{half}", fam, "capture")
                    t0 = R(cond, "none|-1", fam) - R(cond, "target|0", fam)
                    th = R(cond, "none|-1", fam) - R(cond, f"target|{half}", fam)
                    vh = R(cond, f"steps|{half}", fam, "capture") - R(cond, f"instruction|{half}", fam, "capture")
                    lab = "pooled    " if len(fam) == 2 else fam[0]
                    log(f"  {cond[:5]} {lab:10s} timing: queried tile hidden from l>=0 {fmt(s0)} vs from l>={half} {fmt(sh)}"
                        f" (difference {fmt(s0 - sh)}) | correct tile: from 0 {fmt(t0)} vs from {half} {fmt(th)}")
                    log(f"  {'':5s} {'':10s} steps hidden from l>={half}: stale(steps) - stale(instruction) {fmt(vh)}"
                        f"  (move information still needed at half depth if > 0)")
                    if not has_heads:
                        continue
                    none = R(cond, "none|-1", fam, "capture")
                    for hk in (64, 256):
                        if f"img{hk}|0" not in set(k.run):
                            continue
                        hd = {h: none - R(cond, f"{h}{hk}|0", fam, "capture") for h in ("img", "rand", "txt")}
                        lab = "" if hk == 64 else " (EXPLORATORY dose check)"
                        log(f"  {'':5s} {'':10s} heads chosen on COLOUR grids, queried tile hidden{lab}: image-arm top-{hk} {fmt(hd['img'])}"
                            f" | text-arm top-{hk} {fmt(hd['txt'])} | random-{hk} {fmt(hd['rand'])}")
                        log(f"  {'':5s} {'':10s}   image top-{hk} - random {fmt(hd['img'] - hd['rand'])} | text top-{hk} - random"
                            f" {fmt(hd['txt'] - hd['rand'])} | all heads {fmt(s0)}")

# ------------------------------------------------------------------ P11a / P11b / P9c (amendment 21)
item_key = lambda ids: ids.str.split("|").str[-4:].str.join("|")   # grid|family|seq|q, shared by every item id
MECH = ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit"]

if "p11" in want:
    log("\n" + "=" * 100 + "\nP11a: which part of the read-out reads the original state (code mode, P3c items, grids 220-279,"
        " noncancel3)\n" + "=" * 100)
    passes = {"question": [], "codelist": []}
    for m in MECH:
        d, c3 = load(f"results/{m}/p11_split.jsonl"), load(f"results/{m}/p3c_knockout.jsonl")
        if d is None or (d.groupby("cond").size() != 13 * 600).any():
            continue   # missing or still running
        d["layer"] = d.layer.fillna(-1).astype(int)
        d["cm"] = d.key + "@" + d.route.fillna("-") + "@" + d.layer.astype(str)
        half = int(d.layer[d.layer > 0].min())
        log(f"\n## {m}  (half depth = layer {half})")
        for cond in sorted(d.cond.unique()):
            x = d[d.cond == cond]
            full = c3[(c3.cond == cond) & (c3.family == "noncancel3") & ((c3.cell == "none") | ((c3.route == "readout") & (c3.layer == 0)))]
            full = full.assign(cm="p3c_" + full.cell)
            n0, p0 = x[x.cm == "none@-@-1"], full[full.cm == "p3c_none"]
            agree = (n0.assign(k=item_key(n0.id)).set_index("k").pred == p0.assign(k=item_key(p0.id)).set_index("k").pred).mean()
            B = Boot(pd.concat([x, full], ignore_index=True).assign(cond=lambda z: z.cm))
            r = lambda cm, col="correct": B.rate(cm, ["noncancel3"], col)
            log(f"  {cond[:5]}: none acc {r('none@-@-1')[0]:.3f} stale {r('none@-@-1', 'capture')[0]:.3f} | same answer as the P3c"
                f" unmasked pass on {agree:.3f} of items")
            red_full = r("p3c_control", "capture") - r("p3c_source", "capture")
            drop_full = r("p3c_control") - r("p3c_target")
            for route in ("question", "codelist"):
                red = r(f"ctl@{route}@0", "capture") - r(f"q@{route}@0", "capture")
                drop = r(f"ctl@{route}@0") - r(f"src@{route}@0")
                stp = r(f"steps@{route}@0", "capture") - r(f"ctl@{route}@0", "capture")
                ok = ci(red)[1] > 0
                if cond == "L_txt_labelled":
                    passes[route].append(ok)
                verdict = {"question": " => the question itself reads the original entry",
                           "codelist": " => the code list reads the original entry"}[route] if ok else " => not shown"
                log(f"    queried entry hidden from the {route:8s} (l>=0): stale {r(f'q@{route}@0', 'capture')[0]:.3f}; "
                    f"stale(ctl) - stale(q) {fmt(red)}  <- PRIMARY{verdict}")
                log(f"      share of the whole read-out's effect (P3c, same items) {fmt(red / np.maximum(red_full, 1e-9))}"
                    f" | from half depth: stale {r(f'q@{route}@{half}', 'capture')[0]:.3f}, reduction "
                    f"{fmt(r(f'ctl@{route}@0', 'capture') - r(f'q@{route}@{half}', 'capture'))}")
                log(f"      correct entry hidden: acc {r(f'src@{route}@0')[0]:.3f}, acc(ctl) - acc(src) {fmt(drop)} (share "
                    f"{fmt(drop / np.maximum(drop_full, 1e-9))}) | from half depth: acc {r(f'src@{route}@{half}')[0]:.3f}")
                log(f"      steps hidden: stale {r(f'steps@{route}@0', 'capture')[0]:.3f}, acc {r(f'steps@{route}@0')[0]:.3f};"
                    f" stale(steps) - stale(ctl) {fmt(stp)}")
    if passes["question"]:
        log(f"\n  labelled text, models passing: question {sum(passes['question'])} of {len(passes['question'])}, code list "
            f"{sum(passes['codelist'])} of {len(passes['codelist'])} (a part 'reads the original entry' in general if it passes in all three)")
    # exploratory: attention from each part of the readout (P3e items), per head
    for m in MECH:
        if not os.path.exists(f"results/{m}/p11_items.jsonl"):
            continue
        meta = pd.read_json(f"results/{m}/p11_items.jsonl", lines=True)
        log(f"\n## {m}: attention from each part of the read-out (EXPLORATORY; P3e items, minimal + noncancel3)")
        sc_ = {}
        for cond in sorted(meta.cond.unique()):
            att = np.load(f"results/{m}/p11_attention_{cond}.npy").astype(np.float32)   # items, layers, heads, route, set
            for ri, route in enumerate(("codelist", "question")):
                s = att[:, :, :, ri, :].mean(0)                                          # layers, heads, (q, src, ctl)
                sc_[(cond, route)] = s
                tot = s.sum(axis=(0, 1))
                top = np.argsort(-(s[:, :, 0] + s[:, :, 1]), axis=None)[:16]
                ratio = np.median([(s[..., 0] + s[..., 1]).flat[i] / 2 / max(s[..., 2].flat[i], 1e-9) for i in top])
                log(f"  {cond[:5]} {route:8s}: summed attention to q / src / ctl {tot[0]:.2f} / {tot[1]:.2f} / {tot[2]:.2f};"
                    f" top-16 heads (q+src): median (q+src)/2 : ctl = {ratio:.2f}")
        if {("L_txt_labelled", "question"), ("A_img_grid", "question")} <= set(sc_):
            from scipy.stats import spearmanr
            for route in ("codelist", "question"):
                L, A = sc_[("L_txt_labelled", route)], sc_[("A_img_grid", route)]
                rho = lambda f: spearmanr(f(L).ravel(), f(A).ravel())[0]
                log(f"  text vs image head scores, {route}: rho(q+src) {rho(lambda s: s[..., 0] + s[..., 1]):.2f} | rho(ctl) "
                    f"{rho(lambda s: s[..., 2]):.2f} | rho(q+src - 2 ctl) {rho(lambda s: s[..., 0] + s[..., 1] - 2 * s[..., 2]):.2f}")

if "p11b" in want:
    log("\n" + "=" * 100 + "\nP11b: the question without the swap steps, COLOUR-word answers (P3c/P3f items, grids 220-279)\n" + "=" * 100)
    for m in MECH:
        d, c3 = load(f"results/{m}/p3f_pointer_colour.jsonl"), load(f"results/{m}/p3c_knockout_colour.jsonl")
        if d is None or c3 is None:
            continue
        d["layer"] = d.layer.fillna(-1).astype(int)
        layers = sorted(int(v) for v in d.layer[d.layer >= 0].unique())
        if len(layers) != 4 or d.groupby("cond").size().ne(9 * 1200).any():
            continue
        c3["layer"] = c3.layer.fillna(-1).astype(int)
        log(f"\n## {m}  (layers {layers})")
        for cond in sorted(d.cond.unique()):
            x = d[d.cond == cond].assign(cm=lambda z: z.keyset + "@" + z.layer.astype(str))
            y = c3[(c3.cond == cond) & ((c3.cell == "none") | (c3.route == "readout"))]
            y = y.assign(cm="p3c_" + y.cell + "@" + y.layer.astype(str))
            B = Boot(pd.concat([x, y], ignore_index=True).assign(cond=lambda z: z.cm))
            for fams, name in ((["minimal", "noncancel3"], "pooled"), (["noncancel3"], "noncancel3")):
                r = lambda cm, col="correct": B.rate(cm, fams, col)
                dst = r(f"steps@{layers[0]}", "capture") - r(f"instruction@{layers[0]}", "capture")
                tag = "  <- PRIMARY" if name == "pooled" else ""
                verdict = ((" => without the steps the colour answer is the original colour" if ci(dst)[1] > 0 else " => not shown")
                           if tag else "")
                log(f"  {cond[:5]} {name:10s}: none acc {r('none@-1')[0]:.3f} stale {r('none@-1', 'capture')[0]:.3f} | steps hidden"
                    f" from l>=0: stale {r(f'steps@{layers[0]}', 'capture')[0]:.3f} | stale(steps) - stale(instruction) {fmt(dst)}{tag}{verdict}")
                es = {l: r(f"steps@{l}", "capture") - r(f"instruction@{l}", "capture") for l in layers}
                eq = {l: r(f"p3c_control@{l}", "capture") - r(f"p3c_source@{l}", "capture") for l in layers}
                et = {l: r(f"p3c_control@{l}") - r(f"p3c_target@{l}") for l in layers}
                log(f"      effect by starting layer: steps hidden (stale increase) " + " | ".join(f"l>={l} {fmt(es[l])}" for l in layers))
                log(f"      {'':24s} queried entry hidden (stale reduction, P3c) " + " | ".join(f"l>={l} {fmt(eq[l])}" for l in layers))
                log(f"      {'':24s} correct entry hidden (accuracy drop, P3c) " + " | ".join(f"l>={l} {fmt(et[l])}" for l in layers))
                if name == "pooled":
                    l3, l2 = layers[3], layers[2]
                    rev = ci(eq[l3])[1] > 0 and not ci(es[l3])[1] > 0
                    same = ci(es[l2])[1] > 0 and not ci(eq[l2])[1] > 0
                    log(f"      ordering (secondary): at l>={l3} entry effect {'> 0' if ci(eq[l3])[1] > 0 else 'not shown'}, step effect "
                        f"{'> 0' if ci(es[l3])[1] > 0 else 'not shown'} => " + ("entries are read AFTER the move information (order reversed vs codes)"
                        if rev else ("entries first, move information later (as with codes)" if same else "no ordering shown")))

if "p9c" in want:
    log("\n" + "=" * 100 + "\nP9c: does the after-state preface read the queried entry early? (code mode, grids 280-339, noncancel3)\n" + "=" * 100)
    for m in MECH:
        d = load(f"results/{m}/p9c_anchor.jsonl")
        if d is None or (d.groupby("cond").size() != 6 * 600).any():
            continue
        log(f"\n## {m}")
        for cond in sorted(d.cond.unique()):
            x = d[d.cond == cond].assign(cond=lambda z: z.variant + "@" + z.key)
            B = Boot(x)
            r = lambda cm, col="capture": B.rate(cm, ["noncancel3"], col)
            log(f"  {cond[:5]}: stale (acc) | named: none {r('query_first@none')[0]:.3f} ({r('query_first@none', 'correct')[0]:.3f}),"
                f" q hidden {r('query_first@q')[0]:.3f}, ctl hidden {r('query_first@ctl')[0]:.3f} | neutral: none {r('neutral@none')[0]:.3f},"
                f" q hidden {r('neutral@q')[0]:.3f}, ctl hidden {r('neutral@ctl')[0]:.3f}")
            prim = r("query_first@ctl") - r("query_first@q")
            excess = r("query_first@none") - r("neutral@none")
            did = prim - (r("neutral@ctl") - r("neutral@q"))
            log(f"    stale(named, ctl hidden) - stale(named, q hidden) {fmt(prim)}  <- PRIMARY"
                + (" => the named preface reads the queried entry, which raises stale answers" if ci(prim)[1] > 0 else " => not shown"))
            log(f"    excess of naming after the state (replication of P9/P9b) {fmt(excess)} | difference-in-differences vs the neutral"
                f" preface {fmt(did)} | share of the excess removed {fmt((r('query_first@none') - r('query_first@q')) / np.maximum(excess, 1e-9))}")

# ------------------------------------------------------------------ P12 (amendment 22)
if "p12" in want:
    import random as _random
    from gridsim.grid import make_codebook
    log("\n" + "=" * 100 + "\nP12: does the question carry an address? Interchange at the question positions (grids 340-399)\n" + "=" * 100)
    PRED = ["address", "content", "letter", "index"]

    def gboot(df, col, n_boot=4000, seed=0):
        """Grid-clustered bootstrap of the mean of `col` (ratio of sums); row 0 = observed."""
        grids = np.array(sorted(df.grid.unique()))
        gi = df.grid.map({g: i for i, g in enumerate(grids)}).to_numpy()
        s = np.bincount(gi, weights=df[col].to_numpy(float), minlength=len(grids))
        n = np.bincount(gi, minlength=len(grids)).astype(float)
        rng = np.random.default_rng(seed)
        w = np.vstack([np.ones(len(grids)), rng.multinomial(len(grids), [1 / len(grids)] * len(grids), size=n_boot)])
        return (w @ s) / np.maximum(w @ n, 1e-9)

    def cif(v, level=95):
        a = (100 - level) / 2
        lo, hi = np.percentile(v[1:], [a, 100 - a])
        return f"{v[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]", lo, hi

    scond = lambda st, cond: cond if st != "xdiff" else {"L_txt_labelled": "A_img_grid", "A_img_grid": "L_txt_labelled"}[cond]
    SUMMARY = []   # per arm: decisions and effects by layer (written to results/p12_summary.json for tables and checks)
    for m in MECH + ["qwen2.5-vl-32b-4bit"]:   # the 32B: amendment 23 (labelled text, code answers)
        path = f"results/{m}/p12_address.jsonl"
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            continue
        d = pd.read_json(path, lines=True).drop_duplicates("id", keep="last")
        srcs = d[d.family == "source"]
        d = d[d.family != "source"]
        NLm = int(d.n_layers.dropna().iloc[0])
        W = [round(f * NLm) for f in (0.5, 0.6, 0.7, 0.8, 0.9)]
        LAST = NLm - 1
        key = ["mode", "cond", "family", "grid", "q", "src"]
        base = d[d.stype == "none"].set_index(key)[["pred", "top"]].rename(columns={"pred": "b_pred", "top": "b_top"})
        x = d[d.stype != "none"].join(base, on=key)
        x["layer"] = x.layer.astype(int)
        cbs = {g: make_codebook(_random.Random(f"code-{g}"))[0] for g in x.grid.unique()}

        def letter_key(r):
            if not isinstance(r.letter, str):
                return None
            inv = {v: c for c, v in cbs[r.grid].items()}
            return inv.get(r.letter, "x:" + r.letter)

        x["letter_key"] = x.apply(letter_key, axis=1)
        for p, k in (("address", "address"), ("content", "content"), ("index", "index"), ("letter", "letter_key")):
            kv = x[k].where(x[k].notna(), None)
            isx = kv.astype(str).str.startswith("x:")
            valid = kv.notna()
            x[f"h_{p}"] = valid & np.where(isx, x.top == kv, x.pred == kv)
            x[f"b_{p}"] = valid & np.where(isx, x.b_top == kv, x.b_pred == kv)
            x[f"e_{p}"] = x[f"h_{p}"].astype(float) - x[f"b_{p}"].astype(float)
        x["e_acc"] = x.correct.astype(float) - (x.b_pred == x.target).astype(float)
        x["e_stale"] = x.stale.astype(float) - (x.b_pred == x.orig).astype(float)

        def distinct(r):
            ks = [r["address"], r["content"]] + ([r["index"], r["letter_key"]] if r["mode"] == "code" else [])
            return len(set(ks)) == len(ks)
        x["dset"] = x.apply(distinct, axis=1)
        log(f"\n## {m}  ({NLm} layers; window W = {W}; last = {LAST})")
        for (mode, cond), xa in x.groupby(["mode", "cond"]):
            preds = PRED if mode == "code" else PRED[:2]
            l0 = xa[xa.layer == 0]
            log(f"\n  [{mode} | {cond}]  layer-0 check: answers unchanged in {(l0.pred == l0.b_pred).mean():.3f} of {len(l0)} rows"
                + ("" if (l0.pred == l0.b_pred).all() else "  <- BUG: STOP"))
            bt = d[(d.stype == "none") & (d["mode"] == mode) & (d.cond == cond)]
            log(f"    no patch: minimal acc {bt[bt.family == 'minimal'].correct.mean():.3f} stale {(bt[bt.family == 'minimal'].pred == bt[bt.family == 'minimal'].orig).mean():.3f}"
                f" | noncancel3 acc {bt[bt.family == 'noncancel3'].correct.mean():.3f} stale {(bt[bt.family == 'noncancel3'].pred == bt[bt.family == 'noncancel3'].orig).mean():.3f}"
                f" | sources correct: " + ", ".join(f"{st} {srcs[(srcs.stype == 'source:' + st) & (srcs['mode'] == mode) & (srcs.cond == scond(st, cond))].correct.mean():.2f}"
                                                 for st in ("same", "diff", "self", "xdiff")))
            # profiles
            for fam, st in (("minimal", "diff"), ("minimal", "xdiff"), ("minimal", "self"), ("minimal", "same"), ("noncancel3", "same")):
                xs = xa[(xa.family == fam) & (xa.stype == st)]
                if xs.empty:
                    continue
                xd = xs[xs.dset]
                log(f"    profile {st} -> {fam} (n distinct = {xd.groupby('layer').size().max() if len(xd) else 0} of {xs.groupby('layer').size().max()}):"
                    + " ".join(f"\n      l={l:2d}: " + " ".join(f"{p[:4]} {xd[xd.layer == l]['e_' + p].mean():+.2f}" for p in preds)
                               + f" | acc {xs[xs.layer == l].e_acc.mean():+.2f} stale {xs[xs.layer == l].e_stale.mean():+.2f}"
                               for l in sorted(xs.layer.unique())))
            # positive control
            xl = xa[(xa.family == "minimal") & (xa.stype == "diff") & (xa.layer == LAST) & xa.dset]
            pc = max(xl[f"e_{p}"].mean() for p in preds) if len(xl) else 0
            ok = pc >= 0.30
            log(f"    positive control (diff, last layer): largest effect {pc:+.3f} -> {'OK' if ok else 'FAILED: patching ineffective, nothing interpreted'}")
            if not ok:
                continue

            def h_addr(st, label):
                xs = xa[(xa.family == "minimal") & (xa.stype == st) & xa.dset]
                passed = []
                for l in W:
                    z = xs[xs.layer == l]
                    if z.empty:
                        continue
                    bv = {p: gboot(z, f"e_{p}") for p in preds}
                    others = np.max(np.vstack([bv[p] for p in preds if p != "address"]), axis=0)
                    s99, lo, _ = cif(bv["address"] - others, 99)
                    ea = bv["address"][0]
                    flag = lo > 0 and ea >= 0.10
                    passed += [l] if flag else []
                    log(f"      {label} l={l}: address {cif(bv['address'], 99)[0]} | address - max(others) {s99}" + ("  PASS" if flag else ""))
                return passed

            log(f"    H12a address (diff -> minimal; 99% intervals):")
            pa = h_addr("diff", "H12a")
            log(f"    => H12a {'PASSES at layers ' + str(pa) if pa else 'fails'}")
            if pa:
                xs = xa[(xa.family == "minimal") & (xa.stype == "same")]
                for l in pa:
                    z = xs[xs.layer == l]
                    log(f"      negative control (same -> minimal) l={l}: accuracy change {cif(gboot(z, 'e_acc'))[0]}")
            log(f"    H12b self-address (self -> minimal; stale share; 99%):")
            pb = []
            for l in W:
                zs = xa[(xa.family == "minimal") & (xa.stype == "self") & (xa.layer == l)]
                zc = xa[(xa.family == "minimal") & (xa.stype == "same") & (xa.layer == l)]
                if zs.empty or zc.empty:
                    continue
                vs, vc = gboot(zs, "e_stale"), gboot(zc, "e_stale")
                s1, lo1, _ = cif(vs, 99)
                s2, lo2, _ = cif(vs - vc, 99)
                flag = vs[0] >= 0.10 and lo1 > 0 and lo2 > 0
                pb += [l] if flag else []
                log(f"      l={l}: stale change {s1} | minus same {s2}" + ("  PASS" if flag else ""))
            log(f"    => H12b {'PASSES at layers ' + str(pb) if pb else 'fails'}")
            log(f"    H12c rescue (same -> noncancel3; accuracy; 99%):")
            pcx = []
            for l in W:
                z = xa[(xa.family == "noncancel3") & (xa.stype == "same") & (xa.layer == l)]
                if z.empty:
                    continue
                v = gboot(z, "e_acc")
                s1, lo1, _ = cif(v, 99)
                flag = v[0] >= 0.10 and lo1 > 0
                pcx += [l] if flag else []
                log(f"      l={l}: accuracy change {s1} (stale change {z.e_stale.mean():+.3f}; content effect, distinct items,"
                    f" {z[z.dset].e_content.mean():+.3f})" + ("  PASS" if flag else ""))
            log(f"    => H12c {'PASSES at layers ' + str(pcx) if pcx else 'fails'}")
            log(f"    H12d across formats (xdiff -> minimal; source in the other format; 99%):")
            pdx = h_addr("xdiff", "H12d")
            log(f"    => H12d {'PASSES at layers ' + str(pdx) if pdx else 'fails'}")
            if mode == "colour":
                xs = xa[(xa.family == "minimal") & (xa.stype == "diff") & xa.dset]
                pe = [l for l in W if not xs[xs.layer == l].empty and
                      cif(gboot(xs[xs.layer == l], "e_address") - gboot(xs[xs.layer == l], "e_content"), 99)[1] > 0]
                zl = xs[xs.layer == LAST]
                s_last, lo_last, _ = cif(gboot(zl, "e_content") - gboot(zl, "e_address"))
                log(f"    H12e (colour words): address > content at layers {pe or 'none'} in W; content - address at the last layer {s_last}"
                    + (" => address first, colour later" if pe and lo_last > 0 else " => no ordering claimed"))
            # exploratory: diff restricted to correct sources
            xs = xa[(xa.family == "minimal") & (xa.stype == "diff") & xa.dset & (xa.s_correct == True)]
            log("    exploratory, diff with correct sources only: " + " ".join(
                f"l={l}: addr {xs[xs.layer == l].e_address.mean():+.2f}/cont {xs[xs.layer == l].e_content.mean():+.2f}" for l in W))
            prof = {}
            for fam, st in (("minimal", "diff"), ("minimal", "xdiff"), ("minimal", "self"), ("minimal", "same"), ("noncancel3", "same")):
                zz = xa[(xa.family == fam) & (xa.stype == st)]
                prof[f"{st}->{fam}"] = {int(l): dict(
                    **{p: float(zz[(zz.layer == l) & zz.dset][f"e_{p}"].mean()) for p in preds},
                    acc=float(zz[zz.layer == l].e_acc.mean()), stale=float(zz[zz.layer == l].e_stale.mean()),
                    n=int((zz.layer == l).sum()), n_distinct=int(((zz.layer == l) & zz.dset).sum())) for l in sorted(zz.layer.unique())}
            SUMMARY.append(dict(model=m, mode=mode, cond=cond, n_layers=NLm, window=W, positive_control=float(pc),
                                H12a=pa, H12b=pb, H12c=pcx, H12d=pdx, H12e=(pe if mode == "colour" else None),
                                H12e_last=(float(s_last.split()[0]) if mode == "colour" else None), profiles=prof))
    with open("results/p12_summary.json", "w") as fh:
        json.dump(SUMMARY, fh, indent=1)

# ------------------------------------------------------------------ P13 (amendment 24): one global operation
if "p13" in want:
    log("\n" + "=" * 100 + "\nP13: one global operation (rotation, reflection, shift); fresh grids 460-519\n" + "=" * 100)
    P13_FILE = os.environ.get("P13_SUFFIX", "")

    def gb(df, num, den=None, n_boot=4000, seed=0):
        """Grid bootstrap of sum(num)/sum(den) (den = row count if None); row 0 = observed."""
        grids = np.array(sorted(df.grid.unique()))
        gi = df.grid.map({g: i for i, g in enumerate(grids)}).to_numpy()
        s = np.bincount(gi, weights=df[num].to_numpy(float), minlength=len(grids))
        n = np.bincount(gi, weights=(df[den].to_numpy(float) if den else np.ones(len(df))), minlength=len(grids))
        w = np.vstack([np.ones(len(grids)), np.random.default_rng(seed).multinomial(len(grids), [1 / len(grids)] * len(grids), size=n_boot)])
        return (w @ s) / np.maximum(w @ n, 1e-9)

    from gridsim.items import grid_colours
    from gridsim.transforms import OPS as P13_OPS

    def alt_share(r):
        """Mean, over the other operations whose source cell for q is neither q nor the true source, of pred == that cell's colour."""
        names, true_src = grid_colours(int(r.grid)), P13_OPS[r.op][1][int(r.q)]
        alts = {P13_OPS[o][1][int(r.q)] for o in P13_OPS if o != r.op} - {int(r.q), true_src}
        return np.mean([r.pred == names[c] for c in alts]) if alts else 0.0

    P13S = []
    ci13 = lambda v: dict(est=float(v[0]), lo=float(np.percentile(v[1:], 2.5)), hi=float(np.percentile(v[1:], 97.5)))
    for m in MECH + ["qwen2.5-vl-32b-4bit"]:   # the 32B: amendment 25
        pb, pk = f"results/{m}/p13_behaviour{P13_FILE}.jsonl", f"results/{m}/p13_knockout{P13_FILE}.jsonl"
        if not os.path.exists(pb):
            continue
        b = pd.read_json(pb, lines=True).drop_duplicates("id", keep="last")
        log(f"\n## {m}")
        for (mode, cond), x in b.groupby(["mode", "cond"]):
            x = x.assign(other=~(x.correct | x.capture | x.inverse))
            ni = x[x.op.isin(["rot90", "rot270", "shiftdown"])].assign(diff=lambda z: z.capture.astype(float) - z.inverse.astype(float))
            st, d_inv = gb(x, "capture"), gb(ni, "diff")
            lo_st = np.percentile(st[1:], 2.5)
            lo_d = np.percentile(d_inv[1:], 2.5)
            log(f"  [{mode} | {cond}] n={len(x)} acc {x.correct.mean():.3f} stale {fmt(st)} inverse {x.inverse.mean():.3f} other {x.other.mean():.3f}"
                + (f" | stale - inverse (rot90/rot270/shift) {fmt(d_inv)}" if mode == "code" else ""))
            P13S.append(dict(model=m, mode=mode, cond=cond, kind="behaviour", acc=float(x.correct.mean()), stale=ci13(st),
                             inverse_ni=float(ni.inverse.mean()), stale_minus_inverse=ci13(d_inv),
                             per_op={op: dict(acc=float(g.correct.mean()), stale=float(g.capture.mean()), inverse=float(g.inverse.mean()))
                                     for op, g in x.groupby("op")}))
            if mode == "code":
                ok = lo_st > 1 / 9 and lo_d > 0
                P13S[-1]["H13a"] = bool(ok)
                log(f"    H13a fallback dominates: {'PASS' if ok else 'fails'}")
            log("    per operation (acc / stale / inverse): " + "; ".join(
                f"{op} {g.correct.mean():.2f}/{g.capture.mean():.2f}/{g.inverse.mean():.2f}" for op, g in x.groupby("op")))
        if not os.path.exists(pk):
            continue
        k = pd.read_json(pk, lines=True).drop_duplicates("id", keep="last")
        k["layer"] = k.layer.fillna(-1).astype(int)
        half = int(k[k.layer > 0].layer.min()) if (k.layer > 0).any() else None
        for cond, y in k.groupby("cond"):
            runs = {(kk, r, l): z for (kk, r, l), z in y.groupby(["key", y.route.fillna("-"), "layer"])}
            need = [("none", "-", -1), ("q", "readout", 0), ("ctl", "readout", 0), ("q", "codelist", 0), ("ctl", "codelist", 0),
                    ("steps", "question", 0), ("instr", "question", 0)]
            if any(r not in runs for r in need):
                log(f"  knockout {cond}: incomplete"); continue
            key = ["grid", "op", "q"]
            pair = lambda r1, r2, col: runs[r1].set_index(key)[[col]].join(runs[r2].set_index(key)[[col]], lsuffix="_a", rsuffix="_b").reset_index()
            def contrast(r_hi, r_lo, col="capture"):
                z = pair(r_hi, r_lo, col)
                z["d"] = z[f"{col}_a"].astype(float) - z[f"{col}_b"].astype(float)
                return gb(z, "d")
            rate = lambda r, col: runs[r][col].mean()
            log(f"  knockout [code | {cond}] none: acc {rate(('none','-',-1),'correct'):.3f} stale {rate(('none','-',-1),'capture'):.3f}"
                + "".join(f" | {kk} hidden from {r}{'' if l == 0 else f' from {l}'}: acc {rate((kk,r,l),'correct'):.3f} stale {rate((kk,r,l),'capture'):.3f}"
                          for (kk, r, l) in sorted(runs) if kk != "none"))
            b_ = contrast(("ctl", "readout", 0), ("q", "readout", 0))
            c_ = contrast(("ctl", "codelist", 0), ("q", "codelist", 0))
            d_ = contrast(("steps", "question", 0), ("instr", "question", 0))
            log(f"    H13b stale(ctl) - stale(q), read-out {fmt(b_)} -> {'PASS' if np.percentile(b_[1:], 2.5) > 0 else 'fails'}")
            log(f"    H13c same, code list {fmt(c_)} -> {'PASS' if np.percentile(c_[1:], 2.5) > 0 else 'fails'}")
            log(f"    H13d stale(operation hidden from question) - stale(instruction hidden) {fmt(d_)} -> {'PASS' if np.percentile(d_[1:], 2.5) > 0 else 'fails'}")
            z = runs[("q", "readout", 0)].assign(nonstale=lambda t: (~t.capture).astype(float), cor=lambda t: t.correct.astype(float))
            u = gb(z, "cor", "nonstale")
            log(f"    H13e correct among non-stale answers, q hidden from read-out {fmt(u)} (chance 0.125) -> "
                f"{'PASS' if np.percentile(u[1:], 2.5) > 0.125 else 'fails'}")
            z["spec"] = z.cor - z.apply(alt_share, axis=1) * z.nonstale
            f_ = gb(z, "spec", "nonstale")
            log(f"    H13f correct minus wrong-operation answers among non-stale, q hidden from read-out {fmt(f_)} -> "
                f"{'PASS' if np.percentile(f_[1:], 2.5) > 0 else 'fails'}")
            P13S.append(dict(model=m, mode="code", cond=cond, kind="knockout",
                             rates={f"{kk}|{r}|{l}": dict(acc=float(rate((kk, r, l), "correct")), stale=float(rate((kk, r, l), "capture")))
                                    for (kk, r, l) in runs},
                             H13b=ci13(b_), H13c=ci13(c_), H13d=ci13(d_), H13e=ci13(u), H13f=ci13(f_), half=half))
            for h, v, thr in (("b", b_, 0), ("c", c_, 0), ("d", d_, 0), ("e", u, 0.125), ("f", f_, 0)):
                P13S[-1][f"H13{h}"]["pass"] = bool(np.percentile(v[1:], 2.5) > thr)
            if half is not None and ("q", "readout", half) in runs:
                e_ = contrast(("q", "readout", half), ("q", "readout", 0))
                P13S[-1]["early"] = ci(e_)
                log(f"    secondary: stale(q hidden from half depth) - stale(q hidden from 0) {fmt(e_)} (early fetch if > 0)")
    if not P13_FILE:
        with open("results/p13_summary.json", "w") as fh:
            json.dump(P13S, fh, indent=1)

report = out.getvalue()
open("results/phase2_report.txt", "w").write(report)
print(report)
