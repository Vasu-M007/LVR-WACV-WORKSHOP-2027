"""Deep robustness / weakness checks on the confirmatory swap data (CPU only). Writes results/deep_checks.txt.
Each section targets a reviewer objection (see AUDIT.md). Labels: [primary-derived] uses pre-registered contrasts;
[exploratory] is post hoc."""
import io
import random
import sys
import warnings

import numpy as np
import pandas as pd

from gridsim.stats import Boot
from gridsim.grid import COLOURS, make_codebook
from gridsim.items import grid_colours

warnings.filterwarnings("ignore")
MODELS = ["qwen2.5-vl-32b-4bit", "qwen2.5-vl-7b", "internvl3.5-8b", "gemma3-12b"]
P = ["minimal", "noncancel3"]
out = io.StringIO()
log = lambda *a: print(*a, file=out)


def load(m):
    try:
        d = pd.read_json(f"results/{m}/swap_confirm.jsonl", lines=True)
    except (FileNotFoundError, ValueError):
        return None
    d["correct"], d["capture"] = d.correct.astype(bool), d.capture.astype(bool)
    return d


def pval(v):
    """Two-sided bootstrap p-value for the statistic's sign (v[0] observed, v[1:] resamples)."""
    b = v[1:]
    return min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()) + 1 / len(b))


data = {m: load(m) for m in MODELS}
data = {m: d for m, d in data.items() if d is not None}
log("models with confirmatory data:", list(data))

# ---------------------------------------------------------------- 1. Holm across the pre-registered primaries
log("\n=== 1. [primary-derived] Holm-adjusted bootstrap p-values (one family of tests per model) ===")
for m, d in data.items():
    col, code = d[d["mode"] == "colour"], d[d["mode"] == "code"]
    Bc, Bk = Boot(col), Boot(code)
    gap = lambda B, f: B.rate("A_img_grid", f) - B.rate("B_txt_rows", f)
    tests = {"H1 A-B pooled": gap(Bc, P),
             "H2a A-H": Bc.rate("A_img_grid", P) - Bc.rate("H_txt_ascii", P),
             "H2b A-E": Bc.rate("A_img_grid", P) - Bc.rate("E_txt_padded", P),
             "H3 G-B": Bc.rate("G_pix_rows", P) - Bc.rate("B_txt_rows", P),
             "H4 cap|err B-A": Bc.rate("B_txt_rows", P, "cap_err", "err") - Bc.rate("A_img_grid", P, "cap_err", "err"),
             "H6 noop3 amplification": gap(Bc, ["noop3"]) - gap(Bc, ["minimal"]),
             "H9a code A-B": gap(Bk, P),
             "H9b code cap|err B-A": Bk.rate("B_txt_rows", P, "cap_err", "err") - Bk.rate("A_img_grid", P, "cap_err", "err")}
    ps = {k: pval(v) for k, v in tests.items()}
    order = sorted(ps, key=ps.get)
    adj, running = {}, 0
    for i, k in enumerate(order):
        running = max(running, min(1, (len(order) - i) * ps[k]))
        adj[k] = running
    log(f"  {m}")
    for k in tests:
        log(f"    {k:24s} est {tests[k][0]:+.3f}  p {ps[k]:.4f}  Holm {adj[k]:.4f}  {'*' if adj[k] < 0.05 else ''}")

# ---------------------------------------------------------------- 2. Equivalence bound on the depth tax
log("\n=== 2. [primary-derived] Depth-tax equivalence: one-sided 95% lower bound of [A-B](noncancelK) - [A-B](minimal) ===")
log("    (a depth tax would make this negative; the bound says how large a tax the data can still allow)")
for m, d in data.items():
    B = Boot(d[d["mode"] == "colour"])
    for k in (3, 5):
        v = (B.rate("A_img_grid", [f"noncancel{k}"]) - B.rate("B_txt_rows", [f"noncancel{k}"])
             - B.rate("A_img_grid", ["minimal"]) + B.rate("B_txt_rows", ["minimal"]))
        acc = d[(d["mode"] == "colour") & (d.family == f"noncancel{k}") & d.cond.isin(["A_img_grid", "B_txt_rows"])].correct.mean()
        log(f"  {m:22s} u={k}: est {v[0]:+.3f}, 5th pct {np.percentile(v[1:], 5):+.3f}   (mean acc at u={k}: {acc:.3f}; chance 0.111)")

# ---------------------------------------------------------------- 3. GEE logistic regression (model-based robustness)
log("\n=== 3. [primary-derived] GEE logistic (binomial, exchangeable within grid): correct ~ image * family ===")
try:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    for m, d in data.items():
        for mode in ("colour", "code"):
            x = d[(d["mode"] == mode) & d.cond.isin(["A_img_grid", "B_txt_rows"]) & d.family.isin(P)].copy()
            if x.empty:
                continue
            x["image"] = (x.cond == "A_img_grid").astype(int)
            x["multi"] = (x.family == "noncancel3").astype(int)
            x["y"] = x.correct.astype(int)
            r = smf.gee("y ~ image * multi", groups="grid", data=x, family=sm.families.Binomial(),
                        cov_struct=sm.cov_struct.Exchangeable()).fit()
            ci = r.conf_int()
            log(f"  {m:22s} {mode:6s} image OR {np.exp(r.params['image']):.2f} [{np.exp(ci.loc['image', 0]):.2f}, {np.exp(ci.loc['image', 1]):.2f}]"
                f"  image x multi OR {np.exp(r.params['image:multi']):.2f} [{np.exp(ci.loc['image:multi', 0]):.2f}, {np.exp(ci.loc['image:multi', 1]):.2f}]")
except Exception as e:
    log("  GEE failed:", type(e).__name__, e)

# ---------------------------------------------------------------- 4. NOOP position: is "keep the tiles" read as "undo"?
log("\n=== 4. [exploratory] noop3: accuracy / capture by position of the real swap (0 = first, 2 = last) ===")
log("    If 'Keep all the tiles exactly where they are.' is read as 'restore', capture should be highest when NOOPs FOLLOW the swap (position 0).")
for m, d in data.items():
    x = d[(d["mode"] == "colour") & (d.family == "noop3") & d.cond.isin(["A_img_grid", "B_txt_rows"])].copy()
    x["pos"] = [next(i for i, p in enumerate(s) if isinstance(p, list)) for s in x.seq]
    t = x.pivot_table(index="cond", columns="pos", values=["correct", "capture"], aggfunc="mean").round(3)
    log(f"  {m}\n" + "\n".join("    " + l for l in t.to_string().splitlines()))

# ---------------------------------------------------------------- 5. Code-letter coincidences and error taxonomy (code mode)
log("\n=== 5. [exploratory] Code mode: error taxonomy at minimal (1 swap) ===")
log("    source = code of the original colour (capture); adjacent = code listed next to the correct one in the codebook; other")
for m, d in data.items():
    x = d[(d["mode"] == "code") & (d.family == "minimal")].copy()
    if x.empty:
        continue
    rows = []
    for r in x.itertuples():
        cb, order = make_codebook(random.Random(f"code-{r.grid}"))
        pos = {c: i for i, c in enumerate(order)}
        tgt_pos = pos[r.target]
        adj = {order[j] for j in (tgt_pos - 1, tgt_pos + 1) if 0 <= j < len(order)} - {r.orig}
        rows.append(dict(cond=r.cond, correct=r.correct, source=r.capture, adjacent=(not r.correct) and r.pred in adj,
                         initial_match=cb[r.target] == r.target[0].upper()))
    y = pd.DataFrame(rows)
    y["other"] = ~y.correct & ~y.source & ~y.adjacent
    log(f"  {m}\n" + "\n".join("    " + l for l in y.groupby("cond")[["correct", "source", "adjacent", "other"]].mean().round(3).to_string().splitlines()))
    im = y.groupby(["cond", "initial_match"]).correct.agg(["mean", "count"]).round(3)
    log("    accuracy when the target's code equals its initial letter (e.g. red = R):\n" + "\n".join("      " + l for l in im.to_string().splitlines()))

# ---------------------------------------------------------------- 6. Gap vs difficulty
log("\n=== 6. [exploratory] Image - text gap vs mean accuracy, every (model, mode, family) cell ===")
cells = []
for m, d in data.items():
    for mode in ("colour", "code"):
        for f in ["minimal", "filler3", "noop3", "chain2", "noncancel3", "noncancel5"]:
            x = d[(d["mode"] == mode) & (d.family == f)]
            a, b = x[x.cond == "A_img_grid"].correct.mean(), x[x.cond == "B_txt_rows"].correct.mean()
            if np.isnan(a) or np.isnan(b):
                continue
            cells.append(dict(model=m, mode=mode, family=f, mean_acc=(a + b) / 2, gap=a - b))
c = pd.DataFrame(cells)
log(c.sort_values("mean_acc").round(3).to_string(index=False))
for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 1.0)):
    s = c[(c.mean_acc >= lo) & (c.mean_acc < hi)]
    log(f"  mean acc in [{lo:.1f}, {hi:.1f}): n={len(s):2d} cells, mean gap {s.gap.mean():+.3f}")

# ---------------------------------------------------------------- 7. Per-grid consistency of the headline contrasts
log("\n=== 7. [primary-derived] Per-grid consistency: share of the 60 grids where image > text (ties excluded) ===")
for m, d in data.items():
    for mode in ("colour", "code"):
        x = d[(d["mode"] == mode) & d.family.isin(P) & d.cond.isin(["A_img_grid", "B_txt_rows"])]
        if x.empty:
            continue
        g = x.pivot_table(index="grid", columns="cond", values="correct", aggfunc="mean")
        diff = g["A_img_grid"] - g["B_txt_rows"]
        log(f"  {m:22s} {mode:6s} image > text in {(diff > 0).sum()}/{(diff != 0).sum()} grids (median per-grid gap {diff.median():+.3f})")

# ---------------------------------------------------------------- 8. Query-position heterogeneity of the code-mode gap
log("\n=== 8. [exploratory] Code-mode A - B gap at minimal by queried cell (checks the middle-left readback issue) ===")
for m, d in data.items():
    x = d[(d["mode"] == "code") & (d.family == "minimal") & d.cond.isin(["A_img_grid", "B_txt_rows"])]
    if x.empty:
        continue
    t = x.pivot_table(index="q", columns="cond", values="correct", aggfunc="mean")
    t["gap"] = t["A_img_grid"] - t["B_txt_rows"]
    log(f"  {m}: gap by cell " + " ".join(f"{q}:{v:+.2f}" for q, v in t.gap.items()))

open("results/deep_checks.txt", "w").write(out.getvalue())
print(out.getvalue())
