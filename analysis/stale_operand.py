"""Exploratory (post hoc, not pre-registered): stale-operand errors on multi-swap items. For query q, let (q, x) be the
LAST swap that moved a tile into q. A stale-operand answer is S0[x] -- the partner's colour read from the GIVEN state
instead of the updated state -- counted only when S0[x] differs from the target and from S0[q] (capture).
Usage: python analysis/stale_operand.py results/<model>/swap_confirm.jsonl"""
import sys

import numpy as np
import pandas as pd

from gridsim.items import grid_colours

df = pd.read_json(sys.argv[1], lines=True)
df = df[(df["mode"] == "colour") & df.family.isin(["chain2", "noncancel3", "noncancel5"]) & (df.hops >= 2)]


def stale(r):
    names = grid_colours(r.grid)
    last = [tuple(p) for p in r.seq if isinstance(p, list) and r.q in p][-1]
    x = last[1] if last[0] == r.q else last[0]
    s = names[x]
    return s != r.target and s != r.orig, r.pred == s


v = [stale(r) for r in df.itertuples()]
df = df.assign(eligible=[a for a, _ in v], stale_hit=[a and b for a, b in v])
df = df[df.eligible]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
print(f"{sys.argv[1]}: multi-hop items (hops >= 2) where the stale operand is distinct from target and source colour")
t = df.pivot_table(index="cond", columns="family", values=["correct", "stale_hit", "capture"], aggfunc="mean").round(3)
print(t)
print(df.pivot_table(index="cond", columns="family", values="stale_hit", aggfunc="count").iloc[:1])
# A - B and G - B on the stale-operand rate, cluster bootstrap over grids, pooled families
grids = np.array(sorted(df.grid.unique()))
rng = np.random.default_rng(0)
W = np.vstack([np.ones(len(grids)), rng.multinomial(len(grids), [1 / len(grids)] * len(grids), size=4000)])
gi = {g: i for i, g in enumerate(grids)}


def rate(cond, col):
    d = df[df.cond == cond]
    s, n = np.zeros(len(grids)), np.zeros(len(grids))
    np.add.at(s, d.grid.map(gi).to_numpy(), d[col].to_numpy(float))
    np.add.at(n, d.grid.map(gi).to_numpy(), 1.0)
    return (W @ s) / (W @ n)


for c in ("H_txt_ascii", "E_txt_padded", "G_pix_rows", "A_img_grid"):
    if c in set(df.cond):
        v = rate("B_txt_rows", "stale_hit") - rate(c, "stale_hit")
        lo, hi = np.percentile(v[1:], [2.5, 97.5])
        print(f"stale-operand rate, B - {c}: {v[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
