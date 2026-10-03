"""Analysis of h8_mask.py output (PREREG.md H8, Amendment 2): accuracy / capture / capture-given-error by arm, mask and
layer, and the primary contrast capture_B(control@l*) - capture_B(state@l*), pooled over the families, with a 95% cluster
bootstrap over grids (4,000 resamples).

Usage: python analysis/analyse_h8.py results/qwen2.5-vl-7b/h8_mask.jsonl [--primary 14]"""
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--primary", type=int, default=14)
ap.add_argument("--boot", type=int, default=4000)
a = ap.parse_args()

df = pd.read_json(a.path, lines=True)
df["layer"] = df.layer.fillna(-1).astype(int)
df["cond_mask"] = df["mask"] + "@" + df.layer.astype(str)
df["err"] = ~df.correct
df["cap_err"] = df.err & df.capture
pd.set_option("display.width", 220)
order = ["none@-1"] + [f"{m}@{l}" for l in sorted(df.layer[df.layer >= 0].unique()) for m in ("state", "control")]
for v in ("correct", "capture"):
    print(f"\n== {v} (rows: arm x family; columns: mask@layer) ==")
    t = df.pivot_table(index=["cond", "family"], columns="cond_mask", values=v, aggfunc="mean")
    print(t[[c for c in order if c in t]].round(3))
print("\n== capture given error, pooled over families ==")
g = df.groupby(["cond", "cond_mask"])[["cap_err", "err"]].sum()
print((g.cap_err / g.err).unstack()[[c for c in order if c in g.index.get_level_values(1)]].round(3))

grids = np.array(sorted(df.grid.unique()))
gi = {g: i for i, g in enumerate(grids)}
rng = np.random.default_rng(0)
W = np.vstack([np.ones(len(grids)), rng.multinomial(len(grids), [1 / len(grids)] * len(grids), size=a.boot)])


def per_grid(cond, cm, col):
    d = df[(df.cond == cond) & (df.cond_mask == cm)]
    s = np.zeros(len(grids)), np.zeros(len(grids))
    np.add.at(s[0], d.grid.map(gi).to_numpy(), d[col].to_numpy(float))
    np.add.at(s[1], d.grid.map(gi).to_numpy(), 1.0)
    return W @ s[0] / np.maximum(W @ s[1], 1e-9)


def fmt(v):
    lo, hi = np.percentile(v[1:], [2.5, 97.5])
    return f"{v[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("  *" if lo > 0 or hi < 0 else "")


L = a.primary
print(f"\n== Contrasts at layer >= {L} (pooled over families; * = CI excludes 0) ==")
for cond in ("B_txt_rows", "A_img_grid"):
    tag = "PRIMARY H8" if cond == "B_txt_rows" else "exploratory"
    print(f"  {cond} ({tag})")
    print(f"    capture: control - state   {fmt(per_grid(cond, f'control@{L}', 'capture') - per_grid(cond, f'state@{L}', 'capture'))}")
    print(f"    accuracy: state - control  {fmt(per_grid(cond, f'state@{L}', 'correct') - per_grid(cond, f'control@{L}', 'correct'))}")
    print(f"    accuracy: state - none     {fmt(per_grid(cond, f'state@{L}', 'correct') - per_grid(cond, 'none@-1', 'correct'))}")
    acc_state = per_grid(cond, f"state@{L}", "correct")[0]
    if acc_state <= 0.15:
        print(f"    GUARD: accuracy under the state mask is {acc_state:.3f} (near chance 0.111): a capture drop here means "
              "the answer lost access to the state, not that capture specifically comes from late re-reading")
print("\n  Layer sweep, B_txt_rows, capture control - state:")
for l in sorted(df.layer[df.layer >= 0].unique()):
    print(f"    l={l:2d}  {fmt(per_grid('B_txt_rows', f'control@{l}', 'capture') - per_grid('B_txt_rows', f'state@{l}', 'capture'))}"
          f"   acc state {per_grid('B_txt_rows', f'state@{l}', 'correct')[0]:.3f} / control "
          f"{per_grid('B_txt_rows', f'control@{l}', 'correct')[0]:.3f}")
