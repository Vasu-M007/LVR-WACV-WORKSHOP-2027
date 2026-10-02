"""Analysis of the tile-swap runs (swap_pilot.py / swap_confirm.py output): accuracy, capture and option-mass tables,
condition contrasts per family, and the pre-registered contrasts H1-H6 of PREREG.md, all with 95% paired
cluster-bootstrap CIs over grids (4,000 resamples, ratio-of-sums within each resample).

Usage: python analyse_swap.py results/<model>/<file>.jsonl [--mode colour] [--boot 4000]"""
import argparse
import ast

import numpy as np
import pandas as pd

FAMS = ["readback", "minimal", "filler3", "noop3", "chain2", "noncancel3", "noncancel5"]
POOL = ["minimal", "noncancel3"]   # PREREG: H1-H4 pool these two endpoint-matched families


class Boot:
    """Per-grid sums for every (cond, family) cell; statistics are evaluated on bootstrap grid weights."""

    def __init__(self, df, n_boot=4000, seed=0):
        self.grids = np.array(sorted(df.grid.unique()))
        idx = {g: i for i, g in enumerate(self.grids)}
        df = df.assign(gi=df.grid.map(idx), err=~df.correct, cap_err=(~df.correct) & df.capture)
        self.sums = {}
        for (c, f), d in df.groupby(["cond", "family"]):
            s = d.groupby("gi")[["correct", "capture", "err", "cap_err"]].sum()
            s["n"] = d.groupby("gi").size()
            self.sums[(c, f)] = s.reindex(range(len(self.grids)), fill_value=0).to_numpy(float).T
        rng = np.random.default_rng(seed)
        self.w = rng.multinomial(len(self.grids), [1 / len(self.grids)] * len(self.grids), size=n_boot).astype(float)
        self.w = np.vstack([np.ones(len(self.grids)), self.w])   # row 0 = the observed sample

    def rate(self, cond, fams, num="correct", den="n"):
        k = ["correct", "capture", "err", "cap_err", "n"]
        tot = lambda key: sum(self.w @ self.sums[(cond, f)][k.index(key)] for f in fams)
        return tot(num) / np.maximum(tot(den), 1e-9)

    @staticmethod
    def fmt(v):
        lo, hi = np.percentile(v[1:], [2.5, 97.5])
        return f"{v[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("  *" if lo > 0 or hi < 0 else "")


def readback_filter(df):
    if "src" not in df:   # pilot files: recover the source cell from the item id "cond|mode|grid|family|seq|q"
        from swapcore import apply
        df = df.assign(src=[apply(ast.literal_eval(i.split("|")[4]))[-1][q] for i, q in zip(df.id, df.q)])
    rb = df[df.family == "readback"]
    bad = set(map(tuple, rb.loc[~rb.correct, ["grid", "q"]].to_numpy()))
    keep = [(g, q) not in bad and (g, s) not in bad for g, q, s in zip(df.grid, df.q, df.src)]
    keep = np.array(keep) | (df.family == "readback").to_numpy()
    print(f"readback filter: {len(bad)} misread (grid, cell) pairs; dropped {(~keep).sum()} of {len(df)} items")
    return df[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--mode", default="colour")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--img", default="A_img_grid")
    ap.add_argument("--rb-filter", action="store_true",
                    help="paired sensitivity analysis (M4): drop items whose queried or source cell was misread at "
                         "readback in any condition of that grid")
    a = ap.parse_args()
    df = pd.read_json(a.path, lines=True)
    df = df[df["mode"] == a.mode]
    df["correct"], df["capture"] = df.correct.astype(bool), df.capture.astype(bool)
    if a.rb_filter:
        df = readback_filter(df)
    fams = [f for f in FAMS if f in set(df.family)]
    conds = [c for c in ["A_img_grid", "B_txt_rows", "H_txt_ascii", "E_txt_padded", "G_pix_rows"] if c in set(df.cond)]
    pd.set_option("display.width", 200)
    print(f"{a.path}  mode={a.mode}  grids={df.grid.nunique()}  items={len(df)}")
    for v in ("correct", "capture", "option_mass"):
        print(f"\n== {v} ==")
        print(df.pivot_table(index="cond", columns="family", values=v, aggfunc="mean").reindex(conds)[fams].round(3))

    B = Boot(df, a.boot)
    img = a.img
    print(f"\n== {img} minus condition, accuracy, per family (95% cluster-bootstrap CI; * = excludes 0) ==")
    for c in conds:
        if c == img:
            continue
        print(f"  vs {c}")
        for f in fams[1:]:
            print(f"    {f:11s} {B.fmt(B.rate(img, [f]) - B.rate(c, [f]))}")

    if not {"A_img_grid", "B_txt_rows"} <= set(conds):
        return
    print("\n== Pre-registered contrasts (PREREG.md), pooled over minimal + noncancel3 where stated ==")
    A, Bt = "A_img_grid", "B_txt_rows"
    gap = lambda f: B.rate(A, f) - B.rate(Bt, f)
    print(f"  H1  A - B (pooled)                         {B.fmt(gap(POOL))}")
    for c, h in (("H_txt_ascii", "H2a A - H"), ("E_txt_padded", "H2b A - E")):
        if c in conds:
            print(f"  {h} (pooled)                       {B.fmt(B.rate(A, POOL) - B.rate(c, POOL))}")
    if "G_pix_rows" in conds:
        print(f"  H3  G - B (pooled)                         {B.fmt(B.rate('G_pix_rows', POOL) - B.rate(Bt, POOL))}")
    cap_err = lambda c: B.rate(c, POOL, "cap_err", "err")
    print(f"  H4  capture|error B - A (pooled)           {B.fmt(cap_err(Bt) - cap_err(A))}"
          f"   (B {cap_err(Bt)[0]:.3f}, A {cap_err(A)[0]:.3f})")
    print(f"  H5  [A-B](noncancel3) - [A-B](minimal)     {B.fmt(gap(['noncancel3']) - gap(['minimal']))}")
    if "noncancel5" in fams:
        print(f"      [A-B](noncancel5) - [A-B](minimal)     {B.fmt(gap(['noncancel5']) - gap(['minimal']))}")
    print(f"  H6  [A-B](noop3) - [A-B](minimal)          {B.fmt(gap(['noop3']) - gap(['minimal']))}")


if __name__ == "__main__":
    main()
