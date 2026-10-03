"""Behavioural analysis: readback, accuracy by condition x mode x family (non-fixed outer cells),
image-text gap D(f) = A_text(f) - A_image(f), and the length-matched interaction
dD = [D(noncancelK) - D(noopK)] with 95% cluster-bootstrap CIs over grids.

Usage: python analysis/analyse_d4.py results/qwen2.5-vl-7b/E0/results.jsonl [--img A_img_grid --txt B_txt_rows]
"""
import argparse

import numpy as np
import pandas as pd

CHANCE = 1 / 9


def load(path):
    df = pd.read_json(path, lines=True)
    df["correct"] = df["correct"].astype(float)
    return df


def boot_ci(per_grid_fn, grids, n=2000, seed=0):
    """per_grid_fn(sample_of_grids) -> statistic; resample grids with replacement."""
    rng = np.random.default_rng(seed)
    stats = [per_grid_fn(rng.choice(grids, size=len(grids), replace=True)) for _ in range(n)]
    return np.percentile(stats, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--img", default="A_img_grid")
    ap.add_argument("--txt", nargs="+", default=["B_txt_rows", "D_blank_txt"])
    a = ap.parse_args()
    df = load(a.path)
    pd.set_option("display.width", 200)

    rb = df[df.kind == "readback"]
    print("== Readback accuracy (no operations), all 9 cells ==")
    print(rb.pivot_table(index="condition", columns="mode", values="correct", aggfunc="mean").round(3))
    print("\n== Probability mass on the 9 valid answers (format compliance) ==")
    print(df.pivot_table(index="condition", columns="mode", values="option_mass", aggfunc="mean").round(3))

    t = df[(df.kind == "task") & (~df.fixed)]
    fam_order = [f for f in ["minimal", "noop3", "noncancel3", "noop5", "noncancel5", "detour_late", "detour_double"]
                 if f in set(t.family)]
    print("\n== Task accuracy, non-fixed outer cells (chance = 0.111) ==")
    acc = t.pivot_table(index=["mode", "condition"], columns="family", values="correct", aggfunc="mean")[fam_order]
    print(acc.round(3))
    print("\n== Accuracy by net (minimal family) ==")
    print(t[t.family == "minimal"].pivot_table(index=["mode", "condition"], columns="net", values="correct",
                                               aggfunc="mean").round(3))

    # per-grid accuracy table: (mode, condition, family, grid) -> acc
    g = t.groupby(["mode", "condition", "family", "grid"])["correct"].mean()
    grids = np.array(sorted(t.grid.unique()))
    for mode in sorted(t["mode"].unique()):
        for txt in a.txt:
            if (mode, txt) not in acc.index or (mode, a.img) not in acc.index:
                continue
            print(f"\n== mode={mode}: gap D = A[{txt}] - A[{a.img}] ==")

            def gap(f, gs):
                return float(np.mean([g[(mode, txt, f, x)] - g[(mode, a.img, f, x)] for x in gs]))

            for f in fam_order:
                lo, hi = boot_ci(lambda gs: gap(f, gs), grids)
                print(f"  D({f:11s}) = {gap(f, grids):+.3f}  [{lo:+.3f}, {hi:+.3f}]")
            for k in (3, 5):
                nc, nop = f"noncancel{k}", f"noop{k}"
                if nc in fam_order and nop in fam_order:
                    stat = lambda gs: gap(nc, gs) - gap(nop, gs)
                    lo, hi = boot_ci(stat, grids)
                    print(f"  dD length-matched u={k} vs u=1: D({nc}) - D({nop}) = {stat(grids):+.3f}  [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
