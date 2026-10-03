"""Shared statistics: the grid-clustered bootstrap used by every analysis.

Items are clustered within grids (the same grid appears in every condition and family), so all confidence intervals
resample grids with replacement (4,000 resamples by default) and compute rates as ratios of sums within each resample.
Row 0 of every returned vector is the observed sample; rows 1.. are the resamples."""
import numpy as np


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

    def tot(self, cond, fams, key):
        """Bootstrap vector of the summed count `key` over families `fams` of condition `cond`."""
        k = ["correct", "capture", "err", "cap_err", "n"]
        return sum(self.w @ self.sums[(cond, f)][k.index(key)] for f in fams)

    def rate(self, cond, fams, num="correct", den="n"):
        k = ["correct", "capture", "err", "cap_err", "n"]
        tot = lambda key: sum(self.w @ self.sums[(cond, f)][k.index(key)] for f in fams)
        return tot(num) / np.maximum(tot(den), 1e-9)

    @staticmethod
    def fmt(v):
        lo, hi = np.percentile(v[1:], [2.5, 97.5])
        return f"{v[0]:+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("  *" if lo > 0 or hi < 0 else "")
