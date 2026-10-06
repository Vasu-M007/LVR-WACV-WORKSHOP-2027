"""Error geometry on existing P1 rows (no GPU): for wrong, non-stale answers, the city-block distance from the cell
that held the predicted colour originally to the correct source cell, vs the distance expected if the error cell were
uniform over the eligible cells (all except the correct source and the queried cell)."""
import json, sys, collections, random
from gridsim.items import grid_colours
d = lambda a, b: abs(a // 3 - b // 3) + abs(a % 3 - b % 3)
for path in sys.argv[1:]:
    agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0, 0])
    for l in open(path):
        r = json.loads(l)
        if r["family"] not in ("noncancel3", "noncancel5", "minimal", "chain2") or r["correct"] or r["capture"]:
            continue
        names = grid_colours(r["grid"]); src, q = r["src"], r["q"]
        e = names.index(r["pred"])
        elig = [k for k in range(9) if k not in (src, q)]
        k = (r["cond"], r["mode"])
        a = agg[k]; a[0] += 1; a[1] += d(e, src); a[2] += sum(d(x, src) for x in elig) / len(elig)
        a[3] += d(e, src) == 1; a[4] += sum(d(x, src) == 1 for x in elig) / len(elig)
    print(path)
    for k in sorted(agg):
        n, o, ex, adj, adjx = agg[k]
        print(f"  {k[0]:16s} {k[1]:6s} n={n:4d} dist obs={o/n:.2f} exp={ex/n:.2f}  adjacent obs={adj/n:.2f} exp={adjx/n:.2f}")
