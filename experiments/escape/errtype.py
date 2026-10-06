import json, sys, collections
from gridsim.swaps import apply
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    agg = collections.defaultdict(collections.Counter)
    for r in rows:
        if r["family"] == "readback": continue
        seq = [tuple(p) if isinstance(p, list) else p for p in r["seq"]]
        states = apply(seq)  # list of permutations after each step
        names = None
        # colour at q after k steps: names[states[k][q]]; we only have orig/target names, rebuild from grid
        from gridsim.items import grid_colours
        names = grid_colours(r["grid"])
        inter = {names[s[r["q"]]] for s in states[:-1]} - {r["orig"], r["target"]}
        k = (r["mode"], r["family"])
        p = r["pred"]
        t = "correct" if r["correct"] else "stale" if r["capture"] else "intermediate" if p in inter else "other"
        agg[k][t] += 1
    print(path)
    for k in sorted(agg):
        c = agg[k]; n = sum(c.values())
        print(f"  {k[0]:6s} {k[1]:11s} " + " ".join(f"{t}={c[t]/n:.3f}" for t in ("correct", "stale", "intermediate", "other")))
