"""Error typology on existing P1 rows (no GPU): which simple heuristic explains non-stale errors?
For a query q and swap sequence seq: last_partner = original colour of the cell q was last swapped with;
first_partner = original colour of the first partner; inter = colour at q after some proper prefix."""
import json, sys, collections
from gridsim.swaps import apply
from gridsim.items import grid_colours
for path in sys.argv[1:]:
    agg = collections.defaultdict(collections.Counter)
    for l in open(path):
        r = json.loads(l)
        if r["family"] in ("readback",) or r["cond"] not in ("L_txt_labelled", "A_img_grid"):
            continue
        seq = [tuple(p) for p in r["seq"] if isinstance(p, list)]
        if not seq: continue
        names = grid_colours(r["grid"]); q = r["q"]
        partners = [b if a == q else a for a, b in seq if q in (a, b)]
        lp = names[partners[-1]] if partners else None
        fp = names[partners[0]] if partners else None
        states = apply(seq)
        inter = {names[s[q]] for s in states[1:-1]}
        p = r["pred"]
        if r["correct"]: t = "correct"
        elif r["capture"]: t = "stale"
        elif p == lp: t = "last_partner"
        elif p == fp: t = "first_partner"
        elif p in inter: t = "intermediate"
        else: t = "other"
        agg[(r["cond"], r["mode"], r["family"])][t] += 1
    print(path)
    for k in sorted(agg):
        c = agg[k]; n = sum(c.values())
        print("  %-15s %-6s %-11s n=%4d " % (k + (n,)) + " ".join(f"{t}={c[t]/n:.2f}" for t in ("correct", "stale", "last_partner", "first_partner", "intermediate", "other")))
