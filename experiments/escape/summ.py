import json, sys, collections
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    agg = collections.defaultdict(lambda: [0, 0, 0, 0.0])
    for r in rows:
        k = (r["mode"], r["family"])
        agg[k][0] += 1; agg[k][1] += r["correct"]; agg[k][2] += r["capture"]; agg[k][3] += r["option_mass"]
    print(path)
    for k in sorted(agg):
        n, c, s, m = agg[k]
        print(f"  {k[0]:6s} {k[1]:11s} n={n:4d} acc={c/n:.3f} stale={s/n:.3f} mass={m/n:.2f}")
