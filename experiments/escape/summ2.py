import json, sys, collections
keys = sys.argv[1].split(",")
for path in sys.argv[2:]:
    rows = [json.loads(l) for l in open(path)]
    agg = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        k = tuple(str(r.get(x)) for x in keys)
        agg[k][0] += 1; agg[k][1] += r["correct"]; agg[k][2] += r["capture"]
    print(path)
    for k in sorted(agg):
        n, c, s = agg[k]
        print("  " + " ".join(f"{x:14s}" for x in k) + f" n={n:4d} acc={c/n:.3f} stale={s/n:.3f}")
