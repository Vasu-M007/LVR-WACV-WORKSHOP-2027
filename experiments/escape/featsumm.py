import json, sys, collections
keys = sys.argv[1].split(",")
for path in sys.argv[2:]:
    rows = [json.loads(l) for l in open(path)]
    agg = collections.defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        k = tuple(str(r.get(x)) for x in keys)
        a = agg[k]; a[0] += 1; a[1] += r["correct"]; a[2] += r.get("stale", False); a[3] += r.get("leak", False)
    print(path)
    for k in sorted(agg):
        n, c, s, l = agg[k]
        print("  " + " ".join(f"{x:9s}" for x in k) + f" n={n:4d} acc={c/n:.3f} stale={s/n:.3f} partner={l/n:.3f}")
