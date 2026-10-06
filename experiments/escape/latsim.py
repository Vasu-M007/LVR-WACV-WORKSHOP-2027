"""Which grid cell does each LVR latent resemble? For image items with latents: rank of the queried cell q and of the
correct source cell src among the 9 cells by cosine similarity, per latent step; argmax cell type shares."""
import json, sys, collections
import numpy as np
for path in sys.argv[1:]:
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(path):
        r = json.loads(l)
        if not r.get("lat_sims"): continue
        S = np.array(r["lat_sims"])          # (K, 9)
        q, src = r["q"], r["src"]
        k = (r["family"], r["K"])
        for t in range(S.shape[0]):
            am = int(S[t].argmax())
            agg[k][t].append(("q" if am == q else "src" if am == src else "other", S[t, q], S[t, src],
                              np.mean([S[t, j] for j in range(9) if j not in (q, src)])))
    print(path)
    for k in sorted(agg):
        print(" ", k)
        for t in sorted(agg[k]):
            v = agg[k][t]; n = len(v)
            c = collections.Counter(x[0] for x in v)
            print(f"    step {t}: argmax q={c['q']/n:.2f} src={c['src']/n:.2f} other={c['other']/n:.2f} | "
                  f"sim q={np.mean([x[1] for x in v]):.3f} src={np.mean([x[2] for x in v]):.3f} others={np.mean([x[3] for x in v]):.3f}")
