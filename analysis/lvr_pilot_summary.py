"""LVR-7B pilot (exploratory; practice grids 0-19, image arm, code answers, K = 4 latent steps): stale share on swap
items and readback accuracy per latent arm, with 95% grid-bootstrap intervals (4000 resamples) for the contrasts used
in the paper's discussion. Reads results/lvr-7b/esc_lvr_controls_pilot.jsonl. Writes results/lvr_pilot_summary.json."""
import json
from collections import defaultdict

import numpy as np

rows = [json.loads(l) for l in open("results/lvr-7b/esc_lvr_controls_pilot.jsonl")]
G = defaultdict(lambda: defaultdict(list))   # arm -> grid -> rows
for r in rows:
    G[r["arm"]][r["grid"]].append(r)
grids = sorted({r["grid"] for r in rows})


def stat(arm, gs, kind):
    v = []
    for g in gs:
        for r in G[arm][g]:
            if kind == "stale" and r["family"] != "readback":
                v.append(r["pred"] == r["orig"])
            elif kind == "acc" and r["family"] != "readback":
                v.append(r["correct"])
            elif kind == "readback" and r["family"] == "readback":
                v.append(r["correct"])
    return float(np.mean(v))


rng = np.random.default_rng(7)
B = [rng.choice(grids, len(grids)) for _ in range(4000)]
out = {"n_grids": len(grids), "arms": {}, "contrasts": {}}
for arm in G:
    out["arms"][arm] = {k: stat(arm, grids, k) for k in ("stale", "acc", "readback")}
for a, b, k in [("own", "none", "stale"), ("own", "none", "readback"), ("own", "none", "acc"),
                ("own", "mean", "stale"), ("own", "other", "stale"), ("own", "random", "stale"), ("own", "pad", "stale")]:
    if a in G and b in G:
        est = stat(a, grids, k) - stat(b, grids, k)
        bs = [stat(a, s, k) - stat(b, s, k) for s in B]
        out["contrasts"][f"{k}: {a} - {b}"] = [est, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
json.dump(out, open("results/lvr_pilot_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
