"""Exploratory (post hoc; disclosed in PREREG amendment 28): item-level coupling in the P15 confirmatory grid data.
For each item (grid, pair, queried cell; one feature-only exchange, labelled text, codes), the moved feature and the
untouched feature are asked in separate prompts. Over-update rate of the untouched feature, split by whether the moved
feature was answered correctly (the item was re-addressed) or stale (it was not). Grid bootstrap, 4000 resamples.
Writes results/p15_coupling.json."""
import json
from collections import defaultdict

import numpy as np

MODELS = ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit", "qwen2.5-vl-32b-4bit"]
MOVED = {"col": "color", "shp": "shape"}
out = {}
for m in MODELS:
    rows = [json.loads(l) for l in open(f"results/{m}/esc_feature_conf.jsonl")]
    items = defaultdict(dict)
    for r in rows:
        if r["cond"] == "L" and r["depth"] == "n1" and r["op"] in MOVED:
            items[(r["grid"], tuple(r["net"]), r["q"], r["op"])][r["feat"]] = r
    per_grid = defaultdict(list)
    for (g, _, _, op), v in items.items():
        mv, un = v[MOVED[op]], v["shape" if op == "col" else "color"]
        state = "correct" if mv["correct"] else ("stale" if mv["stale"] else "other")
        per_grid[g].append((state, int(un["leak"]), op))
    grids = sorted(per_grid)

    def rate(chunks, state, op=None):
        x = [l for ch in chunks for s, l, o in ch if s == state and (op is None or o == op)]
        return float(np.mean(x)) if x else None
    rng = np.random.default_rng(0)
    res = {}
    for key, op in (("all", None), ("col", "col"), ("shp", "shp")):
        for state in ("correct", "stale"):
            est = rate([per_grid[g] for g in grids], state, op)
            bs = [rate([per_grid[grids[i]] for i in rng.integers(0, len(grids), len(grids))], state, op) for _ in range(4000)]
            bs = [b for b in bs if b is not None]
            n = sum(1 for g in grids for s, _, o in per_grid[g] if s == state and (op is None or o == op))
            res[f"{key}_{state}"] = dict(est=est, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=n)
    out[m] = res
    print(m, {k: f"{v['est']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] n={v['n']}" for k, v in res.items()})
json.dump(out, open("results/p15_coupling.json", "w"), indent=1)
