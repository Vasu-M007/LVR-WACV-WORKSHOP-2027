"""Harness correctness checks (run on the GPU before any experiment).
1. visual-token count = 324 for the 504 px grid (81 for the low-token grid)
2. answer is scored at the last position; left padding does not change logits (batch vs single)
3. greedy generations agree with the forced choice
4. noopK and noncancelK prompts have identical token counts inside the full chat input
"""
import random
import sys
import time

import numpy as np

from gridsim.harness import Scorer
from gridsim.items import make_items

model = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-vl-7b"
sc = Scorer(model)
items = make_items(range(2), ["A_img_grid", "B_txt_rows", "D_blank_txt", "F_img_lowtok"], ["colour", "code"],
                   ["minimal", "noop5", "noncancel5"], nets=["R90", "FLR"], queries=[0, 2])
by_cond = {}
for it in items:
    by_cond.setdefault(it["condition"], []).append(it)

# 1. visual tokens
for cond, want in [("A_img_grid", 324), ("D_blank_txt", 324), ("F_img_lowtok", 81), ("B_txt_rows", 0)]:
    r, _ = sc.score(by_cond[cond][:2])
    assert all(x["n_image_tokens"] == want for x in r), (cond, [x["n_image_tokens"] for x in r])
print("1. visual-token counts OK")

# 2. batch vs single (left padding): mixed-length batch, compare option scores
for cond in ("A_img_grid", "B_txt_rows"):
    batch = random.Random(0).sample(by_cond[cond], 8)
    rb, _ = sc.score(batch)
    diffs = []
    for it, x in zip(batch, rb):
        rs, _ = sc.score([it])
        diffs.append(max(abs(x["scores"][k] - rs[0]["scores"][k]) for k in x["scores"]))
        assert x["pred"] == rs[0]["pred"] or max(x["scores"].values()) - sorted(x["scores"].values())[-2] < 0.1
    print(f"2. {cond}: max |batched - single| log-prob = {max(diffs):.4f}")

# 3. greedy agreement
sample = [it for c in ("A_img_grid", "B_txt_rows") for it in by_cond[c]][:48]
agree, n = 0, 0
for i in range(0, len(sample), 16):
    chunk = sample[i:i + 16]
    gens = sc.generate(chunk)
    res, _ = sc.score(chunk)
    for it, g, r in zip(chunk, gens, res):
        word = g.split()[0].strip(".,").lower() if g else ""
        opts = {k.lower(): v for k, v in sc.options(it).items()}
        agree += opts.get(word) == r["pred"]
        n += 1
print(f"3. greedy agreement {agree}/{n}; example generations: {gens[:4]}")

# 4. token-length matching inside the full chat input
for cond in ("A_img_grid", "B_txt_rows"):
    L = {}
    for it in by_cond[cond]:
        if it["mode"] == "colour" and it["query"] == 0:
            r, _ = sc.score([it])
            L[(it["grid"], it["net"], it["family"])] = r[0]["n_tokens"]
    for (g, net, f), v in L.items():
        if f == "noop5":
            assert v == L[(g, net, "noncancel5")], (cond, g, net, v, L[(g, net, "noncancel5")])
    print(f"4. {cond}: noop5 == noncancel5 token counts; lengths {sorted(set(L.values()))}")

# throughput
for cond in ("A_img_grid", "B_txt_rows"):
    its = (by_cond[cond] * 4)[:64]
    for bs in (16, 32):
        t = time.time()
        for i in range(0, len(its), bs):
            sc.score(its[i:i + bs])
        print(f"throughput {cond} bs={bs}: {len(its) / (time.time() - t):.1f} items/s")
print("ALL HARNESS CHECKS DONE")
