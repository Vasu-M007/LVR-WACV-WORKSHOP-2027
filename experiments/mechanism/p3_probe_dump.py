"""P3b (PREREG amendment 5): answer-position hidden states (every layer) for linear probes, code mode, grids 160-219,
families minimal + noncancel3, arms A (image), B (row text), L (labelled text). Same items, prompts and codebooks as
the P1 run (experiments/swaps/swap_confirm.py --exp p1_labelled). Writes results/<model>/p3_hidden_<cond>.npy (float16, items x layers x d;
git-ignored) and results/<model>/p3_hidden_meta.jsonl.

Usage: python experiments/mechanism/p3_probe_dump.py --model qwen2.5-vl-32b-4bit --prefix "Answer: **" """
import argparse
import json
import random
import time

import numpy as np
import torch

from gridsim.grid import COLOURS, GridSpace, make_codebook
from gridsim.harness import Scorer
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, families, hops, prompt

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--grids", default="160-219")
ap.add_argument("--conds", nargs="+", default=["A_img_grid", "B_txt_rows", "L_txt_labelled"])
ap.add_argument("--bs", type=int, default=8)
a = ap.parse_args()
lo, hi = map(int, a.grids.split("-"))
S = GridSpace(3)
sc = Scorer(a.model, answer_prefix=a.prefix)
meta = open(f"results/{a.model}/p3_hidden_meta.jsonl", "w")
t0 = time.time()
for cond in a.conds:
    items = []
    for g in range(lo, hi + 1):
        names = grid_colours(g)
        image, text = S.make_input(cond, names, family=sc.family)
        cb, order = make_codebook(random.Random(f"code-{g}"))
        rng = random.Random(f"swap-{g}")
        for net in rng.sample(PAIRS, 5):
            for f, (seq, fil) in families(net, rng).items():
                if f not in ("minimal", "noncancel3"):
                    continue
                final = apply(seq)[-1]
                for q in range(9):
                    if final[q] != q:
                        items.append(dict(cond=cond, grid=g, family=f, seq=seq, q=q, target=names[final[q]], orig=names[q],
                                          hops=hops(seq, q), pair=(image, prompt(cond, seq, q, image is not None, text, fil, cb, order)),
                                          key=("p3", cond, tuple(names)), opts={cb[c]: c for c in COLOURS}))
    H = None
    for i in range(0, len(items), a.bs):
        ch = items[i:i + a.bs]
        res, hid = sc.score_pairs([b["pair"] for b in ch], [b["key"] for b in ch], [b["opts"] for b in ch],
                                  [b["target"] for b in ch], list(range(len(ch))), keep_hidden=True)
        if H is None:
            H = np.lib.format.open_memmap(f"results/{a.model}/p3_hidden_{cond}.npy", mode="w+", dtype=np.float16,
                                          shape=(len(items),) + tuple(hid.shape[1:]))
        H[i:i + len(ch)] = hid.numpy()
        for j, (b, r) in enumerate(zip(ch, res)):
            meta.write(json.dumps(dict(cond=cond, row=i + j, grid=b["grid"], family=b["family"], q=b["q"],
                                       seq=b["seq"], target=b["target"], orig=b["orig"], hops=b["hops"], pred=r["pred"],
                                       correct=r["correct"], capture=r["pred"] == b["orig"])) + "\n")
        torch.cuda.empty_cache()
    H.flush()
    print(f"done {cond}: {len(items)} items, hidden {H.shape}, {time.time() - t0:.0f} s", flush=True)
meta.close()
print("DONE", flush=True)
