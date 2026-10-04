"""Add a larger head set to results/<model>/p3e_heads.json with the P3e selection procedure (phase 2 of p3e_heads.py):
top-k heads by mean attention from the readout to the queried cell's entry on the selection grids, and k layer-matched
random heads (seed "rand-<arm>-<k>"; when a layer has no free head left, the nearest layer that has one). Reads the recorded attention (p3e_attention_<arm>.npy, p3e_items.jsonl).

Usage: python experiments/mechanism/p3e_select_k.py --model qwen2.5-vl-32b-4bit --k 256"""
import argparse
import json
import random

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--k", type=int, required=True)
a = ap.parse_args()
d = f"results/{a.model}"
meta = pd.read_json(f"{d}/p3e_items.jsonl", lines=True)
sel = json.load(open(f"{d}/p3e_heads.json"))
for cond in sel:
    att = np.load(f"{d}/p3e_attention_{cond}.npy").astype(np.float32)
    rows = meta[(meta.cond == cond) & (meta.split == "sel")].row.to_numpy()
    score = att[rows, :, :, 0].mean(0)   # SETS[0] = "q"
    NH = score.shape[1]
    top = [divmod(int(x), NH) for x in np.argsort(-score, axis=None)[:a.k]]
    rng = random.Random(f"rand-{cond}-{a.k}")
    rand = []
    NL = score.shape[0]
    taken = set(top)
    for l, h in top:   # a random head from the same layer; if that layer is used up, from the nearest layer that is not
        for ll in sorted(range(NL), key=lambda x: (abs(x - l), x)):
            choices = [x for x in range(NH) if (ll, x) not in taken]
            if choices:
                pick = (ll, rng.choice(choices))
                rand.append(pick)
                taken.add(pick)
                break
    sel[cond][str(a.k)] = {"top": top, "rand": rand}
    print(f"{cond}: top-{a.k} over {len({l for l, _ in top})} layers")
json.dump(sel, open(f"{d}/p3e_heads.json", "w"))
