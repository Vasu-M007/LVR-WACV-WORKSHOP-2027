"""H7 (PREREG.md): does the image-text gap survive when the model may reason in text? Chain-of-thought on the hardest
endpoint-matched family (noncancel5), confirmatory grids, the SAME sampled items in both modalities (paired), greedy.
Writes results/<model>/swap_cot_confirm.jsonl. Compare with the silent accuracy on the same items from swap_confirm.

Usage: python experiments/swaps/swap_cot_confirm.py --model qwen2.5-vl-32b-4bit --grids 100-159 --family noncancel5 --n 40"""
import argparse
import json
import os
import random
import re
import time

import pandas as pd
import torch

from gridsim.grid import COLOURS, GridSpace
from gridsim.harness import Scorer
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, families, noncancel, prompt

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen2.5-vl-32b-4bit")
ap.add_argument("--grids", default="100-159")
ap.add_argument("--family", default="noncancel5")
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--max-new", type=int, default=1200)
ap.add_argument("--bs", type=int, default=20)
a = ap.parse_args()


def parse(txt):
    """Last colour word that directly follows an "Answer:" (overlapping matches, so "Answer:\n**Answer: blue**" -> blue)."""
    cols = [w.lower() for w in re.findall(r"(?=Answer:\s*\**\s*([A-Za-z]+))", txt) if w.lower() in COLOURS]
    return cols[-1] if cols else None


lo, hi = map(int, a.grids.split("-"))
S = GridSpace(3)
sc = Scorer(a.model)
pool = []   # (grid, seq, q): same construction and seeds as experiments/swaps/swap_confirm.py
for g in range(lo, hi + 1):
    rng = random.Random(f"swap-{g}")
    for net in rng.sample(PAIRS, 5):
        fams = families(net, rng)
        fams["noncancel5"] = (noncancel(net, 5, random.Random(f"nc5-{g}-{net}")), False)
        seq, fil = fams[a.family]
        final = apply(seq)[-1]
        pool += [(g, seq, fil, q) for q in range(9) if final[q] != q]
sample = random.Random(f"cot-{a.family}").sample(pool, a.n)

out = f"results/{a.model}/swap_cot_confirm.jsonl"
os.makedirs(os.path.dirname(out), exist_ok=True)
rows, t0 = [], time.time()
for cond in ("A_img_grid", "B_txt_rows"):
    items = []
    for g, seq, fil, q in sample:
        names = grid_colours(g)
        image, text = S.make_input(cond, names, family=sc.family)
        p = prompt(cond, seq, q, image is not None, text, fil).replace(
            "Answer with one word.", "Think step by step, then finish with 'Answer: <color>'.")
        items.append(dict(cond=cond, family=a.family, grid=g, q=q, seq=seq, target=names[apply(seq)[-1][q]],
                          orig=names[q], image=image, prompt=p))
    for i in range(0, len(items), a.bs):
        ch = items[i:i + a.bs]
        texts = [sc.chat_text(x["prompt"], x["image"] is not None) for x in ch]
        imgs = [x["image"] for x in ch] if ch[0]["image"] is not None else None
        enc = sc.processor(text=texts, images=imgs, padding=True, return_tensors="pt",
                           **(sc.proc_kw if imgs else {})).to("cuda")
        with torch.no_grad():
            gen = sc.model.generate(**enc, max_new_tokens=a.max_new, do_sample=False)
        for x, gtoks in zip(ch, gen):
            new = gtoks[enc["input_ids"].shape[1]:]
            txt = sc.tok.decode(new, skip_special_tokens=True)
            pred = parse(txt)
            rows.append(dict(cond=cond, family=a.family, grid=x["grid"], q=x["q"], seq=x["seq"], target=x["target"],
                             pred=pred, correct=pred == x["target"], capture=pred == x["orig"],
                             parsed=pred in COLOURS, n_gen=int((new != sc.tok.pad_token_id).sum()), text=txt))
    print(f"{cond}: {sum(r['correct'] for r in rows if r['cond'] == cond)}/{a.n}, {time.time() - t0:.0f} s", flush=True)
with open(out, "w") as fh:
    for r in rows:
        fh.write(json.dumps(r) + "\n")
df = pd.DataFrame(rows)
print(df.pivot_table(index="cond", values=["correct", "capture", "parsed", "n_gen"], aggfunc="mean").round(3))
