"""Validation: does the modality ranking on the swap task change when the model may reason in text (CoT)?
Same items as swap_pilot (A vs B, colour mode), a stratified subset, greedy generation.
Writes results/<model>/swap_cot.jsonl. Usage: python experiments/swaps/swap_cot.py qwen2.5-vl-32b-4bit [per_cell=40]"""
import json
import os
import random
import re
import sys

import pandas as pd
import torch

from gridsim.grid import COLOURS, GridSpace
from gridsim.harness import Scorer
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, families, prompt

model = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-vl-32b-4bit"
per_cell = int(sys.argv[2]) if len(sys.argv) > 2 else 40
S = GridSpace(3)
sc = Scorer(model)
out = f"results/{model}/swap_cot.jsonl"
rng0 = random.Random(0)
rows = []
for cond in ("A_img_grid", "B_txt_rows"):
    pool = {}
    for g in range(20):
        names = grid_colours(g)
        image, text = S.make_input(cond, names, family=sc.family)
        rng = random.Random(f"swap-{g}")
        for net in rng.sample(PAIRS, 5):
            for f, (seq, fil) in families(net, rng).items():
                final = apply(seq)[-1]
                for q in range(9):
                    if final[q] != q:
                        p = prompt(cond, seq, q, image is not None, text, fil).replace(
                            "Answer with one word.", "Think step by step, then finish with 'Answer: <color>'.")
                        pool.setdefault(f, []).append(dict(cond=cond, family=f, grid=g, q=q, target=names[final[q]],
                                                           orig=names[q], image=image, prompt=p))
    for f in ("minimal", "noop3", "chain2", "noncancel3"):
        sample = rng0.sample(pool[f], per_cell)
        for i in range(0, len(sample), 20):
            ch = sample[i:i + 20]
            texts = [sc.chat_text(x["prompt"], x["image"] is not None) for x in ch]
            imgs = [x["image"] for x in ch] if ch[0]["image"] is not None else None
            enc = sc.processor(text=texts, images=imgs, padding=True, return_tensors="pt").to("cuda")
            with torch.no_grad():
                gen = sc.model.generate(**enc, max_new_tokens=600, do_sample=False)
            for x, gtoks in zip(ch, gen):
                txt = sc.tok.decode(gtoks[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                m = re.findall(r"Answer:\s*\**\s*([A-Za-z]+)", txt)
                pred = m[-1].lower() if m else None
                rows.append(dict(cond=cond, family=f, grid=x["grid"], q=x["q"], target=x["target"], pred=pred,
                                 correct=pred == x["target"], capture=pred == x["orig"], parsed=pred in COLOURS,
                                 text=txt))
        print(f"{cond} {f}: {sum(r['correct'] for r in rows if r['cond'] == cond and r['family'] == f)}/{per_cell}",
              flush=True)
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as fh:
    for r in rows:
        fh.write(json.dumps(r) + "\n")
df = pd.DataFrame(rows)
print(df.pivot_table(index="cond", columns="family", values=["correct", "capture", "parsed"], aggfunc="mean").round(2))
