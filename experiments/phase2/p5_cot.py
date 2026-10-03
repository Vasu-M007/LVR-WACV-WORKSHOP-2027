"""P5 (PREREG amendment 5): is the composition deficit specific to silent computation? Chain-of-thought in code mode on
an off-ceiling model (InternVL), grids 160-219, 40 paired items each from minimal and noncancel3 (seed "cot5-<family>"),
arms A and B, greedy, <= 1,200 new tokens. The silent comparison is the P1 run on the same items.
Writes results/<model>/p5_cot.jsonl. Usage: python experiments/phase2/p5_cot.py --model internvl3.5-8b"""
import argparse
import json
import random
import re
import time

import torch

from gridsim.grid import COLOURS, GridSpace, make_codebook
from gridsim.harness import Scorer
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, families, prompt

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="internvl3.5-8b")
ap.add_argument("--grids", default="160-219")
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--max-new", type=int, default=1200)
ap.add_argument("--bs", type=int, default=20)
ap.add_argument("--conds", nargs="+", default=["A_img_grid", "B_txt_rows"], help="arms (P5' uses A_img_grid L_txt_labelled)")
ap.add_argument("--exp", default="p5_cot")
a = ap.parse_args()


def parse(txt, letters):
    """Last code letter that directly follows an "Answer:" (overlapping matches; tolerates ** and quotes)."""
    hits = re.findall(r"(?=Answer:\s*[\*\"']*\s*([A-Z])\b)", txt)
    hits = [h for h in hits if h in letters]
    return hits[-1] if hits else None


lo, hi = map(int, a.grids.split("-"))
S = GridSpace(3)
sc = Scorer(a.model)
pool = {"minimal": [], "noncancel3": []}
for g in range(lo, hi + 1):
    rng = random.Random(f"swap-{g}")
    for net in rng.sample(PAIRS, 5):
        for f, (seq, fil) in families(net, rng).items():
            if f in pool:
                final = apply(seq)[-1]
                pool[f] += [(g, seq, fil, q) for q in range(9) if final[q] != q]
sample = [(f, x) for f in pool for x in random.Random(f"cot5-{f}").sample(pool[f], a.n)]

rows, t0 = [], time.time()
for cond in a.conds:
    items = []
    for f, (g, seq, fil, q) in sample:
        names = grid_colours(g)
        image, text = S.make_input(cond, names, family=sc.family)
        cb, order = make_codebook(random.Random(f"code-{g}"))
        p = prompt(cond, seq, q, image is not None, text, fil, cb, order)
        assert p.endswith("Answer with one letter.")
        p = p.replace("Answer with one letter.", "Think step by step, then finish with 'Answer: <letter>'.")
        items.append(dict(cond=cond, family=f, grid=g, q=q, seq=seq, target=names[apply(seq)[-1][q]], orig=names[q],
                          image=image, prompt=p, inv={v: k for k, v in cb.items()}))
    for i in range(0, len(items), a.bs):
        ch = items[i:i + a.bs]
        texts = [sc.chat_text(x["prompt"], x["image"] is not None) for x in ch]
        imgs = sc.batch_images([x["image"] for x in ch]) if ch[0]["image"] is not None else None
        enc = sc.processor(text=texts, images=imgs, padding=True, return_tensors="pt",
                           **(sc.proc_kw if imgs else {})).to("cuda")
        with torch.no_grad():
            gen = sc.model.generate(**enc, max_new_tokens=a.max_new, do_sample=False)
        for x, gtoks in zip(ch, gen):
            new = gtoks[enc["input_ids"].shape[1]:]
            txt = sc.tok.decode(new, skip_special_tokens=True)
            code = parse(txt, set(x["inv"]))
            pred = x["inv"].get(code)
            rows.append(dict(cond=cond, family=x["family"], grid=x["grid"], q=x["q"], seq=x["seq"], target=x["target"],
                             code=code, pred=pred, correct=pred == x["target"], capture=pred == x["orig"],
                             parsed=code is not None, n_gen=int((new != sc.tok.pad_token_id).sum()), text=txt))
    print(f"{cond}: {sum(r['correct'] for r in rows if r['cond'] == cond)}/{2 * a.n} correct, "
          f"{sum(r['parsed'] for r in rows if r['cond'] == cond)} parsed, {time.time() - t0:.0f} s", flush=True)
with open(f"results/{a.model}/{a.exp}.jsonl", "w") as fh:
    for r in rows:
        fh.write(json.dumps(r) + "\n")
print("DONE", flush=True)
