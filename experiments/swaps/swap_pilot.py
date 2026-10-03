"""Validation pilot for the reframe: is the image advantage on the swap task a *channel* effect, or layout, copying or
token budget? Conditions: A (image grid), B (text rows), H (ASCII grid = 2D layout in tokens), G (rows rendered as
pixels), E (text padded to the image token count); answer modes: colour (all) and shared codebook (A, B).
Writes results/<model>/swap_pilot.jsonl (resumable) and prints accuracy / capture tables.

Usage: python experiments/swaps/swap_pilot.py qwen2.5-vl-32b-4bit [grids=20]"""
import json
import os
import random
import sys

import pandas as pd

from gridsim.grid import COLOURS, GridSpace, make_codebook
from gridsim.harness import Scorer
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, families, hops, prompt

model = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-vl-32b-4bit"
n_grids = int(sys.argv[2]) if len(sys.argv) > 2 else 20
prefix = sys.argv[3] if len(sys.argv) > 3 else "Answer:"
runs_arg = sys.argv[4] if len(sys.argv) > 4 else "all"
RUNS = [("A_img_grid", "colour"), ("B_txt_rows", "colour"), ("H_txt_ascii", "colour"), ("G_pix_rows", "colour"),
        ("E_txt_padded", "colour"), ("A_img_grid", "code"), ("B_txt_rows", "code")]
S = GridSpace(3)
sc = Scorer(model, answer_prefix=prefix)
if runs_arg == "colour":
    RUNS = [r for r in RUNS if r[1] == "colour"]
count = lambda s: len(sc.tok(s, add_special_tokens=False).input_ids)
tag = "" if prefix == "Answer:" else "_boldprefix"
out = f"results/{model}/swap_pilot{tag}.jsonl"
os.makedirs(os.path.dirname(out), exist_ok=True)
done = set()
if os.path.exists(out):
    done = {json.loads(l)["id"] for l in open(out)}

for cond, mode in RUNS:
    batch = []
    for g in range(n_grids):
        names = grid_colours(g)
        image, text = S.make_input(cond, names, family=sc.family, pad_to_tokens=sc.img_tokens, count_tokens=count)
        cb, order = make_codebook(random.Random(f"code-{g}")) if mode == "code" else (None, None)
        opts = {c: c for c in COLOURS} if mode == "colour" else {cb[c]: c for c in COLOURS}
        key = ("pilot", cond, tuple(names))
        rng = random.Random(f"swap-{g}")
        specs = [("readback", [], False, q) for q in range(9)]
        for net in rng.sample(PAIRS, 5):
            for f, (seq, fil) in families(net, rng).items():
                final = apply(seq)[-1]
                specs += [(f, seq, fil, q) for q in range(9) if final[q] != q]
        for f, seq, fil, q in specs:
            final = apply(seq)[-1]
            iid = f"{cond}|{mode}|{g}|{f}|{seq}|{q}"
            if iid in done:
                continue
            batch.append(dict(id=iid, cond=cond, mode=mode, grid=g, family=f, q=q, target=names[final[q]],
                              orig=names[q], hops=hops(seq, q), u=sum(isinstance(p, tuple) for p in seq),
                              pair=(image, prompt(cond, seq, q, image is not None, text, fil, cb, order)),
                              key=key, opts=opts))
    bs = 16 if batch and batch[0]["pair"][0] is not None else 32
    with open(out, "a") as fh:
        for i in range(0, len(batch), bs):
            ch = batch[i:i + bs]
            res, _ = sc.score_pairs([b["pair"] for b in ch], [b["key"] for b in ch], [b["opts"] for b in ch],
                                    [b["target"] for b in ch], [b["id"] for b in ch])
            for b, r in zip(ch, res):
                row = {k: v for k, v in b.items() if k not in ("pair", "key", "opts")}
                row.update(correct=r["correct"], pred=r["pred"], capture=r["pred"] == b["orig"],
                           option_mass=r["option_mass"], n_tokens=r["n_tokens"])
                fh.write(json.dumps(row) + "\n")
    print(f"done {cond} {mode}: {len(batch)} items", flush=True)

df = pd.read_json(out, lines=True)
pd.set_option("display.width", 200)
cols = ["readback", "minimal", "filler3", "noop3", "chain2", "noncancel3"]
for v in ("correct", "capture", "option_mass"):
    print(f"\n== {v} ==")
    print(df.pivot_table(index=["mode", "cond"], columns="family", values=v, aggfunc="mean")[cols].round(3))
print("\n== median prompt tokens ==")
print(df.pivot_table(index=["mode", "cond"], values="n_tokens", aggfunc="median"))
