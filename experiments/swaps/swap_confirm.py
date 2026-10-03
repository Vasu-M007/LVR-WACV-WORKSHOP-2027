"""Confirmatory swap run (PREREG.md): fresh grids, fixed conditions and families, per-model prefill fixed by the format
check. Same item construction as experiments/swaps/swap_pilot.py; noncancel5 is drawn from its own seed so the other families are
identical to what swap_pilot.py would generate for the same grid. Resumable; appends a compute-log line to explog.jsonl.

Usage: python experiments/swaps/swap_confirm.py --model qwen2.5-vl-32b-4bit --prefix "Answer: **" --grids 100-159"""
import argparse
import json
import os
import random
import time

import torch

from gridsim.grid import COLOURS, GridSpace, make_codebook
from gridsim.harness import Scorer
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, families, hops, noncancel, prompt

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--grids", default="100-159")
ap.add_argument("--conds", nargs="+", default=["A_img_grid", "B_txt_rows", "H_txt_ascii", "E_txt_padded", "G_pix_rows"])
ap.add_argument("--modes", nargs="+", default=["colour"])
ap.add_argument("--code-conds", nargs="+", default=["A_img_grid", "B_txt_rows"], help="conditions run in code mode")
ap.add_argument("--exp", default="swap_confirm")
a = ap.parse_args()

lo, hi = map(int, a.grids.split("-"))
grids = range(lo, hi + 1)
S = GridSpace(3)
sc = Scorer(a.model, answer_prefix=a.prefix)
count = lambda s: len(sc.tok(s, add_special_tokens=False).input_ids)
out = f"results/{a.model}/{a.exp}.jsonl"
os.makedirs(os.path.dirname(out), exist_ok=True)
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
runs = [(c, m) for m in a.modes for c in (a.conds if m == "colour" else a.code_conds)]

t0, n = time.time(), 0
torch.cuda.reset_peak_memory_stats()
for cond, mode in runs:
    batch = []
    for g in grids:
        names = grid_colours(g)
        image, text = S.make_input(cond, names, family=sc.family, pad_to_tokens=sc.img_tokens, count_tokens=count)
        cb, order = make_codebook(random.Random(f"code-{g}")) if mode == "code" else (None, None)
        opts = {c: c for c in COLOURS} if mode == "colour" else {cb[c]: c for c in COLOURS}
        key = ("confirm", cond, tuple(names))
        rng = random.Random(f"swap-{g}")
        specs = [("readback", None, [], False, q) for q in range(9)]
        for net in rng.sample(PAIRS, 5):
            fams = families(net, rng)
            fams["noncancel5"] = (noncancel(net, 5, random.Random(f"nc5-{g}-{net}")), False)
            for f, (seq, fil) in fams.items():
                final = apply(seq)[-1]
                specs += [(f, net, seq, fil, q) for q in range(9) if final[q] != q]
        for f, net, seq, fil, q in specs:
            final = apply(seq)[-1]
            iid = f"{cond}|{mode}|{g}|{f}|{seq}|{q}"
            if iid in done:
                continue
            batch.append(dict(id=iid, cond=cond, mode=mode, grid=g, family=f, net=net, seq=seq, q=q, src=final[q],
                              target=names[final[q]], orig=names[q], hops=hops(seq, q),
                              u=sum(isinstance(p, tuple) for p in seq),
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
                           option_mass=r["option_mass"], n_tokens=r["n_tokens"], prefix=a.prefix)
                fh.write(json.dumps(row) + "\n")
            n += len(ch)
    print(f"done {cond} {mode}: {len(batch)} items, {time.time() - t0:.0f} s", flush=True)

el = time.time() - t0
log = dict(exp=a.exp, model=a.model, gpu=torch.cuda.get_device_name(), passes=n, runtime_s=round(el),
           throughput=round(n / max(el, 1e-9), 1), vram_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1),
           precision="nf4+bf16" if a.model.endswith("-4bit") else "bf16", args=vars(a),
           finished=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
with open("explog.jsonl", "a") as f:
    f.write(json.dumps(log) + "\n")
print("DONE", log, flush=True)
