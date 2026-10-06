"""Escape sprint pilot: operations before the state (ops_first) vs the standard order (state_first).
In a decoder-only model, state tokens that come after the operations can attend to them, so each entry / patch could
compute its own destination while it is read; with the state first, the update can only be computed later (at the
code list / question). Practice grids only for the pilot.

Usage: python experiments/escape/opsfirst_pilot.py --model internvl3.5-8b --prefix "Answer: **" --grids 0-19"""
import argparse
import json
import os
import random
import time

from gridsim.grid import COLOURS, GridSpace, make_codebook
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, families, noncancel, prompt, question, step_text

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--grids", default="0-19")
ap.add_argument("--conds", nargs="+", default=["L_txt_labelled", "A_img_grid"])
ap.add_argument("--modes", nargs="+", default=["code"])
ap.add_argument("--orders", nargs="+", default=["state_first", "ops_first"])
ap.add_argument("--fams", nargs="+", default=["minimal", "noncancel3", "noncancel5"])
ap.add_argument("--exp", default="esc_opsfirst_pilot")
ap.add_argument("--bs", type=int, default=16)
a = ap.parse_args()

OPS_HEAD = ("The following operations will be applied to a 3x3 grid of colored tiles, in order. Each operation moves "
            "whole tiles; tiles keep their color.")


def ops_first(seq, q, has_image, state_text, cb, order):
    steps = "\n".join(f"{i + 1}. {step_text(p)}" for i, p in enumerate(seq))
    lead = "\n".join([OPS_HEAD, steps, "The image shows the grid before the operations." if has_image else
                      "Here is the grid before the operations:"])
    tail = question(q, cb, order)
    if has_image:
        return (lead + "\n", "\n".join(tail))
    return "\n".join([lead, state_text] + tail)


from gridsim.harness import Scorer
sc = Scorer(a.model, answer_prefix=a.prefix)
count = lambda s: len(sc.tok(s, add_special_tokens=False).input_ids)
lo, hi = map(int, a.grids.split("-"))
S = GridSpace(3)
out = f"results/{a.model}/{a.exp}.jsonl"
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
t0 = time.time()
for cond in a.conds:
    for mode in a.modes:
        for orde in a.orders:
            batch = []
            for g in range(lo, hi + 1):
                names = grid_colours(g)
                image, text = S.make_input(cond, names, family=sc.family, pad_to_tokens=sc.img_tokens, count_tokens=count)
                cb, order = make_codebook(random.Random(f"code-{g}")) if mode == "code" else (None, None)
                opts = {c: c for c in COLOURS} if mode == "colour" else {cb[c]: c for c in COLOURS}
                rng = random.Random(f"swap-{g}")
                specs = []
                for net in rng.sample(PAIRS, 5):
                    fams = families(net, rng)
                    fams["noncancel5"] = (noncancel(net, 5, random.Random(f"nc5-{g}-{net}")), False)
                    for f, (seq, fil) in fams.items():
                        final = apply(seq)[-1]
                        specs += [(f, net, seq, q) for q in range(9) if final[q] != q and f in a.fams]
                for f, net, seq, q in specs:
                    final = apply(seq)[-1]
                    iid = f"{cond}|{mode}|{orde}|{g}|{f}|{seq}|{q}"
                    if iid in done:
                        continue
                    has_img = image is not None
                    p = (prompt(cond, seq, q, has_img, text, False, cb, order) if orde == "state_first"
                         else ops_first(seq, q, has_img, text, cb, order))
                    batch.append(dict(id=iid, cond=cond, mode=mode, order=orde, grid=g, family=f, seq=seq, q=q,
                                      target=names[final[q]], orig=names[q], pair=(image, p),
                                      key=("esc", cond, tuple(names)), opts=opts))
            with open(out, "a") as fh:
                for i in range(0, len(batch), a.bs):
                    ch = batch[i:i + a.bs]
                    res, _ = sc.score_pairs([b["pair"] for b in ch], [b["key"] for b in ch], [b["opts"] for b in ch],
                                            [b["target"] for b in ch], [b["id"] for b in ch])
                    for b, r in zip(ch, res):
                        row = {k: v for k, v in b.items() if k not in ("pair", "key", "opts")}
                        row.update(correct=r["correct"], pred=r["pred"], capture=r["pred"] == b["orig"],
                                   option_mass=r["option_mass"], prefix=a.prefix)
                        fh.write(json.dumps(row) + "\n")
            print(f"done {cond} {mode} {orde}: {len(batch)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
