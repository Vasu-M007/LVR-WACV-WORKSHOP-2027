"""Escape sprint: latent visual reasoning on constructed states. Same swap items as P1 (code/colour mode, image or
labelled text). --latent K runs the LVR latent loop with K steps; --latent 0 skips the latent block ("<answer>" only).

Usage: python experiments/escape/lvr_pilot.py --model lvr-7b --K 8 --grids 0-19 --exp esc_lvr_pilot"""
import argparse
import json
import os
import random
import time

from experiments.escape.lvrscorer import LatentScorer
from gridsim.grid import COLOURS, GridSpace, make_codebook
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, families, noncancel, prompt

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--Ks", type=int, nargs="+", default=[0, 8])
ap.add_argument("--after", default="<answer>")
ap.add_argument("--grids", default="0-19")
ap.add_argument("--conds", nargs="+", default=["A_img_grid", "L_txt_labelled"])
ap.add_argument("--modes", nargs="+", default=["code"])
ap.add_argument("--fams", nargs="+", default=["readback", "minimal", "noncancel3", "noncancel5"])
ap.add_argument("--exp", default="esc_lvr_pilot")
ap.add_argument("--bs", type=int, default=16)
a = ap.parse_args()

sc = LatentScorer(a.model, K=a.Ks[0], after=a.after)
count = lambda s: len(sc.tok(s, add_special_tokens=False).input_ids)
lo, hi = map(int, a.grids.split("-"))
S = GridSpace(3)
out = f"results/{a.model}/{a.exp}.jsonl"
os.makedirs(os.path.dirname(out), exist_ok=True)
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
t0 = time.time()
for cond in a.conds:
    for mode in a.modes:
        batch = []
        for g in range(lo, hi + 1):
            names = grid_colours(g)
            image, text = S.make_input(cond, names, family=sc.family, pad_to_tokens=sc.img_tokens, count_tokens=count)
            cb, order = make_codebook(random.Random(f"code-{g}")) if mode == "code" else (None, None)
            opts = {c: c for c in COLOURS} if mode == "colour" else {cb[c]: c for c in COLOURS}
            rng = random.Random(f"swap-{g}")
            specs = [("readback", None, [], q) for q in range(9)]
            for net in rng.sample(PAIRS, 5):
                fams = families(net, rng)
                fams["noncancel5"] = (noncancel(net, 5, random.Random(f"nc5-{g}-{net}")), False)
                for f, (seq, fil) in fams.items():
                    final = apply(seq)[-1]
                    specs += [(f, net, seq, q) for q in range(9) if final[q] != q]
            for f, net, seq, q in specs:
                if f not in a.fams:
                    continue
                final = apply(seq)[-1] if seq else list(range(9))
                batch.append(dict(cond=cond, mode=mode, grid=g, family=f, seq=seq, q=q, src=final[q],
                                  target=names[final[q]], orig=names[q],
                                  pair=(image, prompt(cond, seq, q, image is not None, text, False, cb, order)),
                                  key=("esc", cond, tuple(names)), opts=opts))
        for K in a.Ks:
            todo = [b for b in batch if f"{cond}|{mode}|K{K}|{b['grid']}|{b['family']}|{b['seq']}|{b['q']}" not in done]
            with open(out, "a") as fh:
                for i in range(0, len(todo), a.bs):
                    ch = todo[i:i + a.bs]
                    res, _ = sc.score_pairs([b["pair"] for b in ch], [b["key"] for b in ch], [b["opts"] for b in ch],
                                            [b["target"] for b in ch], [str(j) for j in range(len(ch))], K=K)
                    for b, r in zip(ch, res):
                        row = {k: v for k, v in b.items() if k not in ("pair", "key", "opts")}
                        row.update(id=f"{cond}|{mode}|K{K}|{b['grid']}|{b['family']}|{b['seq']}|{b['q']}", K=K,
                                   model=a.model, correct=r["correct"], pred=r["pred"], capture=r["pred"] == b["orig"],
                                   option_mass=r["option_mass"], top_token=r["top_token"], lat_sims=r.get("lat_sims"))
                        fh.write(json.dumps(row) + "\n")
            print(f"done {cond} {mode} K={K}: {len(todo)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
