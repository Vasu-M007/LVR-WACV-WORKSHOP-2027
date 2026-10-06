"""Escape sprint: what do LVR latents contribute on constructed states? Same items as lvr_pilot (image arm, code mode).
Arms (all with K latent positions unless stated):
  own      the model's own latents
  pad      the latent placeholder token embeddings (positions, no latent content)
  random   Gaussian vectors with the latents' per-step norms
  mean     per-step mean of the batch's latents
  other    latents generated for a matched item on another grid (same family, same queried cell)
  ko       own latents, but hidden (attention knockout, all layers) from every position after the latent block
  none     K = 0 (no latent block)
Practice grids for the pilot."""
import argparse, json, os, random, time
import torch
from experiments.escape.lvrscorer import LatentScorer
from gridsim import interventions as iv
from gridsim.grid import COLOURS, GridSpace, make_codebook
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, families, noncancel, prompt

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="lvr-7b")
ap.add_argument("--K", type=int, default=8)
ap.add_argument("--grids", default="0-19")
ap.add_argument("--conds", nargs="+", default=["A_img_grid"])
ap.add_argument("--fams", nargs="+", default=["readback", "minimal", "noncancel3"])
ap.add_argument("--arms", nargs="+", default=["own", "pad", "random", "mean", "other", "ko", "none"])
ap.add_argument("--exp", default="esc_lvr_controls_pilot")
ap.add_argument("--bs", type=int, default=16)
a = ap.parse_args()

sc = LatentScorer(a.model, K=a.K)
count = lambda s: len(sc.tok(s, add_special_tokens=False).input_ids)
lo, hi = map(int, a.grids.split("-"))
S = GridSpace(3)
out = f"results/{a.model}/{a.exp}.jsonl"
t0 = time.time()
for cond in a.conds:
    items = []
    for g in range(lo, hi + 1):
        names = grid_colours(g)
        image, text = S.make_input(cond, names, family=sc.family, pad_to_tokens=sc.img_tokens, count_tokens=count)
        cb, order = make_codebook(random.Random(f"code-{g}"))
        opts = {cb[c]: c for c in COLOURS}
        rng = random.Random(f"swap-{g}")
        specs = [("readback", None, [], q) for q in range(9)]
        for net in rng.sample(PAIRS, 5):
            fams = families(net, rng)
            fams["noncancel5"] = (noncancel(net, 5, random.Random(f"nc5-{g}-{net}")), False)
            for f, (seq, fil) in fams.items():
                final = apply(seq)[-1]
                specs += [(f, net, seq, q) for q in range(9) if final[q] != q]
        for j, (f, net, seq, q) in enumerate(specs):
            if f not in a.fams:
                continue
            final = apply(seq)[-1] if seq else list(range(9))
            items.append(dict(cond=cond, grid=g, family=f, seq=seq, q=q, src=final[q], target=names[final[q]],
                              orig=names[q], slot=(f, q, j), pair=(image, prompt(cond, seq, q, image is not None, text,
                              False, cb, order)), key=("esc", cond, tuple(names)), opts=opts))
    # pass 1: own latents (stored for the 'other' arm)
    bank = {}
    for arm in a.arms:
        sc.replace = "own" if arm in ("own", "ko", "none") else arm
        for i in range(0, len(items), a.bs):
            ch = items[i:i + a.bs]
            if arm == "other":   # partner: same family and queried cell, next grid (cyclic) in the pilot range
                parts = []
                for it in ch:
                    g2 = lo + (it["grid"] - lo + 1) % (hi - lo + 1)
                    cand = [k for k in bank if k[0] == g2 and k[1] == it["family"] and k[2] == it["q"]]
                    parts.append(bank[cand[0]] if cand else bank[next(iter(bank))])
                sc.override = torch.stack(parts).to(sc.device)
            pre = None
            if arm == "ko":
                def pre(enc, texts):
                    ids = enc["input_ids"]
                    pos = (ids[0] == sc.lat_id).nonzero().flatten()
                    L = ids.shape[1]
                    after = torch.arange(int(pos[-1]) + 1, L, device=ids.device)
                    iv.set_knockout(0, [(after, pos.to(ids.device)) for _ in range(ids.shape[0])])
            res, _ = sc.score_pairs([b["pair"] for b in ch], [b["key"] for b in ch], [b["opts"] for b in ch],
                                    [b["target"] for b in ch], [str(j) for j in range(len(ch))],
                                    K=0 if arm == "none" else a.K, pre_forward=pre)
            iv.clear()
            if arm == "own":
                for it, lat in zip(ch, sc.own_latents):
                    bank[(it["grid"], it["family"], it["q"])] = lat.detach().clone()
            with open(out, "a") as fh:
                for b, r in zip(ch, res):
                    row = {k: v for k, v in b.items() if k not in ("pair", "key", "opts", "slot")}
                    row.update(arm=arm, K=a.K, pred=r["pred"], correct=r["correct"], capture=r["pred"] == b["orig"],
                               option_mass=r["option_mass"])
                    fh.write(json.dumps(row) + "\n")
        print(f"done {cond} {arm}: {len(items)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
