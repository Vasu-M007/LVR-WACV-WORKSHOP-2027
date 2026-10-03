"""H8 (PREREG.md), causal: does the answer position's late, direct access to the source-state tokens drive text capture?

For each item, the answer (last) position is blocked from attending to
  - "state":   the given-state tokens (text rows for B; the 324 image tokens for A), or
  - "control": an equal number of irrelevant instruction tokens (the matched control; for A the count matches B's state),
at text-decoder layers >= l, for every l in --layers; plus one unmasked pass. Primary (Amendment 2): text arm (B),
l = --primary, capture(control) - capture(state) pooled over minimal + noop3 + noncancel3, cluster bootstrap over grids.

Usage: python experiments/mechanism/h8_mask.py --model qwen2.5-vl-7b --prefix "Answer:" --grids 100-159
P3a (amendment 5): python experiments/mechanism/h8_mask.py --model qwen2.5-vl-32b-4bit --prefix "Answer: **" --grids 160-219 --mode code \
    --families minimal noncancel3 --layers 0 16 32 40 48 56 --primary 32 --exp p3_mask"""
import argparse
import json
import os
import random
import time

import torch

from gridsim import interventions
from gridsim.grid import COLOURS, GridSpace, make_codebook
from gridsim.harness import Scorer
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, families, head, hops, prompt

INSTR = ("Apply the following operations to the grid, in order. Each operation moves whole tiles; "
         "tiles keep their color.")

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen2.5-vl-7b")
ap.add_argument("--prefix", required=True)
ap.add_argument("--grids", default="100-159")
ap.add_argument("--families", nargs="+", default=["minimal", "noop3", "noncancel3"])
ap.add_argument("--layers", nargs="+", type=int, default=[0, 7, 14, 18, 21, 24])
ap.add_argument("--primary", type=int, default=14)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--limit", type=int, default=0, help="debug: items per condition")
ap.add_argument("--mode", default="colour", choices=["colour", "code"], help="answer mode (code = shared codebook)")
ap.add_argument("--exp", default="h8_mask", help="output file name")
a = ap.parse_args()

lo, hi = map(int, a.grids.split("-"))
S = GridSpace(3)
sc = Scorer(a.model, answer_prefix=a.prefix)
img_tok = "<|image_pad|>"
out = f"results/{a.model}/{a.exp}.jsonl"
os.makedirs(os.path.dirname(out), exist_ok=True)
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()


def build(cond):
    items = []
    for g in range(lo, hi + 1):
        names = grid_colours(g)
        image, text = S.make_input(cond, names, family=sc.family)
        cb, order = make_codebook(random.Random(f"code-{g}")) if a.mode == "code" else (None, None)
        opts = {c: c for c in COLOURS} if a.mode == "colour" else {cb[c]: c for c in COLOURS}
        rng = random.Random(f"swap-{g}")
        for net in rng.sample(PAIRS, 5):
            for f, (seq, fil) in families(net, rng).items():
                if f not in a.families:
                    continue
                final = apply(seq)[-1]
                for q in range(9):
                    if final[q] != q:
                        items.append(dict(cond=cond, grid=g, family=f, seq=seq, q=q, target=names[final[q]],
                                          orig=names[q], hops=hops(seq, q), image=image, state_text=text,
                                          prompt=prompt(cond, seq, q, image is not None, text, fil, cb, order),
                                          key=("h8", cond, tuple(names)), opts=opts))
    return items[:a.limit] if a.limit else items


def positions(it):
    """Unpadded token positions of the state and control spans for one item."""
    chat = sc.chat_text(it["prompt"], it["image"] is not None)
    hdr = head(it["cond"], it["image"] is not None, it["state_text"])[0]
    pieces = {"header": hdr, "instr": INSTR}
    pieces["image" if it["image"] is not None else "state"] = it["state_text"]   # "image" resolves to the pad tokens
    sp, ids = interventions.spans(sc.tok, chat, sc.img_tokens if it["image"] is not None else 0, img_tok, pieces)
    state = sp.get("state", sp.get("image"))
    ctrl_pool = sp["instr"] + sp["header"]          # instruction first, then header (both carry no state)
    return state, ctrl_pool, ids


# the control size is the text arm's state size (number of tokens of the row list), per grid
n_text_state = {}
items = {c: build(c) for c in ("B_txt_rows", "A_img_grid")}
for it in items["B_txt_rows"]:
    st, _, _ = positions(it)
    n_text_state[it["grid"]] = len(st)

runs = [("none", None)] + [(m, l) for l in a.layers for m in ("state", "control")]
t0 = time.time()
with open(out, "a") as fh:
    for cond in ("B_txt_rows", "A_img_grid"):
        for mname, layer in runs:
            todo = [it for it in items[cond] if f"{cond}|{mname}|{layer}|{it['grid']}|{it['family']}|{it['seq']}|{it['q']}"
                    not in done]
            for i in range(0, len(todo), a.bs):
                ch = todo[i:i + a.bs]
                pos = [positions(it) for it in ch]

                def pre(enc, texts):
                    rows = []
                    for b, (state, pool, ids) in enumerate(pos):
                        pad = enc["input_ids"].shape[1] - len(ids)
                        assert enc["input_ids"][b, pad:].tolist() == ids, "token positions do not match the batch"
                        n = n_text_state[ch[b]["grid"]]
                        assert len(pool) >= n, (len(pool), n)
                        sel = state if mname == "state" else pool[:n]
                        rows.append(torch.tensor([pad + p for p in sel], device=enc["input_ids"].device))
                    if mname == "none":
                        interventions.clear()
                    else:
                        interventions.set_block(layer, rows)

                res, _ = sc.score_pairs([(it["image"], it["prompt"]) for it in ch], [it["key"] for it in ch],
                                        [it["opts"] for it in ch], [it["target"] for it in ch],
                                        list(range(len(ch))), pre_forward=pre)
                assert mname == "none" or interventions.CTRL.calls > 0, "masking hook was never called"
                interventions.clear()
                for it, (state, pool, _), r in zip(ch, pos, res):
                    fh.write(json.dumps(dict(
                        id=f"{cond}|{mname}|{layer}|{it['grid']}|{it['family']}|{it['seq']}|{it['q']}", cond=cond,
                        mask=mname, layer=layer, mode=a.mode, grid=it["grid"], family=it["family"], q=it["q"], hops=it["hops"],
                        target=it["target"], orig=it["orig"], pred=r["pred"], correct=r["correct"],
                        capture=r["pred"] == it["orig"], option_mass=r["option_mass"], n_state=len(state),
                        n_masked=len(state) if mname == "state" else (n_text_state[it["grid"]] if mname == "control" else 0),
                        primary=layer == a.primary)) + "\n")
            print(f"{cond} {mname}@{layer}: {len(todo)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
