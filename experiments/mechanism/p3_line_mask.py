"""P3a' (PREREG amendment 8): is labelled-text source-state capture late re-reading of the queried cell's own line?

InternVL3.5-8B (36 text layers), code mode, fresh grids 160-219, families minimal + noncancel3, arms L (labelled text)
and A (image). At text layers >= l (l in --layers) the answer (last) position is blocked from ONE cell's tokens:
  source  = the queried cell q (its line "middle-right: black" / its 4x4 patch tokens): holds the ORIGINAL colour
  target  = the cell the answer tile came from (src = final[q]): holds the CORRECT colour (positive control)
  control = an untouched cell (in no swap), same token count as the source line where possible
plus an unmasked pass. Image tokens: InternVL's 256 tokens are a row-major 16x16 grid over the 448-px input (28 px
each); a token belongs to a tile when its centre lies inside the tile's coloured square (16 tokens per tile).

Usage: python experiments/mechanism/p3_line_mask.py [--limit 8]   (writes results/internvl3.5-8b/p3_line_mask.jsonl)"""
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
from gridsim.swaps import NAMES, PAIRS, apply, families, hops, prompt

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="internvl3.5-8b")
ap.add_argument("--prefix", default="Answer: **")
ap.add_argument("--grids", default="160-219")
ap.add_argument("--layers", nargs="+", type=int, default=[0, 9, 18, 24, 30])
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--limit", type=int, default=0, help="smoke test: items per arm, written to p3_line_mask_smoke.jsonl")
a = ap.parse_args()

lo, hi = map(int, a.grids.split("-"))
S = GridSpace(3)
sc = Scorer(a.model, answer_prefix=a.prefix)
assert sc.family == "internvl", "patch-to-cell mapping below is for InternVL's 16x16 token grid"
out = f"results/{a.model}/p3_line_mask{'_smoke' if a.limit else ''}.jsonl"
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) and not a.limit else set()


def cell_tokens(side=16, px=448, border_frac=0.12):
    """Token indices (row-major over side x side) whose centres lie inside each tile's coloured square."""
    cell, pad, tok = px / 3, px / 3 * border_frac, px / side
    out = {}
    for k in range(9):
        r, c = divmod(k, 3)
        y0, y1, x0, x1 = r * cell + pad, (r + 1) * cell - pad, c * cell + pad, (c + 1) * cell - pad
        out[k] = [i * side + j for i in range(side) for j in range(side)
                  if y0 <= (i + 0.5) * tok <= y1 and x0 <= (j + 0.5) * tok <= x1]
    return out


CELL_TOK = cell_tokens()
assert all(len(v) == 16 for v in CELL_TOK.values()), {k: len(v) for k, v in CELL_TOK.items()}


def build(cond):
    items = []
    for g in range(lo, hi + 1):
        names = grid_colours(g)
        image, text = S.make_input(cond, names, family=sc.family)
        cb, order = make_codebook(random.Random(f"code-{g}"))
        rng = random.Random(f"swap-{g}")
        for net in rng.sample(PAIRS, 5):
            for f, (seq, fil) in families(net, rng).items():
                if f not in ("minimal", "noncancel3"):
                    continue
                final = apply(seq)[-1]
                involved = {k for p in seq if isinstance(p, tuple) for k in p}
                for q in range(9):
                    if final[q] == q:
                        continue
                    untouched = [k for k in range(9) if k not in involved]
                    items.append(dict(cond=cond, grid=g, family=f, seq=seq, q=q, src=final[q], untouched=untouched,
                                      names=names, target=names[final[q]], orig=names[q], hops=hops(seq, q), image=image,
                                      prompt=prompt(cond, seq, q, image is not None, text, fil, cb, order),
                                      key=("p3line", cond, tuple(names)), opts={cb[c]: c for c in COLOURS}))
    return items[:a.limit] if a.limit else items


def text_positions(it):
    """{cell: unpadded token positions of its labelled line}, plus the token ids, for an L item."""
    chat = sc.chat_text(it["prompt"], False)
    pieces = {k: f"{NAMES[k]}: {it['names'][k]}" for k in range(9)}
    sp, ids = interventions.spans(sc.tok, chat, 0, None, pieces)
    return sp, ids


def pick_control(it, sizes):
    """An untouched cell; for text, prefer one whose line has the same token count as the source line."""
    rng = random.Random(f"ctl-{it['grid']}-{it['seq']}-{it['q']}")
    cand = it["untouched"][:]
    rng.shuffle(cand)
    return min(cand, key=lambda k: abs(sizes[k] - sizes[it["q"]]))


items = {c: build(c) for c in ("L_txt_labelled", "A_img_grid")}
runs = [("none", None)] + [(m, l) for l in a.layers for m in ("source", "target", "control")]
t0 = time.time()
with open(out, "a") as fh:
    for cond in ("L_txt_labelled", "A_img_grid"):
        for mname, layer in runs:
            todo = [it for it in items[cond] if f"{cond}|{mname}|{layer}|{it['grid']}|{it['family']}|{it['seq']}|{it['q']}" not in done]
            for i in range(0, len(todo), a.bs):
                ch = todo[i:i + a.bs]
                info = []

                def pre(enc, texts):
                    rows = []
                    for b, it in enumerate(ch):
                        ids_b = enc["input_ids"][b].tolist()
                        if cond == "L_txt_labelled":
                            sp, ids = text_positions(it)
                            pad = len(ids_b) - len(ids)
                            assert ids_b[pad:] == ids, "token positions do not match the batch"
                            cells = {k: [pad + p for p in v] for k, v in sp.items()}
                        else:
                            img = [p for p, t in enumerate(ids_b) if t == sc.image_pad_id]
                            assert len(img) == 256, len(img)
                            cells = {k: [img[t] for t in v] for k, v in CELL_TOK.items()}
                        ctl = pick_control(it, {k: len(v) for k, v in cells.items()})
                        sel = {"none": [], "source": cells[it["q"]], "target": cells[it["src"]], "control": cells[ctl]}[mname]
                        info.append((ctl, len(sel), len(cells[it["q"]])))
                        rows.append(torch.tensor(sel, dtype=torch.long, device=enc["input_ids"].device))
                        if a.limit and b == 0 and mname == "source" and cond == "L_txt_labelled":
                            print("  smoke: source line decodes to", repr(sc.tok.decode([ids_b[p] for p in sel])),
                                  "| queried cell", NAMES[it["q"]], flush=True)
                    if mname == "none":
                        interventions.clear()
                    else:
                        interventions.set_block(layer, rows)

                res, _ = sc.score_pairs([(it["image"], it["prompt"]) for it in ch], [it["key"] for it in ch],
                                        [it["opts"] for it in ch], [it["target"] for it in ch], list(range(len(ch))),
                                        pre_forward=pre)
                assert mname == "none" or interventions.CTRL.calls > 0, "masking hook was never called"
                interventions.clear()
                for it, (ctl, n_mask, n_src), r in zip(ch, info, res):
                    fh.write(json.dumps(dict(
                        id=f"{cond}|{mname}|{layer}|{it['grid']}|{it['family']}|{it['seq']}|{it['q']}", cond=cond,
                        mask=mname, layer=layer, grid=it["grid"], family=it["family"], q=it["q"], src=it["src"], ctl=ctl,
                        n_masked=n_mask, n_source=n_src, hops=it["hops"], target=it["target"], orig=it["orig"],
                        pred=r["pred"], correct=r["correct"], capture=r["pred"] == it["orig"],
                        option_mass=r["option_mass"])) + "\n")
            print(f"{cond} {mname}@{layer}: {len(todo)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
