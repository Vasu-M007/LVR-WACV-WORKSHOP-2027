"""P3c (PREREG amendment 10): attention knockout. Where does the stale (source) colour reach the answer, and is the
updated colour computed underneath it?

P3a' blocked only the answer position and changed nothing, not even for the cell holding the correct colour (its
positive control failed): information reaches the answer through earlier tokens. P3c therefore hides ONE cell's tokens
(its labelled line "middle-right: black", or its 16 image-patch tokens) from a ROUTE of later query positions, at text
layers >= l:
  all      = every later position (the cell's information is unavailable to the rest of the prompt from layer l on)
  steps    = only the numbered swap steps
  readout  = only the question block (codebook + question), the assistant header, the prefill and the answer position
Cells: source = the queried cell q (holds the ORIGINAL colour; irrelevant to the correct answer because final[q] != q),
target = the cell whose tile ends at q (holds the CORRECT colour; positive control), control = an untouched cell.
Plus one unmasked pass, which on these fresh grids (220-279) also replicates the labelled-text collapse.
Every pass saves all nine option log-probabilities, so the analysis can ask what the model prefers once the stale
colour is excluded.

Amendment 11 adds --mode colour (answer with the colour word, no codebook; the readout route is then the question
alone) and --conds (which arms to run).

Usage: python experiments/mechanism/p3c_knockout.py --model internvl3.5-8b [--mode colour] [--conds L_txt_labelled] [--limit 8]
Writes results/<model>/p3c_knockout[_colour].jsonl (or ..._smoke.jsonl with --limit)."""
import argparse
import json
import math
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
ap.add_argument("--grids", default="220-279")
ap.add_argument("--fracs", nargs="+", type=float, default=[0, 0.25, 0.5, 0.75], help="layer l as a fraction of depth")
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--limit", type=int, default=0, help="smoke test: items per arm")
ap.add_argument("--mode", choices=["code", "colour"], default="code")
ap.add_argument("--conds", nargs="+", default=["L_txt_labelled", "A_img_grid"])
a = ap.parse_args()

lo, hi = map(int, a.grids.split("-"))
S = GridSpace(3)
sc = Scorer(a.model, answer_prefix=a.prefix)
n_layers = sc.model.config.text_config.num_hidden_layers
LAYERS = sorted({int(round(f * n_layers)) for f in a.fracs})
SIDE = int(round(math.sqrt(sc.img_tokens)))
assert SIDE * SIDE == sc.img_tokens, sc.img_tokens
out = f"results/{a.model}/p3c_knockout{'_colour' if a.mode == 'colour' else ''}{'_smoke' if a.limit else ''}.jsonl"
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) and not a.limit else set()


def cell_tokens(side, border_frac=0.12):
    """Image-token indices (row-major side x side grid) whose centres lie inside each tile's coloured square.
    Geometry is in fractions of the image, so it holds for InternVL (16x16), Gemma-3 (16x16) and Qwen2.5-VL (18x18)."""
    out = {}
    for k in range(9):
        r, c = divmod(k, 3)
        y0, y1 = (r + border_frac) / 3, (r + 1 - border_frac) / 3
        x0, x1 = (c + border_frac) / 3, (c + 1 - border_frac) / 3
        out[k] = [i * side + j for i in range(side) for j in range(side)
                  if y0 <= (i + 0.5) / side <= y1 and x0 <= (j + 0.5) / side <= x1]
    return out


CELL_TOK = cell_tokens(SIDE)
assert len({len(v) for v in CELL_TOK.values()}) == 1 and len(CELL_TOK[0]) >= 9, {k: len(v) for k, v in CELL_TOK.items()}


def build(cond):
    items = []
    for g in range(lo, hi + 1):
        names = grid_colours(g)
        image, text = S.make_input(cond, names, family=sc.family)
        cb, order = make_codebook(random.Random(f"code-{g}")) if a.mode == "code" else (None, None)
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
                    items.append(dict(cond=cond, grid=g, family=f, seq=seq, q=q, src=final[q], names=names,
                                      untouched=[k for k in range(9) if k not in involved],
                                      target=names[final[q]], orig=names[q], hops=hops(seq, q), image=image,
                                      prompt=prompt(cond, seq, q, image is not None, text, fil, cb, order),
                                      key=("p3c", cond, tuple(names)),
                                      opts={cb[c]: c for c in COLOURS} if cb else {c: c for c in COLOURS}))
    if a.limit:   # smoke test: a few items of each family
        return ([it for it in items if it["family"] == "minimal"][:a.limit // 2] +
                [it for it in items if it["family"] == "noncancel3"][:a.limit - a.limit // 2])
    return items


def char_spans(it):
    """Character spans, in the prompt, of each cell's labelled line, the swap steps and the question block."""
    p = it["prompt"]
    s0 = p.index("\n1. ") + 1
    r0 = p.index("Color codes:") if "Color codes:" in p else p.index("After all the operations")
    spans = {"steps": (s0, r0), "readout": (r0, len(p))}
    if it["cond"] == "L_txt_labelled":
        for k in range(9):
            line = f"{NAMES[k]}: {it['names'][k]}"
            st = p.index(line)
            spans[k] = (st, st + len(line))
    return spans


def positions(it, ids_b):
    """Token positions (in the padded batch row ids_b) of the cells and routes. The prompt text is tokenised on its own
    (with offsets) and right-aligned to the batch row, which ends with the chat tail and the prefill; the alignment is
    asserted token by token, so a tokenisation mismatch stops the run instead of masking the wrong tokens."""
    chat = sc.chat_text(it["prompt"], it["image"] is not None)
    tail = chat[chat.index(it["prompt"]):]   # the prompt, the chat tail and the prefill
    enc = sc.tok(tail, add_special_tokens=False, return_offsets_mapping=True)
    tids, offs = enc["input_ids"], enc["offset_mapping"]
    base = len(ids_b) - len(tids)
    assert ids_b[base:] == tids, "prompt tokens do not match the end of the batch row"
    tok_in = lambda s, e: [base + i for i, (x, y) in enumerate(offs) if x < e and y > s and y > x]
    sp = char_spans(it)
    pos = {"steps": tok_in(*sp["steps"]), "readout": tok_in(sp["readout"][0], len(tail))}
    if it["cond"] == "L_txt_labelled":
        cells = {k: tok_in(*sp[k]) for k in range(9)}
    else:
        img = [i for i, t in enumerate(ids_b) if t == sc.image_pad_id]
        assert len(img) == sc.img_tokens, len(img)
        cells = {k: [img[t] for t in v] for k, v in CELL_TOK.items()}
    assert pos["readout"][-1] == len(ids_b) - 1, "the readout route must end at the answer position"
    return cells, pos


def pick_control(it, sizes):
    rng = random.Random(f"ctl-{it['grid']}-{it['seq']}-{it['q']}")
    cand = it["untouched"][:]
    rng.shuffle(cand)
    return min(cand, key=lambda k: abs(sizes[k] - sizes[it["q"]]))


items = {c: build(c) for c in a.conds}
runs = [("none", None, None)] + [(cell, route, l) for l in LAYERS for route in ("all", "steps", "readout")
                                 for cell in ("source", "target", "control")]
print(f"{a.model} ({a.mode} mode): {n_layers} text layers, knockout layers {LAYERS}, image side {SIDE}, "
      f"{len(next(iter(items.values())))} items per arm, {len(runs)} passes per arm, arms {a.conds}", flush=True)
t0 = time.time()
with open(out, "a") as fh:
    for cond in a.conds:
        for cell_name, route, layer in runs:
            tag = f"{cell_name}|{route}|{layer}"
            todo = [it for it in items[cond] if f"{cond}|{tag}|{it['grid']}|{it['family']}|{it['seq']}|{it['q']}" not in done]
            for i in range(0, len(todo), a.bs):
                ch = todo[i:i + a.bs]
                info = []

                def pre(enc, texts):
                    pairs = []
                    for b, it in enumerate(ch):
                        ids_b = enc["input_ids"][b].tolist()
                        cells, pos = positions(it, ids_b)
                        ctl = pick_control(it, {k: len(v) for k, v in cells.items()})
                        dev = enc["input_ids"].device
                        if cell_name == "none":
                            info.append((ctl, 0, 0))
                            pairs.append((torch.empty(0, dtype=torch.long, device=dev),) * 2)
                            continue
                        key = cells[{"source": it["q"], "target": it["src"], "control": ctl}[cell_name]]
                        ks = set(key)
                        if route == "all":
                            qry = [p for p in range(min(key), len(ids_b)) if p not in ks]
                        else:
                            qry = [p for p in pos[route] if p > min(key) and p not in ks]
                        info.append((ctl, len(key), len(qry)))
                        pairs.append((torch.tensor(qry, dtype=torch.long, device=dev),
                                      torch.tensor(key, dtype=torch.long, device=dev)))
                        if a.limit and b == 0:
                            dec = lambda ps: repr(sc.tok.decode([ids_b[p] for p in ps]))
                            print(f"  smoke {cond[:5]} {tag}: key {dec(key) if cond[0] == 'L' else str(len(key)) + ' patch tokens'}"
                                  f" | queried {NAMES[it['q']]} | {len(qry)} query positions, first {dec(qry[:6])},"
                                  f" last {dec(qry[-3:])}", flush=True)
                    if cell_name == "none":
                        interventions.clear()
                    else:
                        interventions.set_knockout(layer, pairs)

                res, _ = sc.score_pairs([(it["image"], it["prompt"]) for it in ch], [it["key"] for it in ch],
                                        [it["opts"] for it in ch], [it["target"] for it in ch], list(range(len(ch))),
                                        pre_forward=pre)
                assert cell_name == "none" or interventions.CTRL.calls > 0, "knockout hook was never called"
                interventions.clear()
                for it, (ctl, n_key, n_qry), r in zip(ch, info, res):
                    fh.write(json.dumps(dict(
                        id=f"{cond}|{tag}|{it['grid']}|{it['family']}|{it['seq']}|{it['q']}", cond=cond,
                        cell=cell_name, route=route, layer=layer, grid=it["grid"], family=it["family"], q=it["q"],
                        src=it["src"], ctl=ctl, n_key=n_key, n_query=n_qry, hops=it["hops"], target=it["target"],
                        orig=it["orig"], pred=r["pred"], correct=r["correct"], capture=r["pred"] == it["orig"],
                        option_mass=r["option_mass"], scores={c: round(v, 4) for c, v in r["scores"].items()})) + "\n")
            print(f"{cond} {tag}: {len(todo)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
