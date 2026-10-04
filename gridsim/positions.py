"""Item building and token positions shared by the attention experiments (P3e onward).

The same logic as experiments/mechanism/p3c_knockout.py (kept unchanged there, since P3c has run): code-mode items on
the requested grids from the `minimal` and `noncancel3` families, the token positions of each cell (its labelled line,
or its 16 image-patch tokens) and of the two routes (the numbered swap steps; the readout = codebook + question + chat
tail + prefill + answer position). Positions are found by tokenising the prompt with offsets and right-aligning it to
the padded batch row, asserted token by token."""
import math
import random

from gridsim.grid import COLOURS, make_codebook
from gridsim.items import grid_colours
from gridsim.swaps import NAMES, PAIRS, apply, families, hops, prompt


def cell_tokens(side, border_frac=0.12):
    """Image-token indices (row-major side x side grid) whose centres lie inside each tile's coloured square."""
    out = {}
    for k in range(9):
        r, c = divmod(k, 3)
        y0, y1 = (r + border_frac) / 3, (r + 1 - border_frac) / 3
        x0, x1 = (c + border_frac) / 3, (c + 1 - border_frac) / 3
        out[k] = [i * side + j for i in range(side) for j in range(side)
                  if y0 <= (i + 0.5) / side <= y1 and x0 <= (j + 0.5) / side <= x1]
    return out


def build(sc, space, cond, grids, fams=("minimal", "noncancel3"), mode="code"):
    items = []
    for g in grids:
        names = grid_colours(g)
        image, text = space.make_input(cond, names, family=sc.family)
        cb, order = make_codebook(random.Random(f"code-{g}")) if mode == "code" else (None, None)
        rng = random.Random(f"swap-{g}")
        for net in rng.sample(PAIRS, 5):
            for f, (seq, fil) in families(net, rng).items():
                if f not in fams:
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
                                      key=("pos", cond, tuple(names)),
                                      opts={cb[c]: c for c in COLOURS} if cb else {c: c for c in COLOURS}))
    return items


def char_spans(it):
    p = it["prompt"]
    s0 = p.index("\n1. ") + 1
    mark = next((m for m in ("Color codes:", "Object codes:") if m in p), "After all the operations")   # objects: P10
    r0 = p.index(mark)
    a0 = p.index("Apply the following operations")
    spans = {"steps": (s0, r0), "readout": (r0, len(p)), "instruction": (a0, s0 - 1),
             "question": (p.find("After all the operations") if "After all the operations" in p else r0, len(p))}   # P11
    if it["cond"] == "L_txt_labelled":
        for k in range(9):
            line = f"{NAMES[k]}: {it['names'][k]}"
            st = p.index(line)
            spans[k] = (st, st + len(line))
    return spans


def positions(sc, it, ids_b, cell_tok):
    """({cell: positions}, {"steps"|"readout"|"instruction"|"question"|"codelist": positions}) in the padded batch row ids_b."""
    chat = sc.chat_text(it["prompt"], it["image"] is not None)
    tail = chat[chat.index(it["prompt"]):]
    enc = sc.tok(tail, add_special_tokens=False, return_offsets_mapping=True)
    tids, offs = enc["input_ids"], enc["offset_mapping"]
    base = len(ids_b) - len(tids)
    assert ids_b[base:] == tids, "prompt tokens do not match the end of the batch row"
    tok_in = lambda s, e: [base + i for i, (x, y) in enumerate(offs) if x < e and y > s and y > x]
    sp = char_spans(it)
    pos = {"steps": tok_in(*sp["steps"]), "readout": tok_in(sp["readout"][0], len(tail)),
           "instruction": tok_in(*sp["instruction"])}
    assert pos["readout"][-1] == len(ids_b) - 1, "the readout route must end at the answer position"
    # P11 split of the readout: the question (from "After all the operations" to the answer position, chat tail and
    # prefill included) and the code list before it (empty in colour mode); a token straddling the boundary goes to the
    # question, and the two parts partition the readout.
    qs = set(tok_in(sp["question"][0], len(tail)))
    pos["question"] = [p for p in pos["readout"] if p in qs]
    pos["codelist"] = [p for p in pos["readout"] if p not in qs]
    assert pos["question"] and pos["question"][-1] == len(ids_b) - 1
    if it["cond"] == "L_txt_labelled":
        cells = {k: tok_in(*sp[k]) for k in range(9)}
    else:
        img = [i for i, t in enumerate(ids_b) if t == sc.image_pad_id]
        assert len(img) == sc.img_tokens, len(img)
        cells = {k: [img[t] for t in v] for k, v in cell_tok.items()}
    return cells, pos


def pick_control(it, sizes):
    rng = random.Random(f"ctl-{it['grid']}-{it['seq']}-{it['q']}")
    cand = it["untouched"][:]
    rng.shuffle(cand)
    return min(cand, key=lambda k: abs(sizes[k] - sizes[it["q"]]))


def image_side(sc):
    side = int(round(math.sqrt(sc.img_tokens)))
    assert side * side == sc.img_tokens
    return side
