"""P7 (PREREG amendment 5): content other than colour. Nine black shapes on white tiles (A_shape) vs the shape names in
rows (B_shape) or labelled lines (L_shape); code mode (shape -> letter codebook), grids 160-219, readback + minimal +
noncancel3, with the same swap sequences as the colour experiments. Writes results/<model>/p7_shapes.jsonl.
Usage: python experiments/phase2/p7_shapes.py --model qwen2.5-vl-32b-4bit --prefix "Answer: **" """
import argparse
import json
import math
import os
import random
import time

from PIL import Image, ImageDraw

from gridsim.grid import CODE_POOL, TOKEN_PX, GridSpace
from gridsim.harness import Scorer
from gridsim.swaps import NAMES, PAIRS, apply, families, hops, step_text

SHAPES = ["circle", "square", "triangle", "star", "heart", "cross", "diamond", "moon", "arrow"]
S = GridSpace(3)


def draw_shape(d, name, cx, cy, r):
    k = (0, 0, 0)
    if name == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=k)
    elif name == "square":
        d.rectangle([cx - 0.8 * r, cy - 0.8 * r, cx + 0.8 * r, cy + 0.8 * r], fill=k)
    elif name == "triangle":
        d.polygon([(cx, cy - r), (cx + r, cy + 0.8 * r), (cx - r, cy + 0.8 * r)], fill=k)
    elif name == "diamond":
        d.polygon([(cx, cy - r), (cx + 0.75 * r, cy), (cx, cy + r), (cx - 0.75 * r, cy)], fill=k)
    elif name == "star":
        pts = [(cx + (r if i % 2 == 0 else 0.42 * r) * math.sin(i * math.pi / 5),
                cy - (r if i % 2 == 0 else 0.42 * r) * math.cos(i * math.pi / 5)) for i in range(10)]
        d.polygon(pts, fill=k)
    elif name == "cross":
        w = 0.3 * r
        d.rectangle([cx - w, cy - r, cx + w, cy + r], fill=k)
        d.rectangle([cx - r, cy - w, cx + r, cy + w], fill=k)
    elif name == "heart":
        d.ellipse([cx - r, cy - 0.75 * r, cx, cy + 0.15 * r], fill=k)
        d.ellipse([cx, cy - 0.75 * r, cx + r, cy + 0.15 * r], fill=k)
        d.polygon([(cx - 0.97 * r, cy - 0.15 * r), (cx + 0.97 * r, cy - 0.15 * r), (cx, cy + r)], fill=k)
    elif name == "moon":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=k)
        d.ellipse([cx - 0.3 * r, cy - 0.95 * r, cx + 1.2 * r, cy + 0.65 * r], fill=(255, 255, 255))
    elif name == "arrow":
        w = 0.25 * r
        d.rectangle([cx - r, cy - w, cx + 0.2 * r, cy + w], fill=k)
        d.polygon([(cx + 0.1 * r, cy - 0.7 * r), (cx + r, cy), (cx + 0.1 * r, cy + 0.7 * r)], fill=k)


def shape_grid(shapes, family, bg=(200, 200, 200)):
    cell = TOKEN_PX[family] * 6
    img = Image.new("RGB", (cell * 3, cell * 3), bg)
    d = ImageDraw.Draw(img)
    pad = int(cell * 0.12)
    for q, s in enumerate(shapes):
        r, c = divmod(q, 3)
        d.rectangle([c * cell + pad, r * cell + pad, (c + 1) * cell - pad - 1, (r + 1) * cell - pad - 1], fill=(255, 255, 255))
        draw_shape(d, s, c * cell + cell / 2, r * cell + cell / 2, cell * 0.28)
    return img


def grid_shapes(g):
    s = SHAPES[:]
    random.Random(f"shape-{g}").shuffle(s)
    return s


def shape_codebook(g):
    rng = random.Random(f"scode-{g}")
    codes = rng.sample(CODE_POOL, 9)
    order = SHAPES[:]
    rng.shuffle(order)
    return dict(zip(SHAPES, codes)), order


def build_prompt(cond, shapes, seq, q, cb, order):
    if cond == "A_shape":
        h = ["The image shows a 3x3 grid of tiles; each tile has a black shape on it."]
    elif cond == "B_shape":
        h = ["Here is a 3x3 grid of tiles, each with a shape:",
             "\n".join(f"Row {r + 1}: " + ", ".join(shapes[r * 3:(r + 1) * 3]) for r in range(3))]
    else:
        h = ["Here is a 3x3 grid of tiles, each with a shape:", "\n".join(f"{NAMES[k]}: {shapes[k]}" for k in range(9))]
    where = f"the shape on the tile in the {NAMES[q]} cell"
    codes = "Shape codes: " + ", ".join(f"{s} = {cb[s]}" for s in order) + "."
    if not seq:
        return "\n".join(h + [codes, f"What is the code of {where}? Answer with one letter."])
    h.append("Apply the following operations to the grid, in order. Each operation moves whole tiles; tiles keep their shape.")
    h.append("\n".join(f"{i + 1}. {step_text(p)}" for i, p in enumerate(seq)))
    return "\n".join(h + [codes, f"After all the operations, what is the code of {where}? Answer with one letter."])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--grids", default="160-219")
    a = ap.parse_args()
    lo, hi = map(int, a.grids.split("-"))
    sc = Scorer(a.model, answer_prefix=a.prefix)
    out = f"results/{a.model}/p7_shapes.jsonl"
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    t0 = time.time()
    for cond in ("A_shape", "B_shape", "L_shape"):
        batch = []
        for g in range(lo, hi + 1):
            shapes = grid_shapes(g)
            cb, order = shape_codebook(g)
            image = shape_grid(shapes, sc.family) if cond == "A_shape" else None
            rng = random.Random(f"swap-{g}")
            specs = [("readback", [], q) for q in range(9)]
            for net in rng.sample(PAIRS, 5):
                for f, (seq, fil) in families(net, rng).items():
                    if f in ("minimal", "noncancel3"):
                        final = apply(seq)[-1]
                        specs += [(f, seq, q) for q in range(9) if final[q] != q]
            for f, seq, q in specs:
                iid = f"{cond}|code|{g}|{f}|{seq}|{q}"
                if iid in done:
                    continue
                final = apply(seq)[-1]
                batch.append(dict(id=iid, cond=cond, mode="code", grid=g, family=f, seq=seq, q=q, target=shapes[final[q]],
                                  orig=shapes[q], hops=hops(seq, q), key=("p7", cond, tuple(shapes)),
                                  pair=(image, build_prompt(cond, shapes, seq, q, cb, order)), opts={cb[s]: s for s in SHAPES}))
        bs = 16 if cond == "A_shape" else 32
        with open(out, "a") as fh:
            for i in range(0, len(batch), bs):
                ch = batch[i:i + bs]
                res, _ = sc.score_pairs([b["pair"] for b in ch], [b["key"] for b in ch], [b["opts"] for b in ch],
                                        [b["target"] for b in ch], [b["id"] for b in ch])
                for b, r in zip(ch, res):
                    row = {k: v for k, v in b.items() if k not in ("pair", "key", "opts")}
                    row.update(correct=r["correct"], pred=r["pred"], capture=r["pred"] == b["orig"],
                               option_mass=r["option_mass"], prefix=a.prefix)
                    fh.write(json.dumps(row) + "\n")
        print(f"done {cond}: {len(batch)} items, {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
