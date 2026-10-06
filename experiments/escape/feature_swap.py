"""Escape sprint C16: update granularity (object files). Each tile is a coloured shape (9 colours x 9 shapes, each a
permutation per grid). Operations on a pair of cells, stated in text:
  obj  "Swap the tiles in the X and Y cells."                                        (colour and shape both move)
  col  "Swap the colors of the tiles in the X and Y cells; the shapes do not move."  (only colour moves)
  shp  "Swap the shapes of the tiles in the X and Y cells; the colors do not move."  (only shape moves)
Sequences: one operation (n1) or three operations of the same kind composing to one net exchange (n3, from
gridsim.swaps.noncancel). Queries on a moved cell: the colour code or the shape code of the tile in that cell now.
For a feature the operation leaves in place (shape after col, colour after shp), the correct answer is the original
feature; answering the partner's feature is an over-update ("leak"). Labelled text ("top-left: red circle") and image.

Usage: python experiments/escape/feature_swap.py --model internvl3.5-8b --prefix "Answer: **" --grids 0-19"""
import argparse, json, math, random, time
from PIL import Image, ImageDraw
from gridsim.grid import CODE_POOL, PALETTE, TOKEN_PX
from gridsim.items import grid_colours
from gridsim.swaps import NAMES, PAIRS, apply, noncancel
from gridsim.harness import Scorer

SHAPES = ["circle", "square", "triangle", "star", "heart", "cross", "diamond", "moon", "arrow"]
COLS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black"]


def draw_shape(d, name, cx, cy, r, k):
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


def render(cols, shapes, family, bg=(200, 200, 200)):
    cell = TOKEN_PX[family] * 6
    img = Image.new("RGB", (cell * 3, cell * 3), bg)
    d = ImageDraw.Draw(img)
    pad = int(cell * 0.12)
    for q in range(9):
        r, c = divmod(q, 3)
        d.rectangle([c * cell + pad, r * cell + pad, (c + 1) * cell - pad - 1, (r + 1) * cell - pad - 1], fill=(255, 255, 255))
        draw_shape(d, shapes[q], c * cell + cell / 2, r * cell + cell / 2, cell * 0.3, PALETTE[cols[q]])
    return img


OPTXT = {"obj": "Swap the tiles in the {} and {} cells.",
         "col": "Swap the colors of the tiles in the {} and {} cells; the shapes do not move.",
         "shp": "Swap the shapes of the tiles in the {} and {} cells; the colors do not move."}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--grids", default="0-19")
    ap.add_argument("--conds", nargs="+", default=["L", "A"])
    ap.add_argument("--exp", default="esc_feature_pilot")
    ap.add_argument("--mode", default="code", choices=["code", "word"])
    ap.add_argument("--no_readback", action="store_true")
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    sc = Scorer(a.model, answer_prefix=a.prefix)
    lo, hi = map(int, a.grids.split("-"))
    out = f"results/{a.model}/{a.exp}.jsonl"
    items = []
    for g in range(lo, hi + 1):
        cols = grid_colours(g)
        shapes = SHAPES[:]; random.Random(f"fshape-{g}").shuffle(shapes)
        rng = random.Random(f"fcode-{g}")
        codes = rng.sample(CODE_POOL, 18)
        ccode, scode = dict(zip(COLS, codes[:9])), dict(zip(SHAPES, codes[9:]))
        corder, sorder = COLS[:], SHAPES[:]; rng.shuffle(corder); rng.shuffle(sorder)
        img = render(cols, shapes, sc.family)
        lab = "\n".join(f"{NAMES[k]}: {cols[k]} {shapes[k]}" for k in range(9))
        r2 = random.Random(f"fpairs-{g}")
        for net in r2.sample(PAIRS, 3):
            for depth in ("n1", "n3"):
                seq = [net] if depth == "n1" else noncancel(net, 3, random.Random(f"fnc3-{g}-{net}"))
                fin = apply(seq)[-1]
                for op in ("obj", "col", "shp"):
                    steps = "\n".join(f"{i + 1}. " + OPTXT[op].format(NAMES[p[0]], NAMES[p[1]]) for i, p in enumerate(seq))
                    for q in net:   # the two cells of the net exchange
                        newc = cols[fin[q]] if op in ("obj", "col") else cols[q]
                        news = shapes[fin[q]] if op in ("obj", "shp") else shapes[q]
                        for feat in ("color", "shape"):
                            cb, order = (ccode, corder) if feat == "color" else (scode, sorder)
                            target = newc if feat == "color" else news
                            orig = cols[q] if feat == "color" else shapes[q]
                            partner = cols[fin[q]] if feat == "color" else shapes[fin[q]]
                            codeline = ("Color codes: " if feat == "color" else "Shape codes: ") + \
                                ", ".join(f"{x} = {cb[x]}" for x in order) + "."
                            ques = f"After all the operations, what is the code of the {feat} of the tile in the {NAMES[q]} cell? Answer with one letter."
                            if a.mode == "word":
                                codeline = None
                                ques = f"After all the operations, what is the {feat} of the tile in the {NAMES[q]} cell? Answer with one word."
                            for cond in a.conds:
                                head = (["The image shows a 3x3 grid of tiles; each tile shows one colored shape."] if cond == "A"
                                        else ["Here is a 3x3 grid of tiles; each tile shows one colored shape:", lab])
                                p = "\n".join(head + ["Apply the following operations to the grid, in order.", steps]
                                              + ([codeline] if codeline else []) + [ques])
                                vals = COLS if feat == "color" else SHAPES
                                items.append(dict(cond=cond, grid=g, depth=depth, op=op, feat=feat, q=q, net=list(net),
                                                  target=target, orig=orig, partner=partner,
                                                  changed=target != orig, pair=(img if cond == "A" else None, p),
                                                  key=("feat", g), opts=({cb[x]: x for x in order} if a.mode == "code"
                                                                         else {x: x for x in vals})))
    # readback controls: both features of every cell, both arms
    for g in (range(lo, hi + 1) if a.mode == "code" and not a.no_readback else []):
        cols = grid_colours(g)
        shapes = SHAPES[:]; random.Random(f"fshape-{g}").shuffle(shapes)
        rng = random.Random(f"fcode-{g}")
        codes = rng.sample(CODE_POOL, 18)
        ccode, scode = dict(zip(COLS, codes[:9])), dict(zip(SHAPES, codes[9:]))
        corder, sorder = COLS[:], SHAPES[:]; rng.shuffle(corder); rng.shuffle(sorder)
        img = render(cols, shapes, sc.family)
        lab = "\n".join(f"{NAMES[k]}: {cols[k]} {shapes[k]}" for k in range(9))
        for q in range(9):
            for feat in ("color", "shape"):
                cb, order = (ccode, corder) if feat == "color" else (scode, sorder)
                val = cols[q] if feat == "color" else shapes[q]
                codeline = ("Color codes: " if feat == "color" else "Shape codes: ") + ", ".join(f"{x} = {cb[x]}" for x in order) + "."
                for cond in a.conds:
                    head = (["The image shows a 3x3 grid of tiles; each tile shows one colored shape."] if cond == "A"
                            else ["Here is a 3x3 grid of tiles; each tile shows one colored shape:", lab])
                    p = "\n".join(head + [codeline, f"What is the code of the {feat} of the tile in the {NAMES[q]} cell? Answer with one letter."])
                    items.append(dict(cond=cond, grid=g, depth="readback", op="none", feat=feat, q=q, net=None, target=val,
                                      orig=val, partner=None, changed=False, pair=(img if cond == "A" else None, p),
                                      key=("feat", g), opts={cb[x]: x for x in order}))
    t0 = time.time()
    with open(out, "a") as fh:
        for cond in a.conds:
            sub = [it for it in items if it["cond"] == cond]
            for i in range(0, len(sub), a.bs):
                ch = sub[i:i + a.bs]
                res, _ = sc.score_pairs([it["pair"] for it in ch], [it["key"] for it in ch], [it["opts"] for it in ch],
                                        [it["target"] for it in ch], [str(j) for j in range(len(ch))], use_vis_cache=False)
                for it, r in zip(ch, res):
                    row = {k: it[k] for k in ("cond", "grid", "depth", "op", "feat", "q", "net", "target", "orig", "partner", "changed")}
                    row.update(pred=r["pred"], correct=r["correct"], stale=r["pred"] == it["orig"],
                               leak=(it["partner"] is not None and r["pred"] == it["partner"]), option_mass=r["option_mass"])
                    fh.write(json.dumps(row) + "\n")
            print(f"done {cond}: {len(sub)} items, {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)
