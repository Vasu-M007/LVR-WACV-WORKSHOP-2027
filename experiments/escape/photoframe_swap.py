"""Escape sprint C16, second visual encoding: natural photos in the tiles (Imagenette, as P10) with a coloured frame
around each photo. Features: the object (photo class) and the frame colour (9 colours). Operations between two cells:
swap tiles (obj), swap frame colours only (frm: "the photos do not move"), swap photos only (pho: "the frames do not
move"). One operation. Queries: the object code or the frame-colour code of one of the two cells. Labelled text arm
("top-left: dog photo in a red frame") and image arm.
Usage: python experiments/escape/photoframe_swap.py --model internvl3.5-8b --prefix "Answer: **" --grids 900-919"""
import argparse, json, random, time
from PIL import Image, ImageDraw
from gridsim.grid import CODE_POOL, PALETTE, TOKEN_PX
from gridsim.harness import Scorer
from gridsim.items import grid_colours
from gridsim.objects import _square, grid_objects, OBJECTS
from gridsim.swaps import NAMES, PAIRS

COLS = list(PALETTE)
OPTXT = {"obj": "Swap the tiles in the {X} and {Y} cells.",
         "frm": "Swap the frame colors of the tiles in the {X} and {Y} cells; the photos do not move.",
         "pho": "Swap the photos of the tiles in the {X} and {Y} cells; the frames do not move."}


def render(paths, frames, family, bg=(200, 200, 200)):
    cell = TOKEN_PX[family] * 6
    img = Image.new("RGB", (cell * 3, cell * 3), bg)
    d = ImageDraw.Draw(img)
    pad = int(cell * 0.06); fr = int(cell * 0.12)
    for q in range(9):
        r, c = divmod(q, 3)
        x0, y0 = c * cell + pad, r * cell + pad
        x1, y1 = (c + 1) * cell - pad - 1, (r + 1) * cell - pad - 1
        d.rectangle([x0, y0, x1, y1], fill=PALETTE[frames[q]])
        ph = _square(Image.open(paths[q]).convert("RGB")).resize((x1 - x0 - 2 * fr, y1 - y0 - 2 * fr), Image.LANCZOS)
        img.paste(ph, (x0 + fr, y0 + fr))
    return img


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--grids", default="900-919")
    ap.add_argument("--conds", nargs="+", default=["L", "A"])
    ap.add_argument("--exp", default="esc_photoframe_pilot")
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    sc = Scorer(a.model, answer_prefix=a.prefix)
    lo, hi = map(int, a.grids.split("-"))
    items = []
    for g in range(lo, hi + 1):
        objs, paths = grid_objects(g)
        frames = grid_colours(g)
        rng = random.Random(f"pfcode-{g}")
        codes = rng.sample(CODE_POOL, 18)
        present = objs
        ocode = dict(zip(present, codes[:9])); fcode = dict(zip(COLS, codes[9:]))
        oorder, forder = present[:], COLS[:]; rng.shuffle(oorder); rng.shuffle(forder)
        img = render(paths, frames, sc.family)
        lab = "\n".join(f"{NAMES[k]}: {objs[k]} photo in a {frames[k]} frame" for k in range(9))
        nets = random.Random(f"pfpairs-{g}").sample(PAIRS, 3)
        specs = [("readback", None, q) for q in range(9)] + [(op, net, q) for net in nets for op in OPTXT for q in net]
        for op, net, q in specs:
            if op == "readback":
                p_, step = q, None
            else:
                x, y = net; p_ = y if q == x else x
                step = OPTXT[op].format(X=NAMES[x], Y=NAMES[y])
            for feat in ("object", "frame"):
                moved = op == "obj" or (op == "frm" and feat == "frame") or (op == "pho" and feat == "object")
                vals = objs if feat == "object" else frames
                target = vals[p_] if moved else vals[q]
                cb, order = (ocode, oorder) if feat == "object" else (fcode, forder)
                codeline = ("Object codes: " if feat == "object" else "Frame color codes: ") + ", ".join(f"{v} = {cb[v]}" for v in order) + "."
                what = "the object in the photo of" if feat == "object" else "the frame color of"
                ques = (f"{'After the operation, w' if step else 'W'}hat is the code of {what} the tile in the {NAMES[q]} cell? "
                        "Answer with one letter.")
                for cond in a.conds:
                    head = (["The image shows a 3x3 grid of tiles; each tile shows a photo of one object inside a colored frame."]
                            if cond == "A" else ["Here is a 3x3 grid of tiles; each tile shows a photo of one object inside a colored frame:", lab])
                    pr = "\n".join(head + (["Apply the following operation to the grid.", "1. " + step] if step else []) + [codeline, ques])
                    items.append(dict(cond=cond, grid=g, op=op, feat=feat, q=q, net=(list(net) if net else None),
                                      target=target, orig=vals[q],
                                      partner=(vals[p_] if step else None), changed=target != vals[q],
                                      pair=(img if cond == "A" else None, pr), key=("pf", g), opts={cb[v]: v for v in order}))
    out = f"results/{a.model}/{a.exp}.jsonl"
    t0 = time.time()
    with open(out, "a") as fh:
        for cond in a.conds:
            sub = [it for it in items if it["cond"] == cond]
            for i in range(0, len(sub), a.bs):
                ch = sub[i:i + a.bs]
                res, _ = sc.score_pairs([it["pair"] for it in ch], [it["key"] for it in ch], [it["opts"] for it in ch],
                                        [it["target"] for it in ch], [str(j) for j in range(len(ch))], use_vis_cache=False)
                for it, r in zip(ch, res):
                    row = {k: it[k] for k in ("cond", "grid", "op", "feat", "q", "net", "target", "orig", "partner", "changed")}
                    row.update(pred=r["pred"], correct=r["correct"], stale=r["pred"] == it["orig"],
                               leak=it["partner"] is not None and r["pred"] == it["partner"], option_mass=r["option_mass"])
                    fh.write(json.dumps(row) + "\n")
            print(f"done {cond}: {len(sub)} items, {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)
