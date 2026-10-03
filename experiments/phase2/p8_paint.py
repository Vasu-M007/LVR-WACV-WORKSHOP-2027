"""P8 (PREREG amendment 15): are stale answers specific to updates whose effect must be TRACED (moved tiles), or do
they also appear when the new value is STATED (repainted tiles)?

Same grids, prompts and scoring as the swap task, but the operations repaint tiles ("Paint the tile in the top-middle
cell green."). Fresh grids 280-339, code mode, arms L (labelled text) and A (image). Per grid, 5 queried cells (seeded),
each in three paint families:
  paint1        one repaint of the queried cell
  paint3_other  three repaints: the queried cell once (at a random position) and two other cells
  paint3_same   the queried cell repainted three times (three different colours; the last one counts)
plus the swap families minimal and noncancel3 on the same grids (the standard generator), as the matched reference.
New colours are always different from the cell's current colour. Stale = the queried cell's ORIGINAL colour; for
paint3_same, an "intermediate" answer is one of the two earlier repaint colours.

Usage: python experiments/phase2/p8_paint.py --model internvl3.5-8b [--limit 12]
Writes results/<model>/p8_paint.jsonl (p8_paint_smoke.jsonl with --limit)."""
import argparse
import json
import os
import random
import time

from gridsim.grid import COLOURS, GridSpace, make_codebook
from gridsim.harness import Scorer
from gridsim.items import grid_colours
from gridsim.positions import build
from gridsim.swaps import NAMES, head, question

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="internvl3.5-8b")
ap.add_argument("--prefix", default="Answer: **")
ap.add_argument("--grids", default="280-339")
ap.add_argument("--conds", nargs="+", default=["L_txt_labelled", "A_img_grid"])
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

PAINT_INSTRUCTION = "Apply the following operations to the grid, in order. Each operation repaints one tile."


def paint_prompt(cond, steps, q, has_image, state_text, codebook, order):
    h = head(cond, has_image, state_text) + [PAINT_INSTRUCTION]
    body = "\n".join(f"{i + 1}. Paint the tile in the {NAMES[k]} cell {c}." for i, (k, c) in enumerate(steps))
    return "\n".join(h + [body] + question(q, codebook, order))


def paint_items(sc, space, cond, grids):
    items = []
    for g in grids:
        names = grid_colours(g)
        image, text = space.make_input(cond, names, family=sc.family)
        cb, order = make_codebook(random.Random(f"code-{g}"))
        rng = random.Random(f"paint-{g}")
        for q in rng.sample(range(9), 5):
            new = lambda cur, avoid=(): rng.choice([c for c in COLOURS if c != cur and c not in avoid])
            fams = {}
            c1 = new(names[q])
            fams["paint1"] = [(q, c1)]
            others = rng.sample([k for k in range(9) if k != q], 2)
            st = [(others[0], new(names[others[0]])), (others[1], new(names[others[1]]))]
            st.insert(rng.randrange(3), (q, new(names[q])))
            fams["paint3_other"] = st
            s1 = new(names[q]); s2 = new(s1, (names[q],)); s3 = new(s2, (names[q], s1))
            fams["paint3_same"] = [(q, s1), (q, s2), (q, s3)]
            for f, steps in fams.items():
                final = [c for k, c in steps if k == q][-1]
                inter = [c for k, c in steps if k == q][:-1]
                items.append(dict(cond=cond, grid=g, family=f, seq=steps, q=q, target=final, orig=names[q],
                                  inter=inter, image=image, key=("p8", cond, tuple(names)),
                                  prompt=paint_prompt(cond, steps, q, image is not None, text, cb, order),
                                  opts={cb[c]: c for c in COLOURS}))
    return items


lo, hi = map(int, a.grids.split("-"))
sc = Scorer(a.model, answer_prefix=a.prefix)
S = GridSpace(3)
out = f"results/{a.model}/p8_paint{'_smoke' if a.limit else ''}.jsonl"
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) and not a.limit else set()
t0 = time.time()
with open(out, "a") as fh:
    for cond in a.conds:
        items = paint_items(sc, S, cond, range(lo, hi + 1))
        swaps = build(sc, S, cond, range(lo, hi + 1))
        for it in swaps:
            it["inter"] = []
        allit = items + swaps
        if a.limit:
            allit = [x for f in ("paint1", "paint3_other", "paint3_same", "minimal", "noncancel3")
                     for x in [y for y in allit if y["family"] == f][:a.limit // 5 or 1]]
            for x in allit[:3]:
                print("  smoke prompt:\n" + x["prompt"] + "\n  -> target", x["target"], "| original", x["orig"], flush=True)
        todo = [x for x in allit if f"{cond}|{x['grid']}|{x['family']}|{x['seq']}|{x['q']}" not in done]
        for i in range(0, len(todo), a.bs):
            batch = todo[i:i + a.bs]
            res, _ = sc.score_pairs([(x["image"], x["prompt"]) for x in batch], [x["key"] for x in batch],
                                    [x["opts"] for x in batch], [x["target"] for x in batch], list(range(len(batch))))
            for x, r in zip(batch, res):
                fh.write(json.dumps(dict(
                    id=f"{cond}|{x['grid']}|{x['family']}|{x['seq']}|{x['q']}", cond=cond, grid=x["grid"],
                    family=x["family"], q=x["q"], target=x["target"], orig=x["orig"], pred=r["pred"],
                    correct=r["correct"], capture=r["pred"] == x["orig"], intermediate=r["pred"] in x["inter"],
                    option_mass=r["option_mass"])) + "\n")
        print(f"{cond}: {len(todo)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
