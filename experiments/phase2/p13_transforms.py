"""P13: one global operation (rotation, reflection or cyclic shift of the whole grid) instead of swaps.

Stage `behaviour`: every operation in gridsim.transforms.OPS, every queried cell whose content changes, code or colour
answers, labelled text (L) and image (A). Stage `knockout`: the read-out knockouts of P3c/P11 on a subset (queried
entry or a control cell hidden from the read-out, the code list or the question; the operation sentence hidden from the
question), from layer 0. Rows record the correct answer, the visible (stale) answer and, for operations that are not
their own inverse, the inverse-direction answer.

Stage `inverse` (H2): both the grid and the grid after one operation are given (text: two labelled blocks; image: the two
grids side by side in one image); the model picks the operation from the eight descriptions, labelled with consonant
codes in a per-item shuffled order (chance 1/8).

Usage: python experiments/phase2/p13_transforms.py --model internvl3.5-8b --prefix "Answer: **" --stage behaviour
          --grids 460-519 [--modes code] [--conds L_txt_labelled A_img_grid] [--limit N]
Writes results/<model>/p13_<stage>.jsonl (_pilot for grids < 100, _smoke with --limit)."""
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
from gridsim.positions import cell_tokens, image_side, pick_control, positions
from gridsim.swaps import apply, prompt
from gridsim.transforms import OPS, inverse

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="internvl3.5-8b")
ap.add_argument("--prefix", default="Answer: **")
ap.add_argument("--stage", choices=["behaviour", "knockout", "inverse"], default="behaviour")
ap.add_argument("--grids", default="460-519")
ap.add_argument("--modes", nargs="+", default=["code"])
ap.add_argument("--conds", nargs="+", default=["L_txt_labelled", "A_img_grid"])
ap.add_argument("--per_op", type=int, default=2, help="knockout: queried cells per operation and grid")
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

lo, hi = map(int, a.grids.split("-"))
sc = Scorer(a.model, answer_prefix=a.prefix)
SPACE = GridSpace(3)
CELL_TOK = cell_tokens(image_side(sc))
tag = "_smoke" if a.limit else ("_pilot" if hi < 100 else "")
out_path = f"results/{a.model}/p13_{a.stage}{tag}.jsonl"


def items_for(cond, mode, g):
    names = grid_colours(g)
    image, text = SPACE.make_input(cond, names, family=sc.family)
    cb, order = make_codebook(random.Random(f"code-{g}")) if mode == "code" else (None, None)
    rng = random.Random(f"p13-{g}")
    out = []
    for op in OPS:
        perm = OPS[op][1]
        changed = [q for q in range(9) if perm[q] != q]
        if a.stage == "knockout":
            changed = sorted(rng.sample(changed, min(a.per_op, len(changed))))
        inv = inverse(perm)
        for q in changed:
            out.append(dict(cond=cond, mode=mode, grid=g, family=op, op=op, seq=[op], q=q, src=perm[q], names=names,
                            untouched=[k for k in range(9) if perm[k] == k and k != q] or [k for k in range(9) if k not in (q, perm[q])],
                            target=names[perm[q]], orig=names[q],
                            inv_answer=names[inv[q]] if inv[q] != perm[q] else None,
                            image=image, prompt=prompt(cond, [op], q, image is not None, text, False, cb, order),
                            key=("pos", cond, tuple(names)),
                            opts={cb[c]: c for c in COLOURS} if cb else {c: c for c in COLOURS}))
    return out


def inverse_items(cond, g):
    from PIL import Image
    names = grid_colours(g)
    rng = random.Random(f"p13inv-{g}")
    letters = list("BDFGHJKL")
    out = []
    for op in OPS:
        perm = OPS[op][1]
        after = [names[perm[pos]] for pos in range(9)]
        order = list(OPS)
        rng.shuffle(order)
        opts = {letters[i]: o for i, o in enumerate(order)}
        menu = "\n".join(f"{letters[i]}. {OPS[o][0]}" for i, o in enumerate(order))
        ask = "Which operation was applied? Options:\n" + menu + "\nAnswer with one letter."
        if cond == "L_txt_labelled":
            text = ("Here is a 3x3 grid of colored tiles:\n" + SPACE.labelled_text(names) +
                    "\nAfter one operation was applied to the whole grid, it looks like this:\n" + SPACE.labelled_text(after) +
                    "\n" + ask)
            image = None
        else:
            from gridsim.grid import PALETTE, SPARE
            rgb = lambda ns: [PALETTE.get(x, SPARE[1]) for x in ns]
            g0, g1 = SPACE.render(rgb(names), sc.family), SPACE.render(rgb(after), sc.family)
            W = g0.size[0]
            half = int(W * 0.46)
            canvas = Image.new("RGB", (W, W), (255, 255, 255))
            top = (W - half) // 2
            canvas.paste(g0.resize((half, half)), (int(W * 0.02), top))
            canvas.paste(g1.resize((half, half)), (W - half - int(W * 0.02), top))
            image = canvas
            text = ("The image shows a 3x3 grid of colored tiles on the left, and the same grid after one operation was "
                    "applied to the whole grid on the right.\n" + ask)
        target = next(k for k, v in opts.items() if v == op)
        out.append(dict(cond=cond, grid=g, op=op, image=image, prompt=text, opts=opts, target=op, key=("inv", cond, g, op)))
    return out


if a.stage == "inverse":
    t0 = time.time()
    with open(out_path, "a") as fh:
        for cond in a.conds:
            items = [it for g in range(lo, hi + 1) for it in inverse_items(cond, g)]
            if a.limit:
                items = items[:a.limit]
            for i in range(0, len(items), a.bs):
                batch = items[i:i + a.bs]
                res, _ = sc.score_pairs([(it["image"], it["prompt"]) for it in batch], [it["key"] for it in batch],
                                        [it["opts"] for it in batch], [it["target"] for it in batch], list(range(len(batch))),
                                        use_vis_cache=False)
                for it, r in zip(batch, res):
                    fh.write(json.dumps(dict(id=f"{cond}|{it['grid']}|{it['op']}", cond=cond, grid=it["grid"], op=it["op"],
                                             pred=r["pred"], correct=r["correct"], option_mass=r["option_mass"])) + "\n")
            print(f"inverse {cond}: {len(items)} items, {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)
    raise SystemExit


done = set()
if os.path.exists(out_path) and not a.limit:
    done = {json.loads(l)["id"] for l in open(out_path)}
t0 = time.time()
print(f"{a.model} P13 {a.stage}: ops {list(OPS)}; grids {lo}-{hi}; modes {a.modes}; arms {a.conds}", flush=True)
with open(out_path, "a") as fh:
    for mode in a.modes:
        for cond in a.conds:
            items = [it for g in range(lo, hi + 1) for it in items_for(cond, mode, g)]
            if a.limit:
                items = items[:a.limit]
            if a.stage == "behaviour":
                runs = [("none", None, None)]
            else:
                half = sc.model.config.text_config.num_hidden_layers // 2
                runs = [("none", None, None)] + [(k, r, 0) for k in ("q", "ctl") for r in ("readout", "codelist", "question")] \
                    + [("steps", "question", 0), ("instr", "question", 0), ("q", "readout", half)]
                if mode == "colour":
                    runs = [r for r in runs if r[1] != "codelist"]
            for key, route, layer in runs:
                rtag = f"{key}|{route}|{layer}"
                todo = [it for it in items if f"{mode}|{cond}|{rtag}|{it['grid']}|{it['op']}|{it['q']}" not in done]
                for i in range(0, len(todo), a.bs):
                    batch = todo[i:i + a.bs]
                    rows, info = [], []

                    def pre(enc, texts):
                        for b, it in enumerate(batch):
                            ids_b = enc["input_ids"][b].tolist()
                            cells, pos = positions(sc, it, ids_b, CELL_TOK)
                            ctl = pick_control(it, {k: len(v) for k, v in cells.items()})
                            info.append(ctl)
                            if key == "none":
                                continue
                            kp = {"q": cells[it["q"]], "ctl": cells[ctl], "steps": pos["steps"], "instr": pos["instruction"]}[key]
                            qp = [p for p in pos[route] if p > max(kp)]
                            T = lambda v: torch.tensor(v, dtype=torch.long, device=enc["input_ids"].device)
                            rows.append((T(qp), T(kp)))
                        if key == "none":
                            interventions.clear()
                        else:
                            interventions.set_knockout(layer, rows)

                    res, _ = sc.score_pairs([(it["image"], it["prompt"]) for it in batch], [it["key"] for it in batch],
                                            [it["opts"] for it in batch], [it["target"] for it in batch],
                                            list(range(len(batch))), pre_forward=pre)
                    assert key == "none" or interventions.CTRL.calls > 0
                    interventions.clear()
                    for it, ctl, r in zip(batch, info, res):
                        fh.write(json.dumps(dict(
                            id=f"{mode}|{cond}|{rtag}|{it['grid']}|{it['op']}|{it['q']}", cond=cond, mode=mode, key=key,
                            route=route, layer=layer, grid=it["grid"], family=it["op"], op=it["op"], q=it["q"], src=it["src"],
                            ctl=ctl, target=it["target"], orig=it["orig"], inv_answer=it["inv_answer"], pred=r["pred"],
                            correct=r["correct"], capture=r["pred"] == it["orig"],
                            inverse=it["inv_answer"] is not None and r["pred"] == it["inv_answer"],
                            option_mass=r["option_mass"])) + "\n")
                fh.flush()
                print(f"{mode} {cond} {rtag}: {len(todo)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
