"""P14 (novelty sprint): can the model name the source cell (where) when it cannot report the content (what)?

Same items (grid, operations, queried cell) under seven tasks, all forced choice over nine one-letter codes:
  payload    state, operations, colour-code list, question about the colour (the usual task; interface A)
  coord      state, operations, cell-code list, question: which cell did the tile now in the queried cell start in?
  hint       payload + one sentence naming the correct source cell
  wronghint  payload + the same sentence naming another cell (neither the source nor the queried cell)
  qfirst     payload with the question before the code list (interface B)
  cbfirst    payload with the code list before the operations (interface D)
  colour     payload answered with a colour word, no code list (interface C)
  readback   no operations; the colour code of the source cell itself (baseline for the hint)
  hint_koq / hint_koctl / hint_kosrc   hint, with the queried cell's entry / a control cell's entry / the source cell's
             entry hidden from the read-out (code list, question and answer positions) from layer 0
Families: one swap, three swaps with the same net swap, one global operation (gridsim.transforms.OPS). Rows record the
correct answer, the identity answer (the queried cell itself: stale for colours), the inverse-direction answer, the
partial answers (states after a prefix of the operations) and, for wronghint, the hinted cell.

Usage: python experiments/phase2/p14_compose.py --model internvl3.5-8b --prefix "Answer: **" --grids 520-579
          [--tasks payload coord ...] [--conds L_txt_labelled A_img_grid] [--limit N]
Writes results/<model>/p14_compose.jsonl (_pilot for grids >= 900, _smoke with --limit)."""
import argparse
import json
import os
import random
import time

import torch

from gridsim import interventions
from gridsim.grid import COLOURS, CODE_POOL, GridSpace, make_codebook
from gridsim.harness import Scorer
from gridsim.items import grid_colours
from gridsim.positions import cell_tokens, image_side, pick_control, positions
from gridsim.swaps import NAMES, PAIRS, apply, head, noncancel, step_text
from gridsim.transforms import OPS

TASKS = ["payload", "coord", "hint", "wronghint", "qfirst", "cbfirst", "colour", "readback", "hint_koq", "hint_koctl",
         "hint_kosrc"]
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="internvl3.5-8b")
ap.add_argument("--prefix", default="Answer: **")
ap.add_argument("--grids", default="520-579")
ap.add_argument("--tasks", nargs="+", default=TASKS)
ap.add_argument("--conds", nargs="+", default=["L_txt_labelled", "A_img_grid"])
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

lo, hi = map(int, a.grids.split("-"))
sc = Scorer(a.model, answer_prefix=a.prefix)
SPACE = GridSpace(3)
CELL_TOK = cell_tokens(image_side(sc))
tag = "_smoke" if a.limit else ("_pilot" if lo >= 900 else "")
out_path = f"results/{a.model}/p14_compose{tag}.jsonl"
INTRO = "Apply the following operations to the grid, in order. Each operation moves whole tiles; tiles keep their color."
ANS = "Answer with one letter."


def base_items(g):
    """24 (family, seq, q) per grid: 2 random net swaps x both swapped cells x {1 swap, 3 swaps}; 8 global operations x 2
    changed cells."""
    rng = random.Random(f"p14-{g}")
    out = []
    for net in rng.sample(PAIRS, 2):
        s3 = noncancel(net, 3, rng)
        for q in net:
            out += [("swap1", [net], q), ("swap3", s3, q)]
    for op in OPS:
        perm = OPS[op][1]
        for q in sorted(rng.sample([c for c in range(9) if perm[c] != c], 2)):
            out.append(("global", [op], q))
    return out


def build(task, cond, g):
    names = grid_colours(g)
    image, text = SPACE.make_input(cond, names, family=sc.family)
    cb, order = make_codebook(random.Random(f"code-{g}"))
    crng = random.Random(f"cellcode-{g}")
    ccodes = crng.sample(CODE_POOL, 9)
    corder = list(range(9))
    crng.shuffle(corder)
    hrng = random.Random(f"p14hint-{g}")
    items = []
    for fam, seq, q in base_items(g):
        traj = apply(seq)
        st = traj[-1]
        src, inv = st[q], st.index(q)
        partial = sorted({t[q] for t in traj[1:-1]} - {src, q})
        wrong = hrng.choice([c for c in range(9) if c not in (src, q)])
        h = head(cond, image is not None, text)
        steps = "\n".join(f"{i + 1}. {step_text(p)}" for i, p in enumerate(seq))
        where = f"the tile in the {NAMES[q]} cell"
        colour_list = "Color codes: " + ", ".join(f"{c} = {cb[c]}" for c in order) + "."
        qcol = f"After all the operations, what is the code of the color of {where}?"
        if task == "coord":
            cl = "Cell codes: " + ", ".join(f"{NAMES[c]} = {ccodes[c]}" for c in corder) + "."
            parts = h + [INTRO, steps, cl, f"After all the operations, which cell did the tile that is now in the {NAMES[q]} "
                                              f"cell start in?", ANS]
            opts = {ccodes[c]: c for c in range(9)}
            truth = dict(target=src, ident=q, inv=inv, partial=partial, hinted=None)
        else:
            if task == "readback":
                parts = h + [colour_list, f"What is the code of the color of the tile in the {NAMES[src]} cell?", ANS]
                opts = {cb[c]: c for c in COLOURS}
            elif task == "colour":
                parts = h + [INTRO, steps, f"After all the operations, what color is {where}? Answer with one word."]
                opts = {c: c for c in COLOURS}
            else:
                note = []
                if task.startswith("hint") or task == "wronghint":
                    y = wrong if task == "wronghint" else src
                    note = [f"Note: after all the operations, the tile in the {NAMES[q]} cell is the tile that started in "
                            f"the {NAMES[y]} cell."]
                if task == "qfirst":
                    parts = h + [INTRO, steps, qcol, colour_list, ANS]
                elif task == "cbfirst":
                    parts = h + [colour_list, INTRO, steps, qcol, ANS]
                else:
                    parts = h + [INTRO, steps] + note + [colour_list, qcol, ANS]
                opts = {cb[c]: c for c in COLOURS}
            truth = dict(target=names[src], ident=names[q], inv=names[inv], partial=[names[c] for c in partial],
                         hinted=names[wrong] if task == "wronghint" else None)
        moved = {c for c in range(9) if st[c] != c} | {c for t in traj for c in range(9) if t[c] != c}
        items.append(dict(names=names, untouched=[k for k in range(9) if k not in moved and k != q] or
                          [k for k in range(9) if k not in (q, src)],
                          task=task, cond=cond, fam=fam, grid=g, seq=[list(p) if isinstance(p, tuple) else p for p in seq],
                          q=q, src=src, inv_cell=inv, wrong_cell=wrong if task == "wronghint" else None,
                          image=image, prompt="\n".join(parts), key=("pos", cond, tuple(names)), opts=opts, **truth))
    return items


done = set()
if os.path.exists(out_path) and not a.limit:
    done = {json.loads(l)["id"] for l in open(out_path)}
t0 = time.time()
print(f"{a.model} P14: tasks {a.tasks}; grids {lo}-{hi}; arms {a.conds}", flush=True)
with open(out_path, "a") as fh:
    for cond in a.conds:
        for task in a.tasks:
            items = [it for g in range(lo, hi + 1) for it in build(task, cond, g)]
            for it in items:
                it["id"] = f"{task}|{cond}|{it['fam']}|{it['grid']}|{json.dumps(it['seq'])}|{it['q']}"
            items = [it for it in items if it["id"] not in done]
            if a.limit:
                items = items[:a.limit]
            for i in range(0, len(items), a.bs):
                batch = items[i:i + a.bs]
                ctls, rows = [], []

                def pre(enc, texts):
                    for b, it in enumerate(batch):
                        cells, pos = positions(sc, it, enc["input_ids"][b].tolist(), CELL_TOK)
                        ctl = pick_control(it, {k: len(v) for k, v in cells.items()})
                        ctls.append(ctl)
                        kp = cells[{"hint_koq": it["q"], "hint_koctl": ctl, "hint_kosrc": it["src"]}[task]]
                        qp = [p for p in pos["readout"] if p > max(kp)]
                        T = lambda v: torch.tensor(v, dtype=torch.long, device=enc["input_ids"].device)
                        rows.append((T(qp), T(kp)))
                    interventions.set_knockout(0, rows)

                ko = task in ("hint_koq", "hint_koctl", "hint_kosrc")
                res, _ = sc.score_pairs([(it["image"], it["prompt"]) for it in batch], [it["key"] for it in batch],
                                        [it["opts"] for it in batch], [it["target"] for it in batch], list(range(len(batch))),
                                        **({"pre_forward": pre} if ko else {}))
                if ko:
                    assert interventions.CTRL.calls > 0
                interventions.clear()
                for it, r in zip(batch, res):
                    p = r["pred"]
                    fh.write(json.dumps(dict(
                        id=it["id"], task=task, cond=cond, fam=it["fam"], grid=it["grid"], seq=it["seq"], q=it["q"],
                        src=it["src"], inv_cell=it["inv_cell"], wrong_cell=it["wrong_cell"], pred=p, correct=r["correct"],
                        ident=p == it["ident"], inverse=(it["inv"] != it["target"]) and p == it["inv"],
                        partial=p in it["partial"], follows_hint=it["hinted"] is not None and p == it["hinted"],
                        option_mass=r["option_mass"])) + "\n")
                fh.flush()
            print(f"{cond} {task}: {len(items)} items, {time.time() - t0:.0f} s", flush=True)
            if a.limit and task == a.tasks[0]:
                print(items[0]["prompt"] if items else "", flush=True)
print("DONE", flush=True)
