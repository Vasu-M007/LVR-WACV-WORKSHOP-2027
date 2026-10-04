"""P9c (PREREG amendment 21): does a preface that names the queried cell after the state raise stale answers because it
reads the queried cell's original entry early?

P9/P9b: naming the queried cell after the state (and before the swap steps) raised stale answers in the 7B's image arm
(+0.285), InternVL's image arm (+0.082) and Gemma's text arm (+0.063), relative to a neutral preface. P9c uses the same
items, prefaces, placement and prefills (text arm: the preface between the state lines and the operations instruction,
as in P9b; image arm: the preface as the first text after the image, as in P9) and hides, in all heads from text layer 0,
one cell's entry from the preface tokens only:
  none  no knockout (replicates the P9/P9b cell)
  q     the queried cell's entry (its labelled line, or its image-patch tokens)
  ctl   an untouched control cell's entry (P3c's choice rule)
for both prefaces (query_first, neutral). Code mode, grids 280-339, `noncancel3`.

Usage: python experiments/phase2/p9c_anchor.py --model qwen2.5-vl-7b --prefix "Answer:" --conds A_img_grid [--limit 8]
Writes results/<model>/p9c_anchor.jsonl (p9c_anchor_smoke.jsonl with --limit)."""
import argparse
import json
import os
import time

import torch

from gridsim import interventions
from gridsim.grid import GridSpace
from gridsim.harness import Scorer
from gridsim.positions import build, cell_tokens, image_side, pick_control, positions
from gridsim.swaps import NAMES

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen2.5-vl-7b")
ap.add_argument("--prefix", default="Answer: **")
ap.add_argument("--grids", default="280-339")
ap.add_argument("--conds", nargs="+", default=["A_img_grid"])
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

PREFACE = {   # identical to P9 / P9b
    "query_first": lambda q: f"You will be asked: after all the operations, what is the code of the color of the tile in the {NAMES[q]} cell?",
    "neutral": lambda q: "You will be asked about the code of the color of one tile after all the operations.",
}
OPS = "Apply the following operations"


def place(cond, prompt, pre):
    """After the state, before the steps: text arm as in P9b; image arm as in P9 (the image precedes all text)."""
    if cond == "A_img_grid":
        return pre + "\n" + prompt
    i = prompt.index(OPS)
    return prompt[:i] + pre + "\n" + prompt[i:]


lo, hi = map(int, a.grids.split("-"))
sc = Scorer(a.model, answer_prefix=a.prefix)
CELL_TOK = cell_tokens(image_side(sc))
out = f"results/{a.model}/p9c_anchor{'_smoke' if a.limit else ''}.jsonl"
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) and not a.limit else set()


def preface_positions(it, ids_b):
    """Token positions of the preface sentence in the padded batch row (same right-alignment as positions())."""
    chat = sc.chat_text(it["prompt"], it["image"] is not None)
    tail = chat[chat.index(it["prompt"]):]
    enc = sc.tok(tail, add_special_tokens=False, return_offsets_mapping=True)
    tids, offs = enc["input_ids"], enc["offset_mapping"]
    base = len(ids_b) - len(tids)
    assert ids_b[base:] == tids, "prompt tokens do not match the end of the batch row"
    s = it["prompt"].index(it["pre"])
    e = s + len(it["pre"])
    return [base + i for i, (x, y) in enumerate(offs) if x < e and y > s and y > x]


t0 = time.time()
with open(out, "a") as fh:
    for cond in a.conds:
        base_items = build(sc, GridSpace(3), cond, range(lo, hi + 1), fams=("noncancel3",))
        if a.limit:
            base_items = base_items[:a.limit]
        for variant, pre in PREFACE.items():
            items = [dict(x, prompt=place(cond, x["prompt"], pre(x["q"])), pre=pre(x["q"])) for x in base_items]
            for key in ("none", "q", "ctl"):
                tag = f"{variant}|{key}"
                todo = [x for x in items if f"{cond}|{tag}|{x['grid']}|{x['family']}|{x['seq']}|{x['q']}" not in done]
                for i in range(0, len(todo), a.bs):
                    batch = todo[i:i + a.bs]
                    info = []

                    def pre_fwd(enc, texts):
                        rows = []
                        for b, it in enumerate(batch):
                            ids_b = enc["input_ids"][b].tolist()
                            cells, pos = positions(sc, it, ids_b, CELL_TOK)
                            ctl = pick_control(it, {k: len(v) for k, v in cells.items()})
                            pf = preface_positions(it, ids_b)
                            kp = {"none": [], "q": cells[it["q"]], "ctl": cells[ctl]}[key]
                            assert pf and (not kp or min(pf) > max(kp)) and max(pf) < min(pos["steps"])
                            info.append((ctl, len(kp), len(pf)))
                            dev = enc["input_ids"].device
                            rows.append((torch.tensor(pf, dtype=torch.long, device=dev), torch.tensor(kp, dtype=torch.long, device=dev)))
                            if a.limit and b == 0 and key != "none":
                                dec = lambda ps: repr(sc.tok.decode([ids_b[p] for p in ps]))
                                print(f"  smoke {cond[:5]} {tag}: key {dec(kp) if cond[0] == 'L' else str(len(kp)) + ' patch tokens'}"
                                      f" | preface {len(pf)} tokens {dec(pf)}", flush=True)
                        if key == "none":
                            interventions.clear()
                        else:
                            interventions.set_knockout(0, rows)

                    res, _ = sc.score_pairs([(x["image"], x["prompt"]) for x in batch], [x["key"] for x in batch],
                                            [x["opts"] for x in batch], [x["target"] for x in batch], list(range(len(batch))),
                                            pre_forward=pre_fwd)
                    assert key == "none" or interventions.CTRL.calls > 0, "knockout hook was never called"
                    interventions.clear()
                    for x, (ctl, n_key, n_pre), r in zip(batch, info, res):
                        fh.write(json.dumps(dict(
                            id=f"{cond}|{tag}|{x['grid']}|{x['family']}|{x['seq']}|{x['q']}", cond=cond, variant=variant,
                            key=key, grid=x["grid"], family=x["family"], q=x["q"], seq=str(x["seq"]), ctl=ctl,
                            n_key=n_key, n_pre=n_pre, target=x["target"], orig=x["orig"], pred=r["pred"],
                            correct=r["correct"], capture=r["pred"] == x["orig"], option_mass=r["option_mass"])) + "\n")
                print(f"{cond} {tag}: {len(todo)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
