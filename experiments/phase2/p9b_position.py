"""P9b (PREREG amendment 17): is the effect of naming the queried cell early set by WHERE it is named (before or after
the state is in context), or by the format?

In P9 the preface is the first user text. In the text arm that is before the state; in the image arm the image comes
first in every chat template, so the preface came after the state (image) and before the steps. P9b adds the other
position in each arm, with the same two prefaces, so each arm has a 2 (position) x 2 (query_first / neutral) design:
  L arm, after the state: the preface is inserted between the state lines and the operations instruction
  A arm, before the state: the preface is placed before the image (Scorer.chat_text with a (lead, text) prompt)
Everything else is P9: the P8 swap items on grids 280-339, families minimal + noncancel3, code mode, same prefills.

Usage: python experiments/phase2/p9b_position.py --model internvl3.5-8b [--limit 8]
Writes results/<model>/p9b_position.jsonl (p9b_position_smoke.jsonl with --limit)."""
import argparse
import json
import os
import time

from gridsim.grid import GridSpace
from gridsim.harness import Scorer
from gridsim.positions import build
from gridsim.swaps import NAMES

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="internvl3.5-8b")
ap.add_argument("--prefix", default="Answer: **")
ap.add_argument("--grids", default="280-339")
ap.add_argument("--conds", nargs="+", default=["L_txt_labelled", "A_img_grid"])
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

PREFACE = {   # identical to P9
    "query_first": lambda q: f"You will be asked: after all the operations, what is the code of the color of the tile in the {NAMES[q]} cell?",
    "neutral": lambda q: "You will be asked about the code of the color of one tile after all the operations.",
}
OPS = "Apply the following operations"


def place(cond, prompt, pre):
    """The P9 position's complement: after the state lines (text arm), before the image (image arm)."""
    if cond == "A_img_grid":
        return "before", (pre + "\n", prompt)
    i = prompt.index(OPS)
    return "after", prompt[:i] + pre + "\n" + prompt[i:]


lo, hi = map(int, a.grids.split("-"))
sc = Scorer(a.model, answer_prefix=a.prefix)
S = GridSpace(3)
out = f"results/{a.model}/p9b_position{'_smoke' if a.limit else ''}.jsonl"
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) and not a.limit else set()
t0 = time.time()
with open(out, "a") as fh:
    for cond in a.conds:
        base = build(sc, S, cond, range(lo, hi + 1))
        if a.limit:
            base = base[:a.limit]
        for variant, pre in PREFACE.items():
            items = []
            for x in base:
                pos, p = place(cond, x["prompt"], pre(x["q"]))
                items.append(dict(x, prompt=p, position=pos))
            if a.limit:
                print(f"  smoke {cond[:5]} {variant}:\n" + sc.chat_text(items[0]["prompt"], items[0]["image"] is not None)
                      + " ...", flush=True)
            todo = [x for x in items if f"{cond}|{variant}|{x['grid']}|{x['family']}|{x['seq']}|{x['q']}" not in done]
            for i in range(0, len(todo), a.bs):
                batch = todo[i:i + a.bs]
                res, _ = sc.score_pairs([(x["image"], x["prompt"]) for x in batch], [x["key"] for x in batch],
                                        [x["opts"] for x in batch], [x["target"] for x in batch], list(range(len(batch))))
                for x, r in zip(batch, res):
                    fh.write(json.dumps(dict(
                        id=f"{cond}|{variant}|{x['grid']}|{x['family']}|{x['seq']}|{x['q']}", cond=cond,
                        variant=variant, position=x["position"], grid=x["grid"], family=x["family"], q=x["q"],
                        seq=str(x["seq"]), target=x["target"], orig=x["orig"], pred=r["pred"], correct=r["correct"],
                        capture=r["pred"] == x["orig"], option_mass=r["option_mass"])) + "\n")
            print(f"{cond} {variant}: {len(todo)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
