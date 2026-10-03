"""P9 (PREREG amendment 16): does knowing the question BEFORE the swaps reduce stale answers?

The mechanism results suggest the question fetches entries of the original state and only later receives the move
information that picks the right entry; without it, the queried cell's own entry wins. If the queried cell is known
while the swap steps are read, the steps can be processed with that cell in mind. Two prefaces are added at the start
of the user message, before the state; the rest of the prompt (state, steps, codebook, question) is unchanged:
  query_first  "You will be asked: after all the operations, what is the code of the color of the tile in the
                <cell> cell?"
  neutral      "You will be asked about the code of the color of one tile after all the operations."
               (similar length, no cell named: controls for the added text)
The unprefaced items are P8's swap families on the same grids (280-339), scored with the same prefill.
Code mode, families minimal + noncancel3, arms L and A.

Usage: python experiments/phase2/p9_query_first.py --model internvl3.5-8b [--limit 8]
Writes results/<model>/p9_query_first.jsonl (p9_query_first_smoke.jsonl with --limit)."""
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

PREFACE = {
    "query_first": lambda q: f"You will be asked: after all the operations, what is the code of the color of the tile in the {NAMES[q]} cell?",
    "neutral": lambda q: "You will be asked about the code of the color of one tile after all the operations.",
}
lo, hi = map(int, a.grids.split("-"))
sc = Scorer(a.model, answer_prefix=a.prefix)
S = GridSpace(3)
out = f"results/{a.model}/p9_query_first{'_smoke' if a.limit else ''}.jsonl"
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) and not a.limit else set()
t0 = time.time()
with open(out, "a") as fh:
    for cond in a.conds:
        base = build(sc, S, cond, range(lo, hi + 1))
        if a.limit:
            base = base[:a.limit]
        for variant, pre in PREFACE.items():
            items = [dict(x, prompt=pre(x["q"]) + "\n" + x["prompt"]) for x in base]
            if a.limit:
                print(f"  smoke {cond[:5]} {variant}:\n" + items[0]["prompt"][:400] + " ...", flush=True)
            todo = [x for x in items if f"{cond}|{variant}|{x['grid']}|{x['family']}|{x['seq']}|{x['q']}" not in done]
            for i in range(0, len(todo), a.bs):
                batch = todo[i:i + a.bs]
                res, _ = sc.score_pairs([(x["image"], x["prompt"]) for x in batch], [x["key"] for x in batch],
                                        [x["opts"] for x in batch], [x["target"] for x in batch], list(range(len(batch))))
                for x, r in zip(batch, res):
                    fh.write(json.dumps(dict(
                        id=f"{cond}|{variant}|{x['grid']}|{x['family']}|{x['seq']}|{x['q']}", cond=cond,
                        variant=variant, grid=x["grid"], family=x["family"], q=x["q"], seq=str(x["seq"]),
                        target=x["target"], orig=x["orig"], pred=r["pred"], correct=r["correct"],
                        capture=r["pred"] == x["orig"], option_mass=r["option_mass"])) + "\n")
            print(f"{cond} {variant}: {len(todo)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
