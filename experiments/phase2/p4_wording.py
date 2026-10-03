"""P4 (PREREG amendment 5): is the inert-step effect (H6) specific to the NOOP wording? Re-runs the confirmatory noop3
items (grids 100-159, same sequences and queries as experiments/swaps/swap_confirm.py) with other inert-step sentences.
W0 (original, existing data): "Keep all the tiles exactly where they are."; W1 "Do nothing in this step."; W2 "Take a short pause."
Writes results/<model>/p4_wording.jsonl. Usage: python experiments/phase2/p4_wording.py --model qwen2.5-vl-32b-4bit --prefix "Answer: **" """
import argparse
import json
import os
import random
import time

from gridsim import swaps
from gridsim.grid import COLOURS, GridSpace
from gridsim.harness import Scorer
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, families, hops, prompt

WORDINGS = {"W1": "Do nothing in this step.", "W2": "Take a short pause."}
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--grids", default="100-159")
a = ap.parse_args()
lo, hi = map(int, a.grids.split("-"))
S = GridSpace(3)
sc = Scorer(a.model, answer_prefix=a.prefix)
out = f"results/{a.model}/p4_wording.jsonl"
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
t0 = time.time()
for w, text in WORDINGS.items():
    swaps.NOOP = text            # step_text() reads the module-level NOOP sentence at call time
    for cond in ("A_img_grid", "B_txt_rows"):
        batch = []
        for g in range(lo, hi + 1):
            names = grid_colours(g)
            image, state = S.make_input(cond, names, family=sc.family)
            rng = random.Random(f"swap-{g}")
            for net in rng.sample(PAIRS, 5):
                seq, fil = families(net, rng)["noop3"]      # identical rng use to swap_confirm.py
                final = apply(seq)[-1]
                for q in range(9):
                    iid = f"{w}|{cond}|{g}|{seq}|{q}"
                    if final[q] == q or iid in done:
                        continue
                    batch.append(dict(id=iid, wording=w, cond=cond, mode="colour", grid=g, family="noop3", seq=seq, q=q,
                                      target=names[final[q]], orig=names[q], hops=hops(seq, q),
                                      pos=next(i for i, p in enumerate(seq) if isinstance(p, tuple)),
                                      pair=(image, prompt(cond, seq, q, image is not None, state, fil)),
                                      key=("p4", cond, tuple(names))))
        assert all(text in b["pair"][1] for b in batch), "wording not applied"
        bs = 16 if image is not None else 32
        with open(out, "a") as fh:
            for i in range(0, len(batch), bs):
                ch = batch[i:i + bs]
                res, _ = sc.score_pairs([b["pair"] for b in ch], [b["key"] for b in ch], [{c: c for c in COLOURS}] * len(ch),
                                        [b["target"] for b in ch], [b["id"] for b in ch])
                for b, r in zip(ch, res):
                    row = {k: v for k, v in b.items() if k not in ("pair", "key")}
                    row.update(correct=r["correct"], pred=r["pred"], capture=r["pred"] == b["orig"],
                               option_mass=r["option_mass"], prefix=a.prefix)
                    fh.write(json.dumps(row) + "\n")
        print(f"done {w} {cond}: {len(batch)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
