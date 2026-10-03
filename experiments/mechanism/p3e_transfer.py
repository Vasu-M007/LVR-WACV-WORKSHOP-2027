"""P3e-transfer (PREREG amendment 14): are the heads that read the grid shared across modalities causally?

Uses the heads that P3e selected on one arm (selection grids 220-249, ranked by attention from the readout to the
queried cell's entry) and hides the queried entry from the readout in only those heads, in the OTHER arm (evaluation
grids 250-279): text-selected heads in the image arm, image-selected heads in the text arm. Compare with the arm's own
top heads, layer-matched random heads and all heads (all in p3e_knockout.jsonl).

Usage: python experiments/mechanism/p3e_transfer.py --model internvl3.5-8b [--ks 16 64]
Writes results/<model>/p3e_transfer.jsonl."""
import argparse
import json
import os
import time

import torch

from gridsim import interventions
from gridsim.grid import GridSpace
from gridsim.harness import Scorer
from gridsim.positions import build, cell_tokens, image_side, positions

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="internvl3.5-8b")
ap.add_argument("--prefix", default="Answer: **")
ap.add_argument("--grids", default="220-279")
ap.add_argument("--sel-max", type=int, default=249)
ap.add_argument("--ks", nargs="+", type=int, default=[16, 64])
ap.add_argument("--heads-file", default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--bs", type=int, default=16)
a = ap.parse_args()

lo, hi = map(int, a.grids.split("-"))
sc = Scorer(a.model, answer_prefix=a.prefix)
CELL_TOK = cell_tokens(image_side(sc))
sel = json.load(open(a.heads_file or f"results/{a.model}/p3e_heads.json"))
out = a.out or f"results/{a.model}/p3e_transfer.jsonl"
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
other = {"L_txt_labelled": "A_img_grid", "A_img_grid": "L_txt_labelled"}
t0 = time.time()
with open(out, "a") as fh:
    for cond in ("L_txt_labelled", "A_img_grid"):
        ev = [it for it in build(sc, GridSpace(3), cond, range(lo, hi + 1)) if it["grid"] > a.sel_max]
        for k in a.ks:
            hl = sel[other[cond]][str(k)]["top"]
            by_layer = {}
            for l, h in hl:
                by_layer.setdefault(l, []).append(h)
            heads = {l: torch.tensor(v, dtype=torch.long, device="cuda") for l, v in by_layer.items()}
            todo = [it for it in ev if f"{cond}|transfer|{k}|{it['grid']}|{it['family']}|{it['seq']}|{it['q']}" not in done]
            for i in range(0, len(todo), a.bs):
                batch = todo[i:i + a.bs]

                def pre(enc, texts):
                    rows = []
                    for b, it in enumerate(batch):
                        ids_b = enc["input_ids"][b].tolist()
                        cells, pos = positions(sc, it, ids_b, CELL_TOK)
                        qp = [p for p in pos["readout"] if p > min(cells[it["q"]])]
                        dev = enc["input_ids"].device
                        rows.append((torch.tensor(qp, dtype=torch.long, device=dev),
                                     torch.tensor(cells[it["q"]], dtype=torch.long, device=dev)))
                    interventions.set_knockout(0, rows, heads=heads)

                res, _ = sc.score_pairs([(it["image"], it["prompt"]) for it in batch], [it["key"] for it in batch],
                                        [it["opts"] for it in batch], [it["target"] for it in batch],
                                        list(range(len(batch))), pre_forward=pre)
                assert interventions.CTRL.calls > 0, "knockout hook was never called"
                interventions.clear()
                for it, r in zip(batch, res):
                    fh.write(json.dumps(dict(
                        id=f"{cond}|transfer|{k}|{it['grid']}|{it['family']}|{it['seq']}|{it['q']}", cond=cond,
                        kind="transfer", k=k, heads_from=other[cond], grid=it["grid"], family=it["family"], q=it["q"],
                        target=it["target"], orig=it["orig"], pred=r["pred"], correct=r["correct"],
                        capture=r["pred"] == it["orig"])) + "\n")
            print(f"{cond} with heads from {other[cond]}, k={k}: {len(todo)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
