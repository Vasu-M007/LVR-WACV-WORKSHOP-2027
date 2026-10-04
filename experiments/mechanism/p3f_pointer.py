"""P3f (PREREG amendment 13): where does the question get the swap information, and what does the lookup do without it?

The readout positions (codebook, question, chat tail, prefill, answer) are hidden from ALL numbered swap-step tokens
(or, as a control, from the instruction sentence "Apply the following operations ... keep their color.") at text
layers >= l, l at fractions 0, 1/4, 1/2, 3/4 of depth. Code mode, fresh grids 220-279 (the P3c items), families
minimal + noncancel3. If the stale answer is the lookup landing on the queried cell when the move information is
missing, hiding the steps should push answers to the queried cell's original colour; the layer at which hiding the
steps stops mattering dates the arrival of the move information at the question.

Amendment 21 (P11b) adds --mode colour (answer with the colour word; no code list, so the readout is the question,
chat tail, prefill and answer position), on the same items.

Usage: python experiments/mechanism/p3f_pointer.py --model internvl3.5-8b [--mode colour] [--conds L_txt_labelled A_img_grid] [--limit 8]
Writes results/<model>/p3f_pointer[_colour].jsonl (..._smoke.jsonl with --limit)."""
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
ap.add_argument("--fracs", nargs="+", type=float, default=[0, 0.25, 0.5, 0.75])
ap.add_argument("--conds", nargs="+", default=["L_txt_labelled", "A_img_grid"])
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--mode", choices=["code", "colour"], default="code")
a = ap.parse_args()

lo, hi = map(int, a.grids.split("-"))
sc = Scorer(a.model, answer_prefix=a.prefix)
NL = sc.model.config.text_config.num_hidden_layers
LAYERS = sorted({int(round(f * NL)) for f in a.fracs})
CELL_TOK = cell_tokens(image_side(sc))
out = f"results/{a.model}/p3f_pointer{'_colour' if a.mode == 'colour' else ''}{'_smoke' if a.limit else ''}.jsonl"
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) and not a.limit else set()
items = {c: build(sc, GridSpace(3), c, range(lo, hi + 1), mode=a.mode) for c in a.conds}
if a.limit:
    items = {c: v[:a.limit] for c, v in items.items()}
runs = [("none", None)] + [(k, l) for l in LAYERS for k in ("steps", "instruction")]
print(f"{a.model}: layers {LAYERS}; arms {a.conds}; {len(next(iter(items.values())))} items per arm", flush=True)
t0 = time.time()
with open(out, "a") as fh:
    for cond in a.conds:
        for keyset, layer in runs:
            tag = f"{keyset}|{layer}"
            todo = [it for it in items[cond] if f"{cond}|{tag}|{it['grid']}|{it['family']}|{it['seq']}|{it['q']}" not in done]
            for i in range(0, len(todo), a.bs):
                batch = todo[i:i + a.bs]
                sizes = []

                def pre(enc, texts):
                    rows = []
                    for b, it in enumerate(batch):
                        ids_b = enc["input_ids"][b].tolist()
                        cells, pos = positions(sc, it, ids_b, CELL_TOK)
                        dev = enc["input_ids"].device
                        if keyset == "none":
                            sizes.append(0)
                            continue
                        key = pos[keyset]
                        qry = [p for p in pos["readout"] if p > max(key)]
                        sizes.append(len(key))
                        rows.append((torch.tensor(qry, dtype=torch.long, device=dev), torch.tensor(key, dtype=torch.long, device=dev)))
                        if a.limit and b == 0:
                            print(f"  smoke {cond[:5]} {tag}: key {sc.tok.decode([ids_b[p] for p in key])[:70]!r} ({len(key)} tokens) "
                                  f"| {len(qry)} readout positions", flush=True)
                    if keyset == "none":
                        interventions.clear()
                    else:
                        interventions.set_knockout(layer, rows)

                res, _ = sc.score_pairs([(it["image"], it["prompt"]) for it in batch], [it["key"] for it in batch],
                                        [it["opts"] for it in batch], [it["target"] for it in batch], list(range(len(batch))),
                                        pre_forward=pre)
                assert keyset == "none" or interventions.CTRL.calls > 0, "knockout hook was never called"
                interventions.clear()
                for it, n_key, r in zip(batch, sizes, res):
                    fh.write(json.dumps(dict(
                        id=f"{cond}|{tag}|{it['grid']}|{it['family']}|{it['seq']}|{it['q']}", cond=cond, keyset=keyset,
                        layer=layer, grid=it["grid"], family=it["family"], q=it["q"], src=it["src"], n_key=n_key,
                        target=it["target"], orig=it["orig"], pred=r["pred"], correct=r["correct"],
                        capture=r["pred"] == it["orig"])) + "\n")
            print(f"{cond} {tag}: {len(todo)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
