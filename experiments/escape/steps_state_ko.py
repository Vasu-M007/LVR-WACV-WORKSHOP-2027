"""Escape sprint pilot: do the swap-step tokens need to read the state? State-first items (P3c construction), code
mode; knockouts from layer `--layer`: (a) none, (b) all state tokens (labelled lines / all image tokens) hidden from the
step tokens, (c) control: the instruction sentence hidden from the step tokens, (d) all state tokens hidden from the
read-out (code list + question), for comparison. Practice grids only for the pilot."""
import argparse
import json
import os
import time

import torch

from gridsim import interventions as iv
from gridsim.grid import GridSpace
from gridsim.harness import Scorer
from gridsim.positions import build, cell_tokens, image_side, positions

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--grids", default="0-19")
ap.add_argument("--conds", nargs="+", default=["L_txt_labelled", "A_img_grid"])
ap.add_argument("--fams", nargs="+", default=["minimal", "noncancel3"])
ap.add_argument("--arms", nargs="+", default=["none", "state_from_steps", "instr_from_steps", "state_from_readout"])
ap.add_argument("--layer", type=int, default=0)
ap.add_argument("--exp", default="esc_stepsko_pilot")
ap.add_argument("--bs", type=int, default=16)
a = ap.parse_args()

sc = Scorer(a.model, answer_prefix=a.prefix)
S = GridSpace(3)
lo, hi = map(int, a.grids.split("-"))
out = f"results/{a.model}/{a.exp}.jsonl"
t0 = time.time()
with open(out, "a") as fh:
    for cond in a.conds:
        items = build(sc, S, cond, range(lo, hi + 1), fams=tuple(a.fams))
        ctok = cell_tokens(image_side(sc)) if cond == "A_img_grid" else None
        for arm in a.arms:
            for i in range(0, len(items), a.bs):
                ch = items[i:i + a.bs]
                pairs = [(it["image"], it["prompt"]) for it in ch]
                def pre(enc, texts, ch=ch, arm=arm):
                    kp = []
                    for b, it in enumerate(ch):
                        ids_b = enc["input_ids"][b].tolist()
                        cells, pos = positions(sc, it, ids_b, ctok)
                        if cond == "A_img_grid":
                            state = [j for j, t in enumerate(ids_b) if t == sc.image_pad_id]
                        else:
                            state = sorted({p for k in range(9) for p in cells[k]})
                        dev = enc["input_ids"].device
                        T = lambda x: torch.tensor(x, dtype=torch.long, device=dev)
                        if arm == "state_from_steps":
                            kp.append((T(pos["steps"]), T(state)))
                        elif arm == "instr_from_steps":
                            kp.append((T(pos["steps"]), T(pos["instruction"])))
                        elif arm == "state_from_readout":
                            kp.append((T(pos["readout"]), T(state)))
                        else:
                            kp.append((T([]), T([])))
                    if arm == "none":
                        iv.clear()
                    else:
                        iv.set_knockout(a.layer, kp)
                res, _ = sc.score_pairs(pairs, [it["key"] for it in ch], [it["opts"] for it in ch],
                                        [it["target"] for it in ch], [str(j) for j in range(len(ch))], pre_forward=pre)
                iv.clear()
                for it, r in zip(ch, res):
                    row = dict(cond=cond, arm=arm, layer=a.layer, grid=it["grid"], family=it["family"], seq=it["seq"],
                               q=it["q"], target=it["target"], orig=it["orig"], pred=r["pred"], correct=r["correct"],
                               capture=r["pred"] == it["orig"], option_mass=r["option_mass"])
                    fh.write(json.dumps(row) + "\n")
            print(f"done {cond} {arm}: {len(items)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
