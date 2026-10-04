"""P11a (PREREG amendment 21): which part of the read-out reads the original state, the code list or the question?

In P3c/P3f/P3e the "readout" route is the code list ("Color codes: purple = K, ...") plus the question, chat tail,
prefill and answer position. The code list names all nine colours, so its tokens may themselves read the grid. With
colour-word answers (no code list) the queried entry is still needed from 3/4 depth (P3c colour mode), whereas with
codes it stops mattering by half depth. P11a splits the readout into
  codelist = from "Color codes:" up to the question,
  question = from "After all the operations" to the answer position (chat tail and prefill included),
and hides one key set from one part, in all heads, at text layers >= l (code mode, the P3c items: grids 220-279,
`noncancel3`):
  split   queried entry (q) / correct entry (src) from either part, l = 0 and l = half depth;
          control cell (ctl) and the numbered swap steps from either part, l = 0; plus one unmasked pass.
  record  (exploratory) two unmasked passes over the P3e items (grids 220-279, `minimal` + `noncancel3`) that measure,
          per layer and head, the mean attention from the code-list positions and from the question positions to the
          queried, correct and control entries (nothing is changed).

Usage: python experiments/mechanism/p11_readout.py --model internvl3.5-8b --stage split [--conds ...] [--limit 8]
Writes results/<model>/p11_split.jsonl, or p11_attention_<arm>.npy + p11_items.jsonl (_smoke with --limit)."""
import argparse
import json
import os
import time

import numpy as np
import torch

from gridsim import interventions
from gridsim.grid import GridSpace
from gridsim.harness import Scorer
from gridsim.positions import build, cell_tokens, image_side, pick_control, positions

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="internvl3.5-8b")
ap.add_argument("--prefix", default="Answer: **")
ap.add_argument("--stage", choices=["split", "record"], default="split")
ap.add_argument("--grids", default="220-279")
ap.add_argument("--conds", nargs="+", default=["L_txt_labelled", "A_img_grid"])
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

lo, hi = map(int, a.grids.split("-"))
sc = Scorer(a.model, answer_prefix=a.prefix)
cfg = sc.model.config.text_config
NL, NH = cfg.num_hidden_layers, cfg.num_attention_heads
HALF = NL // 2
CELL_TOK = cell_tokens(image_side(sc))
ROUTES = ["codelist", "question"]
SETS = ["q", "src", "ctl"]
smoke = "_smoke" if a.limit else ""
fams = ("noncancel3",) if a.stage == "split" else ("minimal", "noncancel3")
items = {c: build(sc, GridSpace(3), c, range(lo, hi + 1), fams=fams) for c in a.conds}
if a.limit:
    items = {c: v[:a.limit] for c, v in items.items()}


def keys(it, cells, pos, ctl):
    return {"q": cells[it["q"]], "src": cells[it["src"]], "ctl": cells[ctl], "steps": pos["steps"]}


def batch_pass(batch, setup):
    """One forward pass over `batch`; setup(b, it, cells, pos, ctl, T) returns that row's (query, key) pair or
    (query, [key sets]) for recording. Returns the scorer results and the per-row control cells."""
    info, rows = [], []

    def pre(enc, texts):
        for b, it in enumerate(batch):
            ids_b = enc["input_ids"][b].tolist()
            cells, pos = positions(sc, it, ids_b, CELL_TOK)
            assert pos["codelist"] and pos["question"] and max(pos["codelist"]) < min(pos["question"])
            ctl = pick_control(it, {k: len(v) for k, v in cells.items()})
            T = lambda v: torch.tensor(v, dtype=torch.long, device=enc["input_ids"].device)
            info.append(ctl)
            rows.append(setup(b, it, cells, pos, ctl, T, ids_b))

    res, _ = sc.score_pairs([(it["image"], it["prompt"]) for it in batch], [it["key"] for it in batch],
                            [it["opts"] for it in batch], [it["target"] for it in batch], list(range(len(batch))),
                            pre_forward=lambda enc, texts: (pre(enc, texts), hook(rows)))
    return res, info


hook = None
t0 = time.time()
print(f"{a.model} P11 {a.stage}: {NL} layers x {NH} heads, half = {HALF}; arms {a.conds}; "
      f"{len(next(iter(items.values())))} items per arm", flush=True)

if a.stage == "split":
    out = f"results/{a.model}/p11_split{smoke}.jsonl"
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) and not a.limit else set()
    runs = ([("none", None, None)] + [(k, r, l) for k in ("q", "src") for r in ROUTES for l in (0, HALF)]
            + [(k, r, 0) for k in ("ctl", "steps") for r in ROUTES])
    with open(out, "a") as fh:
        for cond in a.conds:
            for key, route, layer in runs:
                tag = f"{key}|{route}|{layer}"
                todo = [it for it in items[cond] if f"{cond}|{tag}|{it['grid']}|{it['family']}|{it['seq']}|{it['q']}" not in done]
                for i in range(0, len(todo), a.bs):
                    batch = todo[i:i + a.bs]
                    sizes = []

                    def setup(b, it, cells, pos, ctl, T, ids_b):
                        if key == "none":
                            sizes.append((0, 0))
                            return None
                        kp = keys(it, cells, pos, ctl)[key]
                        qp = [p for p in pos[route] if p > max(kp)]
                        sizes.append((len(kp), len(qp)))
                        if a.limit and b == 0:
                            dec = lambda ps: repr(sc.tok.decode([ids_b[p] for p in ps]))
                            print(f"  smoke {cond[:5]} {tag}: key {dec(kp) if cond[0] == 'L' or key == 'steps' else str(len(kp)) + ' patch tokens'}"
                                  f" | {route}: {len(qp)} positions, first {dec(qp[:5])}, last {dec(qp[-3:])}", flush=True)
                        return T(qp), T(kp)

                    def hook(rows):
                        if key == "none":
                            interventions.clear()
                        else:
                            interventions.set_knockout(layer, rows)

                    res, info = batch_pass(batch, setup)
                    assert key == "none" or interventions.CTRL.calls > 0, "knockout hook was never called"
                    interventions.clear()
                    for it, ctl, (n_key, n_qry), r in zip(batch, info, sizes, res):
                        fh.write(json.dumps(dict(
                            id=f"{cond}|{tag}|{it['grid']}|{it['family']}|{it['seq']}|{it['q']}", cond=cond, key=key,
                            route=route, layer=layer, grid=it["grid"], family=it["family"], q=it["q"], src=it["src"],
                            ctl=ctl, n_key=n_key, n_query=n_qry, hops=it["hops"], target=it["target"], orig=it["orig"],
                            pred=r["pred"], correct=r["correct"], capture=r["pred"] == it["orig"],
                            option_mass=r["option_mass"])) + "\n")
                print(f"{cond} {tag}: {len(todo)} items, {time.time() - t0:.0f} s", flush=True)
else:   # record: attention from each part of the readout to the q / src / ctl entries, no intervention
    meta = []
    for cond in a.conds:
        att = np.zeros((len(items[cond]), NL, NH, len(ROUTES), len(SETS)), np.float16)
        for ri, route in enumerate(ROUTES):
            for i in range(0, len(items[cond]), a.bs):
                batch = items[cond][i:i + a.bs]

                def setup(b, it, cells, pos, ctl, T, ids_b):
                    kp = keys(it, cells, pos, ctl)
                    return T(pos[route]), [T(kp[s]) for s in SETS]

                def hook(rows):
                    interventions.set_record(rows)

                res, info = batch_pass(batch, setup)
                rec = torch.stack([interventions.CTRL.rec[l] for l in range(NL)], dim=1).numpy()   # (b, layers, heads, sets)
                interventions.clear()
                att[i:i + len(batch), :, :, ri, :] = rec
                if ri == 0:
                    for j, (it, ctl, r) in enumerate(zip(batch, info, res)):
                        meta.append(dict(row=i + j, cond=cond, grid=it["grid"], family=it["family"], q=it["q"],
                                         src=it["src"], ctl=ctl, target=it["target"], orig=it["orig"], pred=r["pred"],
                                         correct=r["correct"], capture=r["pred"] == it["orig"]))
            print(f"recorded {cond} {route}: {len(items[cond])} items, {time.time() - t0:.0f} s", flush=True)
        np.save(f"results/{a.model}/p11_attention_{cond}{smoke}.npy", att)
    with open(f"results/{a.model}/p11_items{smoke}.jsonl", "w") as fh:
        fh.writelines(json.dumps(m) + "\n" for m in meta)
print("DONE", flush=True)
