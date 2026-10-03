"""P3e (PREREG amendment 13): which attention heads read the grid at question time, do the same heads read text lines
and image patches, and does where they look predict a correct versus a stale answer?

P3c showed that the question reads BOTH the correct colour (the source cell's entry) and the stale colour (the queried
cell's own entry) from the ORIGINAL state, in the same layers. If one lookup with two candidate addresses does this,
specific heads at the readout positions should attend to these entries, and their balance (source vs queried) should
predict the answer item by item. Code mode, fresh grids 220-279 (same items as P3c), arms L and A.

Phase 1 (all items, unmasked): per item, layer and head, the mean attention from the readout positions (codebook,
  question, chat tail, prefill, answer) to five key sets: the queried cell q, the source cell src, a control cell,
  the whole state (9 cells), the swap steps. Measured inside the attention call; nothing is changed.
Phase 2 (selection grids 220-249): per arm, rank heads by mean attention to q; keep the top k, and a random set of
  k heads matched layer by layer (seeded).
Phase 3 (evaluation grids 250-279): hide q's entry from the readout positions in only the top-k heads, only the
  matched random heads, or all heads (from layer 0).

Usage: python experiments/mechanism/p3e_heads.py --model internvl3.5-8b [--limit 16]
Writes results/<model>/p3e_attention_<arm>.npy, p3e_items.jsonl, p3e_heads.json, p3e_knockout.jsonl."""
import argparse
import json
import os
import random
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
ap.add_argument("--grids", default="220-279")
ap.add_argument("--sel-max", type=int, default=249, help="grids <= this select heads; the rest evaluate")
ap.add_argument("--ks", nargs="+", type=int, default=[4, 16, 64])
ap.add_argument("--conds", nargs="+", default=["L_txt_labelled", "A_img_grid"])
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--limit", type=int, default=0, help="smoke test: items per arm")
a = ap.parse_args()

lo, hi = map(int, a.grids.split("-"))
sc = Scorer(a.model, answer_prefix=a.prefix)
cfg = sc.model.config.text_config
NL, NH = cfg.num_hidden_layers, cfg.num_attention_heads
CELL_TOK = cell_tokens(image_side(sc))
SETS = ["q", "src", "ctl", "state", "steps"]
tag = "_smoke" if a.limit else ""
out_dir = f"results/{a.model}"
items = {c: build(sc, GridSpace(3), c, range(lo, hi + 1)) for c in a.conds}
if a.limit:
    items = {c: v[:a.limit // 2] + [x for x in v if x["grid"] > a.sel_max][:a.limit - a.limit // 2] for c, v in items.items()}
print(f"{a.model}: {NL} layers x {NH} heads; arms {a.conds}; {len(next(iter(items.values())))} items per arm", flush=True)


def run(batch, mode, heads=None):
    """mode "record": measure attention; mode "ko": hide q's entry from the readout (in `heads`, or all heads)."""
    info = []

    def pre(enc, texts):
        rows = []
        for b, it in enumerate(batch):
            ids_b = enc["input_ids"][b].tolist()
            cells, pos = positions(sc, it, ids_b, CELL_TOK)
            ctl = pick_control(it, {k: len(v) for k, v in cells.items()})
            dev = enc["input_ids"].device
            T = lambda v: torch.tensor(v, dtype=torch.long, device=dev)
            info.append(ctl)
            if mode == "record":
                state = sorted(p for v in cells.values() for p in v)
                rows.append((T(pos["readout"]), [T(cells[it["q"]]), T(cells[it["src"]]), T(cells[ctl]), T(state),
                                                 T(pos["steps"])]))
            else:
                qp = [p for p in pos["readout"] if p > min(cells[it["q"]])]
                rows.append((T(qp), T(cells[it["q"]])))
        if mode == "record":
            interventions.set_record(rows)
        else:
            interventions.set_knockout(0, rows, heads=heads)

    res, _ = sc.score_pairs([(it["image"], it["prompt"]) for it in batch], [it["key"] for it in batch],
                            [it["opts"] for it in batch], [it["target"] for it in batch], list(range(len(batch))),
                            pre_forward=pre)
    rec = None
    if mode == "record":
        rec = torch.stack([interventions.CTRL.rec[l] for l in range(NL)], dim=1).numpy()   # (b, layers, heads, sets)
    else:
        assert interventions.CTRL.calls > 0, "knockout hook was never called"
    interventions.clear()
    return res, info, rec


t0 = time.time()
meta = []
for cond in a.conds:
    att = np.zeros((len(items[cond]), NL, NH, len(SETS)), np.float16)
    for i in range(0, len(items[cond]), a.bs):
        batch = items[cond][i:i + a.bs]
        res, info, rec = run(batch, "record")
        att[i:i + len(batch)] = rec
        for j, (it, ctl, r) in enumerate(zip(batch, info, res)):
            meta.append(dict(row=i + j, cond=cond, grid=it["grid"], family=it["family"], q=it["q"], src=it["src"],
                             ctl=ctl, hops=it["hops"], target=it["target"], orig=it["orig"], pred=r["pred"],
                             correct=r["correct"], capture=r["pred"] == it["orig"], split="sel" if it["grid"] <= a.sel_max else "eval",
                             scores={c: round(v, 4) for c, v in r["scores"].items()}))
    np.save(f"{out_dir}/p3e_attention_{cond}{tag}.npy", att)
    print(f"recorded {cond}: {len(items[cond])} items, {time.time() - t0:.0f} s", flush=True)
with open(f"{out_dir}/p3e_items{tag}.jsonl", "w") as fh:
    fh.writelines(json.dumps(m) + "\n" for m in meta)

# Phase 2: head selection on the selection grids (attention from the readout to the queried cell's entry)
sel = {}
for cond in a.conds:
    att = np.load(f"{out_dir}/p3e_attention_{cond}{tag}.npy").astype(np.float32)
    rows = [m["row"] for m in meta if m["cond"] == cond and m["split"] == "sel"]
    score = att[rows, :, :, SETS.index("q")].mean(0)                      # (layers, heads)
    order = np.argsort(-score, axis=None)
    sel[cond] = {}
    for k in a.ks:
        top = [divmod(int(x), NH) for x in order[:k]]
        rng = random.Random(f"rand-{cond}-{k}")
        rand = []
        for l, h in top:   # a random head from the same layer, not already chosen
            choices = [x for x in range(NH) if (l, x) not in top and (l, x) not in rand]
            rand.append((l, rng.choice(choices)))
        sel[cond][str(k)] = {"top": top, "rand": rand}
json.dump(sel, open(f"{out_dir}/p3e_heads{tag}.json", "w"))

# Phase 3: head-specific knockout on the evaluation grids
done = set()
kout = f"{out_dir}/p3e_knockout{tag}.jsonl"
if os.path.exists(kout) and not a.limit:
    done = {json.loads(l)["id"] for l in open(kout)}
with open(kout, "a") as fh:
    for cond in a.conds:
        ev = [it for it in items[cond] if it["grid"] > a.sel_max]
        passes = [("all", None, None)] + [(kind, k, sel[cond][str(k)][kind]) for k in a.ks for kind in ("top", "rand")]
        for kind, k, hl in passes:
            heads = None
            if hl is not None:
                by_layer = {}
                for l, h in hl:
                    by_layer.setdefault(l, []).append(h)
                heads = {l: torch.tensor(v, dtype=torch.long, device="cuda") for l, v in by_layer.items()}
            todo = [it for it in ev if f"{cond}|{kind}|{k}|{it['grid']}|{it['family']}|{it['seq']}|{it['q']}" not in done]
            for i in range(0, len(todo), a.bs):
                batch = todo[i:i + a.bs]
                res, info, _ = run(batch, "ko", heads)
                for it, ctl, r in zip(batch, info, res):
                    fh.write(json.dumps(dict(
                        id=f"{cond}|{kind}|{k}|{it['grid']}|{it['family']}|{it['seq']}|{it['q']}", cond=cond, kind=kind,
                        k=k, grid=it["grid"], family=it["family"], q=it["q"], src=it["src"], target=it["target"],
                        orig=it["orig"], pred=r["pred"], correct=r["correct"], capture=r["pred"] == it["orig"])) + "\n")
            print(f"{cond} knockout {kind} k={k}: {len(todo)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
