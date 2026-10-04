"""P10: the swap task with natural photos of objects in the tiles (gridsim/objects.py).

--stage behaviour   readback (all 9 cells), minimal, noncancel3; arms A (photo grid) and L (labelled object names).
--stage knockout    the readout positions (codebook, question, chat tail, prefill, answer) are hidden from a key set,
                    in all heads from text layer l >= 0 or l >= half depth, or in 64 chosen heads from layer 0:
                    tiles (P3c): source = the queried cell (ORIGINAL object), target = the cell whose tile ends at the
                      queried cell (correct object), control = an untouched cell;
                    steps (P3f): all numbered swap-step tokens; instruction = the operations instruction (control);
                    heads (P3e): the queried tile, in the top-64 heads selected on the COLOUR grids (p3e_heads.json,
                      image arm "img64" and text arm "txt64") or the image arm's layer-matched random heads ("rand64").
                    Image arm: all 13 runs; text arm: none + tiles and steps at layer 0. minimal + noncancel3.
Code mode only (object names are multi-token). --tag separates the practice-grid pilot from the registered run.

Usage: python experiments/phase2/p10_objects.py --model internvl3.5-8b --stage behaviour --grids 900-919 --tag pilot
Writes results/<model>/p10_<stage>[_<tag>].jsonl (_smoke with --limit)."""
import argparse
import json
import os
import time

import torch

from gridsim import interventions
from gridsim.harness import Scorer
from gridsim.objects import build
from gridsim.positions import cell_tokens, image_side, pick_control, positions

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="internvl3.5-8b")
ap.add_argument("--prefix", default="Answer: **")
ap.add_argument("--stage", choices=["behaviour", "knockout"], default="behaviour")
ap.add_argument("--grids", default="400-459")
ap.add_argument("--tag", default="")
ap.add_argument("--conds", nargs="+", default=["L_txt_labelled", "A_img_grid"])
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--hk", type=int, default=64, help="head-set size for the head runs (64 registered; 256 exploratory)")
a = ap.parse_args()

lo, hi = map(int, a.grids.split("-"))
sc = Scorer(a.model, answer_prefix=a.prefix)
name = f"p10_{a.stage}" + (f"_{a.tag}" if a.tag else "") + ("_smoke" if a.limit else "")
out = f"results/{a.model}/{name}.jsonl"
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) and not a.limit else set()
items = {c: build(sc, c, range(lo, hi + 1), readback=a.stage == "behaviour") for c in a.conds}
if a.limit:
    items = {c: v[:a.limit] + [x for x in v if x["family"] == "noncancel3"][:a.limit] for c, v in items.items()}
CELL_TOK = cell_tokens(image_side(sc)) if a.stage == "knockout" else None
HALF = sc.model.config.text_config.num_hidden_layers // 2


HEADS = {}
if a.stage == "knockout" and os.path.exists(f"results/{a.model}/p3e_heads.json"):
    sel = json.load(open(f"results/{a.model}/p3e_heads.json"))
    for name, (arm, kind) in {f"img{a.hk}": ("A_img_grid", "top"), f"rand{a.hk}": ("A_img_grid", "rand"),
                              f"txt{a.hk}": ("L_txt_labelled", "top")}.items():
        by_layer = {}
        for l, h in sel[arm][str(a.hk)][kind]:
            by_layer.setdefault(l, []).append(h)
        HEADS[name] = {l: torch.tensor(v, dtype=torch.long, device="cuda") for l, v in by_layer.items()}


def runs_for(cond):
    if a.stage == "behaviour":
        return [("none", None)]
    base = [("none", None), ("source", 0), ("target", 0), ("control", 0), ("steps", 0), ("instruction", 0)]
    if cond == "L_txt_labelled":
        return base
    return base + [("source", HALF), ("target", HALF), ("steps", HALF), ("instruction", HALF)] + \
        [(h, 0) for h in (f"img{a.hk}", f"rand{a.hk}", f"txt{a.hk}") if h in HEADS]   # head runs need colour-grid head lists (P3e)



print(f"{a.model} {a.stage}: grids {a.grids}; " + ", ".join(f"{c} {len(v)} items" for c, v in items.items()), flush=True)
t0 = time.time()
with open(out, "a") as fh:
    for cond in a.conds:
        for cell_name, layer in runs_for(cond):
            tag = f"{cell_name}|{layer}"
            todo = [it for it in items[cond] if f"{cond}|{tag}|{it['grid']}|{it['family']}|{it['seq']}|{it['q']}" not in done]
            for i in range(0, len(todo), a.bs):
                ch = todo[i:i + a.bs]
                info = []

                def pre(enc, texts):
                    pairs = []
                    for b, it in enumerate(ch):
                        ids_b = enc["input_ids"][b].tolist()
                        cells, pos = positions(sc, it, ids_b, CELL_TOK)
                        ctl = pick_control(it, {k: len(v) for k, v in cells.items()})
                        dev = enc["input_ids"].device
                        if cell_name == "none":
                            info.append((ctl, 0))
                            continue
                        if cell_name in ("steps", "instruction"):
                            key = pos[cell_name]
                        else:   # a tile; the head runs hide the queried tile
                            key = cells[{"source": it["q"], "target": it["src"], "control": ctl}.get(cell_name, it["q"])]
                        qry = [p for p in pos["readout"] if p > max(key)]
                        info.append((ctl, len(key)))
                        pairs.append((torch.tensor(qry, dtype=torch.long, device=dev), torch.tensor(key, dtype=torch.long, device=dev)))
                        if a.limit and b == 0:
                            dec = lambda ps: repr(sc.tok.decode([ids_b[p] for p in ps]))
                            print(f"  smoke {cond[:5]} {tag}: key {dec(key) if cond[0] == 'L' or cell_name in ('steps', 'instruction') else str(len(key)) + ' patch tokens'}"
                                  f" | {len(qry)} readout positions, first {dec(qry[:6])}, last {dec(qry[-3:])}", flush=True)
                    if cell_name == "none":
                        interventions.clear()
                    else:
                        interventions.set_knockout(layer, pairs, heads=HEADS.get(cell_name))

                if a.limit and i == 0:
                    print(f"  smoke {cond[:5]} {tag}:\n" + sc.chat_text(ch[0]["prompt"], ch[0]["image"] is not None)[-700:], flush=True)
                res, _ = sc.score_pairs([(it["image"], it["prompt"]) for it in ch], [it["key"] for it in ch],
                                        [it["opts"] for it in ch], [it["target"] for it in ch], list(range(len(ch))),
                                        pre_forward=pre if a.stage == "knockout" else None)
                assert cell_name == "none" or interventions.CTRL.calls > 0, "knockout hook was never called"
                interventions.clear()
                for j, (it, r) in enumerate(zip(ch, res)):
                    ctl, n_key = info[j] if info else (None, 0)
                    fh.write(json.dumps(dict(
                        id=f"{cond}|{tag}|{it['grid']}|{it['family']}|{it['seq']}|{it['q']}", cond=cond, cell=cell_name,
                        layer=layer, grid=it["grid"], family=it["family"], q=it["q"], src=it["src"], control=ctl,
                        n_key=n_key, hops=it["hops"], target=it["target"], orig=it["orig"], pred=r["pred"],
                        correct=r["correct"], capture=r["pred"] == it["orig"], option_mass=r["option_mass"])) + "\n")
            print(f"{cond} {tag}: {len(todo)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
