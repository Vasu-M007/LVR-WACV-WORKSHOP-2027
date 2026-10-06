"""P16 (PREREG amendment 28): does the over-update ride on the question's address?

Feature grids as in P15 (9 colours x 9 shapes per grid; labelled text; code answers). A TARGET asks the code of feature
f of the tile in cell q after one whole-tile swap of two other cells, so its correct answer is its own value at q. Its
residual stream at the question positions (from "After all the operations" to the answer position, chat tail and
prefill included) is replaced, at the input of one text-decoder layer, by that of a SOURCE item on another grid of the
block that asks the identical question (tokens asserted) after one operation:
  lk  exchange only the OTHER feature of q and p   (f untouched: correct = q's own value, over-update = p's value)
  mv  exchange only f between q and p              (f moved: correct = p's value)
  ob  swap the whole tiles in q and p              (correct = p's value; positive control, as P12)
  sf  swap the whole tiles in two cells other than q and p (correct = q's own value; control)
Outcome: the share of target answers equal to the TARGET's own value of f at the partner cell p (partner share), and,
from the source run's own answer, the address (the target's value at the cell the source chose) and the content (the
source's chosen value). A no-patch pass of every target is written (stype "none"), and every source run.

Usage: python experiments/escape/p16_interchange.py --model internvl3.5-8b --prefix "Answer: **" --grids 680-719
Writes results/<model>/esc_p16_<tag>.jsonl."""
import argparse
import json
import os
import random
import time

import torch

from experiments.escape.feature_swap import COLS, OPTXT, SHAPES
from gridsim.grid import CODE_POOL
from gridsim.harness import Scorer
from gridsim.items import grid_colours
from gridsim.swaps import NAMES, PAIRS

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--grids", default="680-719")
ap.add_argument("--fracs", default="0,0.25,0.4,0.5,0.6,0.7,0.8,0.9")
ap.add_argument("--tag", default="conf")
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--limit", type=int, default=0, help="number of target groups (smoke test)")
a = ap.parse_args()

lo, hi = map(int, a.grids.split("-"))
N_GRIDS = hi - lo + 1
sc = Scorer(a.model, answer_prefix=a.prefix)
NL = sc.model.config.text_config.num_hidden_layers
LAYERS = sorted({round(float(f) * NL) for f in a.fracs.split(",")} | {NL - 1})
LAYER_MODS = next(m for n, m in sc.model.named_modules() if n.endswith("language_model.layers"))
assert len(LAYER_MODS) == NL
STYPES = ["lk", "mv", "ob", "sf"]
OTHER_F = {"color": "shape", "shape": "color"}
FEAT_OP = {"color": "col", "shape": "shp"}
out_path = f"results/{a.model}/esc_p16_{'smoke' if a.limit else a.tag}.jsonl"


def partner_grid(g):
    return lo + ((g - lo + N_GRIDS // 2) % N_GRIDS)


def grid(g):
    """Colours, shapes and code books exactly as feature_swap.py builds them."""
    cols = grid_colours(g)
    shapes = SHAPES[:]
    random.Random(f"fshape-{g}").shuffle(shapes)
    rng = random.Random(f"fcode-{g}")
    codes = rng.sample(CODE_POOL, 18)
    ccode, scode = dict(zip(COLS, codes[:9])), dict(zip(SHAPES, codes[9:]))
    corder, sorder = COLS[:], SHAPES[:]
    rng.shuffle(corder)
    rng.shuffle(sorder)
    return dict(cols=cols, shapes=shapes, cb={"color": ccode, "shape": scode}, order={"color": corder, "shape": sorder})


def apply_op(G, op, pair):
    cols, shapes = G["cols"][:], G["shapes"][:]
    i, j = pair
    if op in ("obj", "col"):
        cols[i], cols[j] = cols[j], cols[i]
    if op in ("obj", "shp"):
        shapes[i], shapes[j] = shapes[j], shapes[i]
    return {"color": cols, "shape": shapes}


def make_item(g, op, pair, q, f):
    G = grid(g)
    lab = "\n".join(f"{NAMES[k]}: {G['cols'][k]} {G['shapes'][k]}" for k in range(9))
    cb, order = G["cb"][f], G["order"][f]
    codeline = ("Color codes: " if f == "color" else "Shape codes: ") + ", ".join(f"{x} = {cb[x]}" for x in order) + "."
    ques = f"After all the operations, what is the code of the {f} of the tile in the {NAMES[q]} cell? Answer with one letter."
    p = "\n".join(["Here is a 3x3 grid of tiles; each tile shows one colored shape:", lab,
                   "Apply the following operations to the grid, in order.",
                   "1. " + OPTXT[op].format(NAMES[pair[0]], NAMES[pair[1]]), codeline, ques])
    vals = G["cols"] if f == "color" else G["shapes"]
    fin = apply_op(G, op, pair)[f]
    return dict(grid=g, op=op, pair=list(pair), q=q, feat=f, prompt=p, vals=vals, target=fin[q], cb=cb,
                opts={cb[x]: x for x in order})


def groups():
    """One group per (target grid, ordered pair (q, p), feature f): a target and its four sources."""
    out = []
    for g in range(lo, hi + 1):
        s = partner_grid(g)
        for net in random.Random(f"p16pairs-{g}").sample(PAIRS, 3):
            for q in net:
                p = net[0] if q == net[1] else net[1]
                rest = [k for k in range(9) if k not in (q, p)]
                for f in ("color", "shape"):
                    rng = random.Random(f"p16-{g}-{q}-{p}-{f}")
                    tpair = tuple(sorted(rng.sample(rest, 2)))
                    spair = tuple(sorted(rng.sample(rest, 2)))
                    qp = tuple(sorted((q, p)))
                    t = make_item(g, "obj", tpair, q, f)
                    src = {"lk": make_item(s, FEAT_OP[OTHER_F[f]], qp, q, f),
                           "mv": make_item(s, FEAT_OP[f], qp, q, f),
                           "ob": make_item(s, "obj", qp, q, f),
                           "sf": make_item(s, "obj", spair, q, f)}
                    assert t["target"] == t["vals"][q] and src["lk"]["target"] == src["lk"]["vals"][q]
                    assert src["mv"]["target"] == src["mv"]["vals"][p] == src["ob"]["target"]
                    out.append(dict(key=f"{g}|{q}|{p}|{f}", g=g, q=q, p=p, f=f, target=t, src=src))
    return out


def qpos(it, ids_b):
    chat = sc.chat_text(it["prompt"], False)
    tail = chat[chat.index(it["prompt"]):]
    enc = sc.tok(tail, add_special_tokens=False, return_offsets_mapping=True)
    tids, offs = enc["input_ids"], enc["offset_mapping"]
    base = len(ids_b) - len(tids)
    assert ids_b[base:] == tids, "prompt tokens do not match the end of the batch row"
    s = it["prompt"].index("After all the operations")
    pos = [base + i for i, (x, y) in enumerate(offs) if y > s and y > x]
    assert pos and pos[-1] == len(ids_b) - 1
    return pos


class Hooks:
    def __init__(self):
        self.handles = []

    def capture(self, rows_pos):
        self.store = {l: [None] * len(rows_pos) for l in LAYERS}

        def mk(l):
            def fn(mod, args):
                h = args[0]
                for b, p in enumerate(rows_pos):
                    self.store[l][b] = h[b, p].detach().clone()
            return fn
        self.handles = [LAYER_MODS[l].register_forward_pre_hook(mk(l)) for l in LAYERS]

    def patch(self, layer, rows_pos, vecs):
        self.n_patched = 0

        def fn(mod, args):
            h = args[0].clone()
            for b, p in enumerate(rows_pos):
                assert h[b, p].shape == vecs[b].shape
                h[b, p] = vecs[b].to(h.dtype)
            self.n_patched += 1
            return (h,) + tuple(args[1:])
        self.handles = [LAYER_MODS[layer].register_forward_pre_hook(fn)]

    def clear(self):
        for h in self.handles:
            h.remove()
        self.handles = []


HK = Hooks()


def ids_rows(enc):
    return [enc["input_ids"][b].tolist() for b in range(enc["input_ids"].shape[0])]


def run(items, opts, setup=None):
    def pre(enc, texts):
        if setup is not None:
            setup(enc)
    try:
        res, _ = sc.score_pairs([(None, it["prompt"]) for it in items], [None] * len(items), opts,
                                [it["target"] for it in items], list(range(len(items))), pre_forward=pre)
    finally:
        HK.clear()
    return res


GROUPS = groups()
if a.limit:
    GROUPS = GROUPS[:a.limit]
done = set()
if os.path.exists(out_path) and not a.limit:
    done = {json.loads(l)["id"] for l in open(out_path)}
t0 = time.time()
print(f"{a.model} P16: {NL} layers, patch layers {LAYERS}; {len(GROUPS)} target groups", flush=True)
with open(out_path, "w" if a.limit else "a") as fh:
    for i in range(0, len(GROUPS), a.bs):
        gb = GROUPS[i:i + a.bs]
        if f"{gb[-1]['key']}|sf|{LAYERS[-1]}" in done:
            continue
        cache, sres = {}, {}
        for st in STYPES:
            items = [gr["src"][st] for gr in gb]
            pos_s = []

            def setup_cap(enc, items=items, pos_s=pos_s, st=st):
                for b, ids_b in enumerate(ids_rows(enc)):
                    pos_s.append(qpos(items[b], ids_b))
                HK.capture(pos_s)
                cache[st + "_ids"] = [[ids_b[p] for p in pp] for ids_b, pp in zip(ids_rows(enc), pos_s)]
            sres[st] = run(items, [it["opts"] for it in items], setup_cap)
            cache[st] = HK.store
        tb = [gr["target"] for gr in gb]
        # predictions per source type, from the source run's own answer
        info = []
        for b, gr in enumerate(gb):
            t = gr["target"]
            pr = {}
            for st in STYPES:
                s_it, sp = gr["src"][st], sres[st][b]["pred"]
                cell = s_it["vals"].index(sp)
                pr[st] = dict(s_pred=sp, s_cell=cell, s_correct=sp == s_it["target"], s_leak=sp == s_it["vals"][gr["p"]],
                              s_letter=s_it["cb"][sp], address=t["vals"][cell], content=sp)
            extra = sorted({x["s_letter"] for x in pr.values()} - set(t["cb"].values()))
            info.append((pr, extra))
        opts = [{**it["opts"], **{x: "x:" + x for x in extra}} for it, (_, extra) in zip(tb, info)]
        for st, layer in [("none", None)] + [(st, l) for st in STYPES for l in LAYERS]:
            if st != "none" and f"{gb[0]['key']}|{st}|{layer}" in done:
                continue

            def setup_patch(enc, st=st, layer=layer):
                pos_t = [qpos(it, ids_b) for it, ids_b in zip(tb, ids_rows(enc))]
                tids = [[ids_b[p] for p in pp] for ids_b, pp in zip(ids_rows(enc), pos_t)]
                assert tids == cache[st + "_ids"], "source and target question tokens differ"
                HK.patch(layer, pos_t, [cache[st][layer][b] for b in range(len(tb))])
            if st == "none":
                res = run(tb, opts)
            else:
                res = run(tb, opts, setup_patch)
                assert HK.n_patched == 1, "patch hook did not fire exactly once"
            for b, (gr, r) in enumerate(zip(gb, res)):
                t = gr["target"]
                p9 = max((o for o in r["scores"] if not o.startswith("x:")), key=r["scores"].get)
                row = dict(id=f"{gr['key']}|{st}|{layer}", model=a.model, grid=gr["g"], s_grid=partner_grid(gr["g"]),
                           q=gr["q"], p=gr["p"], feat=gr["f"], tpair=t["pair"], stype=st, layer=layer, n_layers=NL,
                           target=t["target"], partner_val=t["vals"][gr["p"]], pred=p9,
                           top=max(r["scores"], key=r["scores"].get), correct=p9 == t["target"],
                           partner=p9 == t["vals"][gr["p"]], option_mass=r["option_mass"])
                if st != "none":
                    row.update(info[b][0][st])
                fh.write(json.dumps(row) + "\n")
        for st in STYPES:
            for b, gr in enumerate(gb):
                s_it, r = gr["src"][st], sres[st][b]
                fh.write(json.dumps(dict(id=f"{gr['key']}|source:{st}", model=a.model, grid=s_it["grid"], q=gr["q"],
                                         p=gr["p"], feat=gr["f"], stype="source:" + st, op=s_it["op"], pair=s_it["pair"],
                                         target=s_it["target"], pred=r["pred"], correct=r["correct"],
                                         leak=r["pred"] == s_it["vals"][gr["p"]] and st == "lk",
                                         option_mass=r["option_mass"])) + "\n")
        fh.flush()
        print(f"groups {i + len(gb)}/{len(GROUPS)}: {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
