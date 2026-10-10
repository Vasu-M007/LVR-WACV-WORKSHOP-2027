"""P19 (PREREG amendment 30): is feature-conditioned retrieval causal when the grid exists only as an image?

P17's interchange (H29b, labelled text) moved to the image condition: the grid is shown only as an image (P17 condition
A); the operations name cells but never their contents. Feature grids, triples (q, b, c, d, e) and code books are
P17's. A TARGET on grid g asks the code of feature f of the tile in q after one whole-tile swap of d and e, so its correct
answer is its own value at q. Its residual stream at the question positions (from "After all the operations" to the
answer position, chat tail and prefill included; tokens asserted identical) is replaced, at the input of one
text-decoder layer, by that of a SOURCE on the partner grid (disjoint pairs g <-> g + N/2 of the block), with the same
cells and the identical question:
  s2cs, s2sc  q takes the colour of b and the shape of c (colour / shape clause first)   primary: feature-specific route
  s0          q takes the colour and the shape of b                                       positive control (answers -> b)
  sf          whole-tile swap of two cells other than q, b, c                             control source
  x1u         swap the OTHER feature of q and b, so the asked feature is untouched        over-update route (P16, images)
  self        the target's own run                                                        identity (must change nothing)
Outcomes per patched target, from its argmax over its nine codes: share at b, c, m (the stated source of f: b for
colour, c for shape) and o (the other source); content = the target answers the value the source run answered;
letter = the target answers the value its own code book gives the letter the source run answered (letters outside the
target's code book are scored as extra options "x:<letter>"). A no-patch pass of every target and every source run
are written too.
--pilot runs only s0, sf and self (the layer is chosen from the positive control alone; amendment 30).
Usage: python experiments/escape/p19_image_routes.py --model internvl3.5-8b --prefix "Answer: **" --grids 2000-2159
          --layers 25 [--tag conf] [--limit 2]
Writes results/<model>/p19_routes_<tag>.jsonl."""
import argparse
import json
import os
import random
import time

import torch

from experiments.escape.feature_swap import OPTXT, render
from experiments.escape.p17_split import FEATS, OTHER, grid, grid_item, triples
from gridsim.harness import Scorer
from gridsim.swaps import NAMES

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--grids", required=True)
ap.add_argument("--layers", default="", help="comma-separated decoder layers; default: fractions --fracs of depth")
ap.add_argument("--fracs", default="0.5,0.6,0.7,0.8,0.9")
ap.add_argument("--self_layers", default="", help="layers for the identity patch (default: 0 and every --layers)")
ap.add_argument("--pilot", action="store_true", help="positive control, control and identity sources only")
ap.add_argument("--tag", default="conf")
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--limit", type=int, default=0, help="number of target groups (smoke test)")
a = ap.parse_args()

lo, hi = map(int, a.grids.split("-"))
N_GRIDS = hi - lo + 1
assert N_GRIDS % 2 == 0
sc = Scorer(a.model, answer_prefix=a.prefix)
NL = sc.model.config.text_config.num_hidden_layers
LAYERS = (sorted({int(x) for x in a.layers.split(",")}) if a.layers else
          sorted({round(float(f) * NL) for f in a.fracs.split(",")}))
SELF_LAYERS = sorted({int(x) for x in a.self_layers.split(",")}) if a.self_layers else sorted({0} | set(LAYERS))
LAYER_MODS = next(m for n, m in sc.model.named_modules() if n.endswith(("language_model.layers", "text_model.layers")))
assert len(LAYER_MODS) == NL and max(LAYERS + SELF_LAYERS) < NL
STYPES = ["s0", "sf"] if a.pilot else ["s2cs", "s2sc", "s0", "sf", "x1u"]
out_path = f"results/{a.model}/p19_routes_{'smoke' if a.limit else a.tag}.jsonl"


def partner_grid(g):
    return lo + ((g - lo + N_GRIDS // 2) % N_GRIDS)


def x1u_item(G, t, tri, f):
    """One exchange of the feature other than f between q and b; asks f of q (untouched: the answer is q's own value)."""
    q, b = tri[0], tri[1]
    base = grid_item(G, t, tri, f"W_{min(tri[3], tri[4])}_{max(tri[3], tri[4])}", f, "A")
    x, y = sorted((q, b))
    old = f"1. {OPTXT['obj'].format(NAMES[min(tri[3], tri[4])], NAMES[max(tri[3], tri[4])])}"
    new = f"1. {OPTXT['col' if OTHER[f] == 'color' else 'shp'].format(NAMES[x], NAMES[y])}"
    assert base["prompt"].count(old) == 1
    return dict(base, id=base["id"].replace("|W_", "|X1u_"), seq=f"X1u_{OTHER[f]}", family="X1u",
                prompt=base["prompt"].replace(old, new), target=G["cols" if f == "color" else "shapes"][q])


def groups():
    out = []
    for g in range(lo, hi + 1):
        s = partner_grid(g)
        G, S = grid(g), grid(s)
        for t, tri in enumerate(triples(g)):
            q, b, c, d, e = tri
            rest = [k for k in range(9) if k not in (q, b, c)]
            x, y = sorted(random.Random(f"p17sf-{g}-{t}").sample(rest, 2))
            for f in FEATS:
                tgt = grid_item(G, t, tri, f"W_{min(d, e)}_{max(d, e)}", f, "A")
                src = {"s2cs": grid_item(S, t, tri, "S2cs", f, "A"), "s2sc": grid_item(S, t, tri, "S2sc", f, "A"),
                       "s0": grid_item(S, t, tri, "S0", f, "A"), "sf": grid_item(S, t, tri, f"W_{x}_{y}", f, "A"),
                       "x1u": x1u_item(S, t, tri, f)}
                assert tgt["target"] == tgt["vals"][q]
                assert src["s0"]["target"] == src["s0"]["vals"][b] and src["sf"]["target"] == src["sf"]["vals"][q]
                assert src["x1u"]["target"] == src["x1u"]["vals"][q]
                m = b if f == "color" else c
                assert src["s2cs"]["target"] == src["s2sc"]["target"] == src["s2cs"]["vals"][m]
                out.append(dict(key=f"{g}|{t}|{f}", g=g, s=s, t=t, q=q, b=b, c=c, f=f, m=m, o=c if m == b else b,
                                target=tgt, src=src))
    return out


def qpos(it, ids_b):
    chat = sc.chat_text(it["prompt"], True)
    tail = chat[chat.index(it["prompt"]):]
    s = it["prompt"].index("After all the operations")
    enc = sc.tok(tail, add_special_tokens=False, return_offsets_mapping=True)
    tids, offs = enc["input_ids"], enc["offset_mapping"]
    base = len(ids_b) - len(tids)
    if ids_b[base:] != tids:   # the prompt's first word may merge with the template token before it
        tail = chat[chat.index(it["prompt"]) + s:]
        enc = sc.tok(tail, add_special_tokens=False, return_offsets_mapping=True)
        tids, offs = enc["input_ids"], enc["offset_mapping"]
        base, s = len(ids_b) - len(tids), 0
    assert ids_b[base:] == tids, "prompt tokens do not match the end of the batch row"
    pos = [base + i for i, (x, y) in enumerate(offs) if y > s and y > x]
    assert pos and pos[-1] == len(ids_b) - 1
    return pos


class Hooks:
    def __init__(self):
        self.handles = []

    def capture(self, rows_pos, layers):
        self.store = {l: [None] * len(rows_pos) for l in layers}

        def mk(l):
            def fn(mod, args):
                h = args[0]
                for b, p in enumerate(rows_pos):
                    self.store[l][b] = h[b, p].detach().clone()
            return fn
        self.handles = [LAYER_MODS[l].register_forward_pre_hook(mk(l)) for l in layers]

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
IMGS = {}


def image(g):
    if g not in IMGS:
        G = grid(g)
        IMGS[g] = render(G["cols"], G["shapes"], sc.family)
    return IMGS[g]


def ids_rows(enc):
    return [enc["input_ids"][b].tolist() for b in range(enc["input_ids"].shape[0])]


def run(items, opts, setup=None):
    def pre(enc, texts):
        if setup is not None:
            setup(enc)
    try:
        res, _ = sc.score_pairs([(image(it["grid"]), it["prompt"]) for it in items], [None] * len(items), opts,
                                [it["target"] for it in items], list(range(len(items))), use_vis_cache=False,
                                pre_forward=pre)
    finally:
        HK.clear()
    return res


def capture_run(items, layers):
    pos, ids = [], []

    def setup(enc):
        for b, ids_b in enumerate(ids_rows(enc)):
            pos.append(qpos(items[b], ids_b))
            ids.append([ids_b[p] for p in pos[-1]])
        HK.capture(pos, layers)
    res = run(items, [it["opts"] for it in items], setup)
    return res, HK.store, ids


GROUPS = groups()
if a.limit:
    GROUPS = GROUPS[:a.limit]
done = set()
if os.path.exists(out_path) and not a.limit:
    done = {json.loads(l)["id"] for l in open(out_path)}
t0 = time.time()
print(f"{a.model} P19 image routes: {NL} layers, patch layers {LAYERS}, identity layers {SELF_LAYERS}; sources {STYPES}; "
      f"{len(GROUPS)} target groups", flush=True)
with open(out_path, "w" if a.limit else "a") as fh:
    for i in range(0, len(GROUPS), a.bs):
        gb = GROUPS[i:i + a.bs]
        if f"{gb[-1]['key']}|self|{SELF_LAYERS[-1]}" in done:
            continue
        tb = [gr["target"] for gr in gb]
        cache, cids, sres = {}, {}, {}
        for st in STYPES:
            sres[st], cache[st], cids[st] = capture_run([gr["src"][st] for gr in gb], LAYERS)
        info = []
        for b, gr in enumerate(gb):
            pr = {}
            for st in STYPES:
                s_it, sp = gr["src"][st], sres[st][b]["pred"]
                letter = {v: k for k, v in s_it["opts"].items()}[sp]
                pr[st] = dict(s_pred=sp, s_cell=s_it["vals"].index(sp), s_correct=sp == s_it["target"], s_letter=letter)
            info.append((pr, sorted({x["s_letter"] for x in pr.values()} - set(tb[b]["opts"]))))
        opts = [{**it["opts"], **{x: "x:" + x for x in extra}} for it, (_, extra) in zip(tb, info)]
        # no-patch pass of the targets; it also captures the identity source
        pos_none, ids_none = [], []

        def setup_none(enc):
            for b, ids_b in enumerate(ids_rows(enc)):
                pos_none.append(qpos(tb[b], ids_b))
                ids_none.append([ids_b[p] for p in pos_none[-1]])
            HK.capture(pos_none, SELF_LAYERS)
        res_none = run(tb, opts, setup_none)
        cache["self"], cids["self"] = HK.store, ids_none
        sres["self"] = res_none
        for b, gr in enumerate(gb):
            info[b][0]["self"] = dict(s_pred=res_none[b]["pred"], s_cell=None, s_correct=res_none[b]["correct"],
                                      s_letter=None)
        jobs = [("none", None)] + [(st, l) for st in STYPES for l in LAYERS] + [("self", l) for l in SELF_LAYERS]
        for st, layer in jobs:
            if st == "none":
                res = res_none
            else:
                def setup_patch(enc, st=st, layer=layer):
                    pos_t = [qpos(it, ids_b) for it, ids_b in zip(tb, ids_rows(enc))]
                    tids = [[ids_b[p] for p in pp] for ids_b, pp in zip(ids_rows(enc), pos_t)]
                    assert tids == cids[st], "source and target question tokens differ"
                    HK.patch(layer, pos_t, [cache[st][layer][b] for b in range(len(tb))])
                res = run(tb, opts, setup_patch)
                assert HK.n_patched == 1, "patch hook did not fire exactly once"
            for b, (gr, r) in enumerate(zip(gb, res)):
                t = gr["target"]
                p9 = max((o for o in r["scores"] if not o.startswith("x:")), key=r["scores"].get)
                top = max(r["scores"], key=r["scores"].get)
                row = dict(id=f"{gr['key']}|{st}|{layer}", model=a.model, grid=gr["g"], s_grid=gr["s"],
                           pair=min(gr["g"], gr["s"]), t=gr["t"], q=gr["q"], b=gr["b"], c=gr["c"], m=gr["m"], o=gr["o"],
                           feat=gr["f"], stype=st, layer=layer, n_layers=NL, target=t["target"], vals=t["vals"],
                           pred=p9, top=top, correct=p9 == t["target"], at_b=p9 == t["vals"][gr["b"]],
                           at_c=p9 == t["vals"][gr["c"]], at_m=p9 == t["vals"][gr["m"]], at_o=p9 == t["vals"][gr["o"]],
                           option_mass=r["option_mass"], scores={k: round(v, 4) for k, v in r["scores"].items()})
                if st not in ("none",):
                    pr = info[b][0][st]
                    row.update(pr)
                    if st != "self":
                        lv = t["opts"].get(pr["s_letter"])
                        row.update(letter_val=lv, at_content=p9 == pr["s_pred"],
                                   at_letter=(p9 == lv) if lv is not None else top == "x:" + pr["s_letter"],
                                   s_vals=gr["src"][st]["vals"])
                    else:
                        row.update(same_as_none=p9 == res_none[b]["pred"],
                                   max_abs_score_diff=max(abs(r["scores"][k] - res_none[b]["scores"][k]) for k in r["scores"]))
                fh.write(json.dumps(row) + "\n")
        for st in STYPES:
            for b, gr in enumerate(gb):
                s_it, r = gr["src"][st], sres[st][b]
                fh.write(json.dumps(dict(id=f"{gr['key']}|source:{st}", model=a.model, grid=s_it["grid"],
                                         pair=min(gr["g"], gr["s"]), t=gr["t"], q=gr["q"], b=gr["b"], c=gr["c"],
                                         m=gr["m"], o=gr["o"], feat=gr["f"], stype="source:" + st, seq=s_it["seq"],
                                         target=s_it["target"], vals=s_it["vals"], pred=r["pred"],
                                         correct=r["correct"], option_mass=r["option_mass"])) + "\n")
        fh.flush()
        print(f"groups {i + len(gb)}/{len(GROUPS)}: {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
