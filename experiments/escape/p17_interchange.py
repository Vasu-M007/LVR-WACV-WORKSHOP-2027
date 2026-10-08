"""P17 interchange (PREREG amendment 29, H29b): does the question carry a different address for each feature?

Feature grids and triples (q, b, c, d, e) as in p17_split.py; labelled text, code answers. A TARGET on grid g asks the
code of feature f of the tile in q after one whole-tile swap of d and e, so its correct answer is its own value at q and
its values at b and c are unchanged. Its residual stream at the question positions (from "After all the operations" to
the answer position, chat tail and prefill included; tokens asserted identical) is replaced, at the input of one
text-decoder layer, by that of a SOURCE on the grid half a block away, with the same cells, asking the identical question:
  s2cs  q takes the colour of b and the shape of c (colour clause first)
  s2sc  the same, shape clause first
  s0    q takes the colour and the shape of b                   (positive control: moves answers to b)
  sf    whole-tile swap of two cells other than q, b, c         (control)
Outcome: the share of target answers equal to the TARGET's own value of f at b (b-share) and at c (c-share). With
m(f) = b for colour and c for shape (the stated source of f) and o(f) the other source, H29b is
  [share at m(f) - share at o(f)] under s2 sources  -  the same under sf.
A no-patch pass of every target is written (stype "none"), and every source run.
Usage: python experiments/escape/p17_interchange.py --model internvl3.5-8b --prefix "Answer: **" --grids 720-759
Writes results/<model>/p17_interchange_<tag>.jsonl."""
import argparse
import json
import os
import random
import time

from experiments.escape.p17_split import FEATS, grid, grid_item, triples
from gridsim.harness import Scorer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--grids", default="720-759")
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
LAYER_MODS = next(m for n, m in sc.model.named_modules() if n.endswith(("language_model.layers", "text_model.layers")))
assert len(LAYER_MODS) == NL
STYPES = ["s2cs", "s2sc", "s0", "sf"]
out_path = f"results/{a.model}/p17_interchange_{'smoke' if a.limit else a.tag}.jsonl"


def partner_grid(g):
    return lo + ((g - lo + N_GRIDS // 2) % N_GRIDS)


def groups():
    out = []
    for g in range(lo, hi + 1):
        s = partner_grid(g)
        G, S = grid(g), grid(s)
        for t, (q, b, c, d, e) in enumerate(triples(g)):
            rest = [k for k in range(9) if k not in (q, b, c)]
            x, y = sorted(random.Random(f"p17sf-{g}-{t}").sample(rest, 2))
            for f in FEATS:
                tri = (q, b, c, d, e)
                tgt = grid_item(G, t, tri, f"W_{min(d, e)}_{max(d, e)}", f, "L")
                src = {"s2cs": grid_item(S, t, tri, "S2cs", f, "L"), "s2sc": grid_item(S, t, tri, "S2sc", f, "L"),
                       "s0": grid_item(S, t, tri, "S0", f, "L"), "sf": grid_item(S, t, tri, f"W_{x}_{y}", f, "L")}
                assert tgt["target"] == tgt["vals"][q]
                assert src["s0"]["target"] == src["s0"]["vals"][b] and src["sf"]["target"] == src["sf"]["vals"][q]
                m = b if f == "color" else c
                assert src["s2cs"]["target"] == src["s2sc"]["target"] == src["s2cs"]["vals"][m]
                out.append(dict(key=f"{g}|{t}|{f}", g=g, t=t, q=q, b=b, c=c, f=f, m=m, o=c if m == b else b,
                                target=tgt, src=src))
    return out


def qpos(it, ids_b):
    chat = sc.chat_text(it["prompt"], False)
    tail = chat[chat.index(it["prompt"]):]
    s = it["prompt"].index("After all the operations")
    enc = sc.tok(tail, add_special_tokens=False, return_offsets_mapping=True)
    tids, offs = enc["input_ids"], enc["offset_mapping"]
    base = len(ids_b) - len(tids)
    if ids_b[base:] != tids:   # Idefics3 (exploratory arm): the prompt's first word merges with the template's "User:"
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
print(f"{a.model} P17 interchange: {NL} layers, patch layers {LAYERS}; {len(GROUPS)} target groups", flush=True)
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
        info = []
        for b, gr in enumerate(gb):
            t = gr["target"]
            pr = {}
            for st in STYPES:
                s_it, sp = gr["src"][st], sres[st][b]["pred"]
                letter = {v: k for k, v in s_it["opts"].items()}[sp]
                pr[st] = dict(s_pred=sp, s_cell=s_it["vals"].index(sp), s_correct=sp == s_it["target"], s_letter=letter)
            extra = sorted({x["s_letter"] for x in pr.values()} - set(t["opts"]))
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
                           t=gr["t"], q=gr["q"], b=gr["b"], c=gr["c"], m=gr["m"], o=gr["o"], feat=gr["f"], stype=st,
                           layer=layer, n_layers=NL, target=t["target"], vals=t["vals"], pred=p9,
                           top=max(r["scores"], key=r["scores"].get), correct=p9 == t["target"],
                           at_b=p9 == t["vals"][gr["b"]], at_c=p9 == t["vals"][gr["c"]],
                           at_m=p9 == t["vals"][gr["m"]], at_o=p9 == t["vals"][gr["o"]], option_mass=r["option_mass"])
                if st != "none":
                    row.update(info[b][0][st])
                fh.write(json.dumps(row) + "\n")
        for st in STYPES:
            for b, gr in enumerate(gb):
                s_it, r = gr["src"][st], sres[st][b]
                fh.write(json.dumps(dict(id=f"{gr['key']}|source:{st}", model=a.model, grid=s_it["grid"], t=gr["t"],
                                         q=gr["q"], b=gr["b"], c=gr["c"], m=gr["m"], o=gr["o"], feat=gr["f"],
                                         stype="source:" + st, seq=s_it["seq"], target=s_it["target"],
                                         vals=s_it["vals"], pred=r["pred"], correct=r["correct"],
                                         option_mass=r["option_mass"])) + "\n")
        fh.flush()
        print(f"groups {i + len(gb)}/{len(GROUPS)}: {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
