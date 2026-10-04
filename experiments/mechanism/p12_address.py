"""P12 (PREREG amendment 22): does the question carry an ADDRESS of the original cell to read?

Interchange interventions on the residual stream. A target item is run with the residual stream at its question
positions (from "After all the operations" to the answer position; chat tail and prefill included) replaced, at the
input of one text-decoder layer l, by the residual stream at the same question positions of a SOURCE item. Source and
target ask about the same cell, so the question tokens are identical (asserted token by token); the source differs in
its grid (another grid of the block) and in its one swap, so the cell it answers from differs by design:
  same  the swap (q, src): the source's answer cell is the target's correct source cell
  diff  the swap (q, d), d not q or src: another cell
  self  a swap of two other cells (q untouched): the queried cell itself
  xdiff as diff, with the source state in the other format (labelled text <-> image)
Targets: `minimal` (1 swap) items get same / diff / self / xdiff; `noncancel3` (3 swaps, same net swap) items get same.
For each target the answer is compared with the predictions of four hypotheses about what the patch carries, all
computed from the source run's own answer (the cell a whose source-grid colour it chose):
  address  the target's colour at cell a          content  the source's chosen colour
  letter   the source's chosen code letter (codes) index    the target code listed where the source's code was
Layers l: 0 (the question embeddings are identical, so no change), fractions of depth, and the last layer.
A no-patch pass of every target is written too (stype "none"); source runs are written as stype "source:<type>".

Usage: python experiments/mechanism/p12_address.py --model internvl3.5-8b --prefix "Answer: **" --modes code colour
          --conds L_txt_labelled A_img_grid [--grids 340-399] [--limit 4] [--check]
Writes results/<model>/p12_address.jsonl (_smoke with --limit)."""
import argparse
import json
import os
import random
import time

import torch

from gridsim.grid import COLOURS, GridSpace, make_codebook
from gridsim.harness import Scorer
from gridsim.items import grid_colours
from gridsim.positions import build, cell_tokens, image_side, positions
from gridsim.swaps import apply, hops, prompt

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="internvl3.5-8b")
ap.add_argument("--prefix", default="Answer: **")
ap.add_argument("--grids", default="340-399")
ap.add_argument("--modes", nargs="+", default=["code"])
ap.add_argument("--conds", nargs="+", default=["L_txt_labelled", "A_img_grid"])
ap.add_argument("--fracs", default="0,0.25,0.4,0.5,0.6,0.7,0.8,0.9")
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--check", action="store_true", help="identity patch (source = target) on the first batch")
a = ap.parse_args()

lo, hi = map(int, a.grids.split("-"))
N_GRIDS = hi - lo + 1
sc = Scorer(a.model, answer_prefix=a.prefix)
NL = sc.model.config.text_config.num_hidden_layers
LAYERS = sorted({round(float(f) * NL) for f in a.fracs.split(",")} | {NL - 1})
LAYER_MODS = next(m for n, m in sc.model.named_modules() if n.endswith("language_model.layers"))
assert len(LAYER_MODS) == NL
CELL_TOK = cell_tokens(image_side(sc))
SPACE = GridSpace(3)
OTHER = {"L_txt_labelled": "A_img_grid", "A_img_grid": "L_txt_labelled"}
T1_SOURCES = ["same", "diff", "self", "xdiff"]
T3_SOURCES = ["same"]
smoke = "_smoke" if a.limit else ""
out_path = f"results/{a.model}/p12_address{smoke}.jsonl"


def partner(g):
    return lo + ((g - lo + N_GRIDS // 2) % N_GRIDS)


def codebook(g, mode):
    return make_codebook(random.Random(f"code-{g}")) if mode == "code" else (None, None)


def make_item(cond, g, seq, q, mode):
    """A 1-swap item built exactly as positions.build builds its items."""
    names = grid_colours(g)
    image, text = SPACE.make_input(cond, names, family=sc.family)
    cb, order = codebook(g, mode)
    final = apply(seq)[-1]
    return dict(cond=cond, grid=g, family="minimal", seq=seq, q=q, src=final[q], names=names, untouched=[],
                target=names[final[q]], orig=names[q], hops=hops(seq, q), image=image,
                prompt=prompt(cond, seq, q, image is not None, text, False, cb, order), key=("pos", cond, tuple(names)),
                opts={cb[c]: c for c in COLOURS} if cb else {c: c for c in COLOURS})


def source_seqs(g, q, src):
    rng = random.Random(f"p12-{g}-{q}-{src}")
    rest = [k for k in range(9) if k not in (q, src)]
    d = rng.choice(rest)
    x, y = sorted(rng.sample(rest, 2))
    return {"same": [tuple(sorted((q, src)))], "diff": [tuple(sorted((q, d)))], "self": [(x, y)],
            "xdiff": [tuple(sorted((q, d)))]}


def qpos(it, ids_b):
    return positions(sc, it, ids_b, CELL_TOK)[1]["question"]


class Hooks:
    """capture: store the residual stream entering the chosen layers at each row's question positions.
    patch: overwrite the residual stream entering one layer at each row's question positions."""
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


def run(batch, opts, setup=None):
    """Score `batch` (list of items) with per-row option dicts; setup(enc) installs hooks after tokenisation."""
    def pre(enc, texts):
        if setup is not None:
            setup(enc)
    try:
        res, _ = sc.score_pairs([(it["image"], it["prompt"]) for it in batch], [it["key"] for it in batch], opts,
                                [it["target"] for it in batch], list(range(len(batch))), pre_forward=pre)
    finally:
        HK.clear()
    return res


def ids_rows(enc):
    return [enc["input_ids"][b].tolist() for b in range(enc["input_ids"].shape[0])]


done = set()
if os.path.exists(out_path) and not a.limit:
    done = {json.loads(l)["id"] for l in open(out_path)}
t0 = time.time()
print(f"{a.model} P12: {NL} layers, patch layers {LAYERS}; modes {a.modes}; arms {a.conds}", flush=True)
with open(out_path, "a") as fh:
    for mode in a.modes:
        for cond in a.conds:
            items = build(sc, SPACE, cond, range(lo, hi + 1), fams=("minimal", "noncancel3"), mode=mode)
            t1 = {(it["grid"], it["q"], it["src"]): it for it in items if it["family"] == "minimal"}
            t3 = {(it["grid"], it["q"], it["src"]): it for it in items if it["family"] == "noncancel3"}
            keys = [k for k in t1 if k in t3]
            assert len(keys) == len(t1) == len(t3)
            if a.limit:
                keys = keys[:a.limit]
            tag = lambda k, fam, st, l: f"{mode}|{cond}|{fam}|{k[0]}|{k[1]}|{k[2]}|{st}|{l}"
            keys = [k for k in keys if tag(k, "noncancel3", "same", LAYERS[-1]) not in done]
            for i in range(0, len(keys), a.bs):
                kb = keys[i:i + a.bs]
                # ---- sources: run, record answers, capture the residual stream at the question positions
                src_items, cache, src_res = {}, {}, {}
                for st in T1_SOURCES:
                    src_items[st] = [make_item(OTHER[cond] if st == "xdiff" else cond, partner(k[0]),
                                               source_seqs(*k)[st], k[1], mode) for k in kb]
                    pos_s = []

                    def setup_cap(enc, st=st, pos_s=pos_s):
                        for b, ids_b in enumerate(ids_rows(enc)):
                            pos_s.append(qpos(src_items[st][b], ids_b))
                        HK.capture(pos_s)
                        cache[st + "_ids"] = [[ids_b[p] for p in pp] for ids_b, pp in zip(ids_rows(enc), pos_s)]
                    src_res[st] = run(src_items[st], [it["opts"] for it in src_items[st]], setup_cap)
                    cache[st] = HK.store
                # ---- per target: the four hypotheses' predictions for each source type (as colour labels)
                tinfo = []
                for b, k in enumerate(kb):
                    g = k[0]
                    names_t, names_s = grid_colours(g), grid_colours(partner(g))
                    cb_t, ord_t = codebook(g, mode)
                    cb_s, ord_s = codebook(partner(g), mode)
                    pr = {}
                    for st in T1_SOURCES:
                        sp = src_res[st][b]["pred"]
                        cell = names_s.index(sp)
                        pr[st] = dict(s_pred=sp, s_cell=cell, s_correct=src_res[st][b]["correct"],
                                      address=names_t[cell], content=sp,
                                      letter=cb_s[sp] if cb_s else None,
                                      index=ord_t[ord_s.index(sp)] if ord_s else None)
                    extra = sorted({p["letter"] for p in pr.values() if p["letter"]} - set(cb_t.values())) if cb_t else []
                    tinfo.append((pr, extra, cb_t))
                # ---- targets
                for fam, tdict, sources in (("minimal", t1, T1_SOURCES), ("noncancel3", t3, T3_SOURCES)):
                    tb = [tdict[k] for k in kb]
                    opts = [{**it["opts"], **{x: "x:" + x for x in extra}} for it, (_, extra, _) in zip(tb, tinfo)]
                    runs = [("none", None)] + [(st, l) for st in sources for l in LAYERS]
                    if a.check and i == 0:
                        runs.append(("identity", NL // 2))
                    base_scores = None
                    for st, layer in runs:
                        if tag(kb[0], fam, st, layer) in done:
                            continue

                        def setup_patch(enc, st=st, layer=layer):
                            pos_t = [qpos(it, ids_b) for it, ids_b in zip(tb, ids_rows(enc))]
                            if st == "identity":
                                HK.capture(pos_t)   # capture then patch the same values: a pure identity check
                                return
                            tids = [[ids_b[p] for p in pp] for ids_b, pp in zip(ids_rows(enc), pos_t)]
                            assert tids == cache[st + "_ids"], "source and target question tokens differ"
                            HK.patch(layer, pos_t, [cache[st][layer][b] for b in range(len(tb))])
                        if st == "none":
                            res = run(tb, opts)
                        elif st == "identity":
                            res0 = run(tb, opts, setup_patch)
                            vecs = HK.store[layer]

                            def setup_id(enc, layer=layer, vecs=vecs):
                                HK.patch(layer, [qpos(it, ids_b) for it, ids_b in zip(tb, ids_rows(enc))], vecs)
                            res = run(tb, opts, setup_id)
                            dmax = max(abs(r["scores"][o] - r0["scores"][o]) for r, r0 in zip(res, res0) for o in r["scores"])
                            print(f"  identity check {mode} {cond} {fam} layer {layer}: max |score diff| = {dmax:.2e}", flush=True)
                            assert dmax < 0.05
                            continue
                        else:
                            res = run(tb, opts, setup_patch)
                            assert HK.n_patched == 1, "patch hook did not fire exactly once"
                        for b, (it, r) in enumerate(zip(tb, res)):
                            pr, extra, cb_t = tinfo[b]
                            p9 = max((o for o in r["scores"] if not o.startswith("x:")), key=r["scores"].get)
                            top = max(r["scores"], key=r["scores"].get)
                            row = dict(id=tag(kb[b], fam, st, layer), model=a.model, mode=mode, cond=cond, family=fam,
                                       grid=it["grid"], q=it["q"], src=it["src"], s_grid=partner(it["grid"]), stype=st,
                                       layer=layer, n_layers=NL, target=it["target"], orig=it["orig"], pred=p9,
                                       top=top,
                                       correct=p9 == it["target"], stale=p9 == it["orig"],
                                       option_mass=r["option_mass"], scores={o: round(v, 4) for o, v in r["scores"].items()})
                            if st != "none":
                                row.update(pr[st])
                            else:
                                row["pred_by_source"] = pr
                            fh.write(json.dumps(row) + "\n")
                    print(f"{mode} {cond} {fam} groups {i + len(kb)}/{len(keys)}: {time.time() - t0:.0f} s", flush=True)
                for st in T1_SOURCES:
                    for b, k in enumerate(kb):
                        r, s = src_res[st][b], src_items[st][b]
                        fh.write(json.dumps(dict(id=tag(k, "source", st, -1), model=a.model, mode=mode, cond=s["cond"],
                                                 family="source", grid=s["grid"], q=s["q"], src=s["src"], stype="source:" + st,
                                                 seq=s["seq"], target=s["target"], orig=s["orig"], pred=r["pred"],
                                                 correct=r["correct"], option_mass=r["option_mass"])) + "\n")
                fh.flush()
print("DONE", flush=True)
