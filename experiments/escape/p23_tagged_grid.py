"""P23 arm G: is the transferred address a POSITION or a NAME? Tagged feature grids, P19's frozen interchange.

Grids: P17 feature grids (nine colours x nine shapes, all distinct), shown only as an image; every tile carries a
number tag 1-9 (tile corner). The text never names positions: operations and questions name tags ("Tile 4 takes the
color of tile 7 and the shape of tile 2."; "...what is the code of the color of tile 4?").
Roles are positions (q, b, c, d, e from P17's triples, seed "p17trip-<grid>"); a pair (g, g + N/2) shares one tag
arrangement pi_S (seed "p23gtag-<pair>") for the source grid. The TARGET grid is rendered twice:
  aligned   its tags are pi_S (each tag at the same position as in the source): position and name agree;
  permuted  its tags are pi_S composed with a derangement sigma of the nine positions (seed "p23gperm-<pair>-<dir>"):
            every tag sits at another position, so the tile at a source position carries a different tag.
The target asks feature f of the tile tagged pi_S(q) (its own position q in the aligned overlay, sigma(q) in the
permuted one) after an unrelated update W ("Tile <d> takes the color and the shape of tile <e>.", tags of the target's
own arrangement); the correct answer is that tile's own value.
Sources (on the partner grid, its own tag arrangement pi_S, identical question tokens): s2cs, s2sc (q takes the colour
of b and the shape of c), s0 (whole copy from b), sf (W on the source grid: the source still addresses q), self.
Position pointer: a patched target answers its value at the SOURCE's addressed position (q for sf, b for s0,
m for s2); name pointer: at the tile that carries the addressed tag in the target (the same position when aligned,
the deranged one when permuted).
--mode behaviour: readback of q, b, c by tag (both overlays) and the unpatched sources / targets (competence gate).
Usage: python experiments/escape/p23_tagged_grid.py --model internvl3.5-8b --prefix "Answer: **" --grids 2560-2599
          --mode routes --layers 18,22,25 --lstar 22 --tag dev [--limit 4]
Writes results/<model>/p23g_<mode>_<tag>.jsonl."""
import argparse
import json
import os
import random
import time

from PIL import ImageDraw, ImageFont

from experiments.escape.feature_swap import render as render_grid
from experiments.escape.p17_split import FEATS, grid, triples
from gridsim.grid import TOKEN_PX

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
HEAD = ("The image shows a 3x3 grid of tiles; each tile shows one colored shape and carries a white tag with a number. "
        "Tiles are named by their tags.")
QSTART = "After the change"


def tag_arrangement(seed):
    """position -> tag number (1..9)."""
    t = list(range(1, 10))
    random.Random(seed).shuffle(t)
    return {k: t[k] for k in range(9)}


def derangement(seed):
    rng = random.Random(seed)
    while True:
        p = list(range(9))
        rng.shuffle(p)
        if all(p[k] != k for k in range(9)):
            return p   # position k's tag moves to position p[k]


def permuted(arr, sig):
    return {sig[k]: arr[k] for k in range(9)}


def render(G, arr, family):
    img = render_grid(G["cols"], G["shapes"], family)
    cell = TOKEN_PX[family] * 6
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT, int(cell * 0.17))
    w = int(cell * 0.22)
    for k in range(9):
        r, c = divmod(k, 3)
        x0, y0 = c * cell + int(cell * 0.14), r * cell + int(cell * 0.14)
        d.rectangle([x0, y0, x0 + w, y0 + w], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
        d.text((x0 + w / 2, y0 + w / 2), str(arr[k]), fill=(0, 0, 0), font=font, anchor="mm")
    return img


def value(G, pos, f):
    return G["cols"][pos] if f == "color" else G["shapes"][pos]


def codeline(G, f, key):
    vals = sorted(G["cols"] if f == "color" else G["shapes"])
    rng = random.Random(key)
    rng.shuffle(vals)
    letters = rng.sample(list("BDFGHJKLMNPQRSTVWXZ"), 9)
    return dict(zip(letters, vals)), f"{f.capitalize()} codes: " + ", ".join(f"{v} = {l}" for l, v in zip(letters, vals)) + "."


def ops_text(seq, tg):
    Q, B, C, D, E = tg
    return {"S0": f"Tile {Q} takes the color and the shape of tile {B}.",
            "S2cs": f"Tile {Q} takes the color of tile {B} and the shape of tile {C}.",
            "S2sc": f"Tile {Q} takes the shape of tile {C} and the color of tile {B}.",
            "W": f"Tile {D} takes the color and the shape of tile {E}."}[seq]


def prompt(op, cl, f, Q):
    lines = [HEAD] + (["Then the following change happens:", "1. " + op] if op else []) + \
        [cl, f"{QSTART}, what is the code of the {f} of tile {Q}? Answer with one letter." if op else
         f"What is the code of the {f} of tile {Q}? Answer with one letter."]
    return "\n".join(lines)


def groups(lo, hi):
    n = hi - lo + 1
    out = []
    for g in range(lo, lo + n // 2):
        pair = g
        arr_s = tag_arrangement(f"p23gtag-{pair}")
        for dirn, (sg, tg_) in (("01", (g, g + n // 2)), ("10", (g + n // 2, g))):
            S, T = grid(sg), grid(tg_)
            sig = derangement(f"p23gperm-{pair}-{dirn}")
            arr_p = permuted(arr_s, sig)
            for t, tri in enumerate(triples(tg_)[:2]):
                q, b, c, d, e = tri
                tags = [arr_s[x] for x in tri]   # role tags: identical in source text and target text
                for f in FEATS:
                    key = f"{pair}|{dirn}|{t}|{f}"
                    topts, tcl = codeline(T, f, f"p23gcl-{key}-t")
                    # the target's unrelated update names the tags the target image shows at d and e
                    tgt = {}
                    for ov, arr in (("aligned", arr_s), ("permuted", arr_p)):
                        pos_of = {v: k for k, v in arr.items()}
                        own = pos_of[tags[0]]
                        # the unrelated update names two fixed non-role tags, so the target text is the same in both
                        # overlays (only the image differs)
                        w_tags = (tags[0], tags[1], tags[2]) + tuple(sorted(set(range(1, 10)) - set(tags[:3]))[:2])
                        tgt[ov] = dict(grid=tg_, arr=arr, prompt=prompt(ops_text("W", w_tags), tcl, f, tags[0]), opts=topts,
                                       target=value(T, own, f), own_pos=own)
                    src = {}
                    for st, seq in (("s2cs", "S2cs"), ("s2sc", "S2sc"), ("s0", "S0"), ("sf", "W")):
                        sopts, scl = codeline(S, f, f"p23gcl-{key}-{st}")
                        src[st] = dict(grid=sg, arr=arr_s, seq=seq, opts=sopts,
                                       prompt=prompt(ops_text(seq, tags), scl, f, tags[0]),
                                       target=value(S, {"S0": b, "S2cs": b if f == "color" else c,
                                                        "S2sc": b if f == "color" else c, "W": q}[seq], f))
                    m = b if f == "color" else c
                    out.append(dict(key=key, pair=pair, dir=dirn, t=t, feat=f, roles=dict(q=q, b=b, c=c, m=m,
                                    o=c if m == b else b), tags=tags, sig=sig, T=tg_, S=sg, target=tgt, src=src))
    return out


def behaviour_items(lo, hi):
    out = []
    for gr in groups(lo, hi):
        T = grid(gr["T"])
        for ov in ("aligned", "permuted"):
            arr = gr["target"][ov]["arr"]
            pos_of = {v: k for k, v in arr.items()}
            for who, tagn in zip("qbc", gr["tags"]):
                opts, cl = codeline(T, gr["feat"], f"p23gbeh-{gr['key']}-{ov}-{who}")
                out.append(dict(id=f"p23g|{gr['key']}|{ov}|RB_{who}", grid=gr["T"], arr=arr, overlay=ov, seq="RB_" + who,
                                feat=gr["feat"], prompt=prompt(None, cl, gr["feat"], tagn), opts=opts,
                                target=value(T, pos_of[tagn], gr["feat"]), pair=gr["pair"]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--grids", required=True)
    ap.add_argument("--mode", choices=["behaviour", "routes"], required=True)
    ap.add_argument("--layers", default="")
    ap.add_argument("--lstar", type=int, default=-1)
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from gridsim.harness import Scorer
    sc = Scorer(a.model, answer_prefix=a.prefix)
    lo, hi = map(int, a.grids.split("-"))
    out_path = f"results/{a.model}/p23g_{a.mode}_{'smoke' if a.limit else a.tag}.jsonl"
    IMGS = {}

    def image(g, arr):
        k = (g, tuple(arr[i] for i in range(9)))
        if k not in IMGS:
            IMGS[k] = render(grid(g), arr, sc.family)
        return IMGS[k]

    t0 = time.time()
    if a.mode == "behaviour":
        IT = behaviour_items(lo, hi)
        if a.limit:
            IT = IT[:a.limit]
        with open(out_path, "w") as fh:
            for i in range(0, len(IT), a.bs):
                b = IT[i:i + a.bs]
                res, _ = sc.score_pairs([(image(x["grid"], x["arr"]), x["prompt"]) for x in b], [None] * len(b),
                                        [x["opts"] for x in b], [x["target"] for x in b], [x["id"] for x in b],
                                        use_vis_cache=False)
                for x, r in zip(b, res):
                    row = {k: v for k, v in x.items() if k not in ("prompt", "arr")}
                    row.update(model=a.model, pred=r["pred"], correct=r["correct"], option_mass=r["option_mass"])
                    fh.write(json.dumps(row) + "\n")
        print("DONE", time.time() - t0, flush=True)
        raise SystemExit
    # ------------------------------------------------------------ routes
    NL = sc.model.config.text_config.num_hidden_layers
    LAYERS = sorted({int(x) for x in a.layers.split(",")})
    LSTAR = a.lstar
    LAYER_MODS = next(m for n, m in sc.model.named_modules() if n.endswith(("language_model.layers", "text_model.layers")))
    STYPES = ["s2cs", "s2sc", "s0", "sf"]

    def qpos(prompt_text, ids_b):
        chat = sc.chat_text(prompt_text, True)
        tail = chat[chat.index(prompt_text):]
        s = prompt_text.index(QSTART)
        enc = sc.tok(tail, add_special_tokens=False, return_offsets_mapping=True)
        tids, offs = enc["input_ids"], enc["offset_mapping"]
        base = len(ids_b) - len(tids)
        assert ids_b[base:] == tids
        pos = [base + i for i, (x, y) in enumerate(offs) if y > s and y > x]
        assert pos and pos[-1] == len(ids_b) - 1
        return pos

    STORE, HANDLES = {}, []

    def clear():
        for h in HANDLES:
            h.remove()
        HANDLES.clear()

    def run(items, ovl_imgs, opts, capture=None, patch=None):
        """capture: (layers, store_key); patch: (layer, vecs)."""
        state = {}

        def pre(enc, texts):
            rows = [enc["input_ids"][b].tolist() for b in range(enc["input_ids"].shape[0])]
            pos = [qpos(it["prompt"], r) for it, r in zip(items, rows)]
            state["ids"] = [[r[p] for p in pp] for r, pp in zip(rows, pos)]
            if capture:
                layers, key = capture
                STORE[key] = {l: [None] * len(items) for l in layers}

                def mk(l):
                    def fn(mod, args):
                        for b, pp in enumerate(pos):
                            STORE[key][l][b] = args[0][b, pp].detach().clone()
                    return fn
                HANDLES.extend(LAYER_MODS[l].register_forward_pre_hook(mk(l)) for l in layers)
            if patch:
                layer, vecs, want_ids = patch
                assert state["ids"] == want_ids, "source and target question tokens differ"

                def fn(mod, args):
                    h = args[0].clone()
                    for b, pp in enumerate(pos):
                        h[b, pp] = vecs[b].to(h.dtype)
                    state["n"] = state.get("n", 0) + 1
                    return (h,) + tuple(args[1:])
                HANDLES.append(LAYER_MODS[layer].register_forward_pre_hook(fn))
        try:
            res, _ = sc.score_pairs(list(zip(ovl_imgs, [it["prompt"] for it in items])), [None] * len(items), opts,
                                    [it["target"] for it in items], list(range(len(items))), use_vis_cache=False,
                                    pre_forward=pre)
        finally:
            clear()
        if patch:
            assert state.get("n") == 1
        return res, state["ids"]

    GR = groups(lo, hi)
    if a.limit:
        GR = GR[:a.limit]
    print(f"{a.model} P23 arm G: {len(GR)} target groups; layers {LAYERS}, L* {LSTAR}", flush=True)
    with open(out_path, "w") as fh:
        for i in range(0, len(GR), a.bs):
            gb = GR[i:i + a.bs]
            sres, sids = {}, {}
            for st in STYPES:
                its = [g["src"][st] for g in gb]
                sres[st], sids[st] = run(its, [image(x["grid"], x["arr"]) for x in its], [x["opts"] for x in its],
                                         capture=(LAYERS, st))
            for ov in ("aligned", "permuted"):
                its = [g["target"][ov] for g in gb]
                imgs = [image(x["grid"], x["arr"]) for x in its]
                opts = [x["opts"] for x in its]
                rn, nids = run(its, imgs, opts, capture=([0, LSTAR], "self"))
                jobs = [("none", None)] + [(st, l) for st in STYPES for l in (LAYERS if ov == "aligned" else [LSTAR])] + \
                       [("self", LSTAR)]
                for st, layer in jobs:
                    if st == "none":
                        res = rn
                    elif st == "self":
                        res, _ = run(its, imgs, opts, patch=(layer, STORE["self"][layer], nids))
                    else:
                        res, _ = run(its, imgs, opts, patch=(layer, STORE[st][layer], sids[st]))
                    for b, (gr, r) in enumerate(zip(gb, res)):
                        T = grid(gr["T"])
                        x = its[b]
                        rl = gr["roles"]
                        pos_of = {v: k for k, v in x["arr"].items()}
                        addr = {"sf": "q", "s0": "b", "s2cs": "m", "s2sc": "m"}.get(st, "q")
                        src_pos = rl[addr]                       # the source's addressed position
                        name_pos = pos_of[gr["src"]["sf"]["arr"][src_pos]] if st in STYPES else x["own_pos"]
                        row = dict(id=f"{gr['key']}|{ov}|{st}|{layer}", model=a.model, pair=gr["pair"], dir=gr["dir"],
                                   t=gr["t"], feat=gr["feat"], overlay=ov, stype=st, layer=layer, lstar=LSTAR,
                                   target=x["target"], pred=r["pred"], correct=r["correct"], option_mass=r["option_mass"],
                                   at_src_pos=r["pred"] == value(T, src_pos, gr["feat"]),
                                   at_name_pos=r["pred"] == value(T, name_pos, gr["feat"]),
                                   src_pos=src_pos, name_pos=name_pos, own_pos=x["own_pos"], roles=rl, sig=gr["sig"],
                                   vals=[value(T, k, gr["feat"]) for k in range(9)])
                        if st in STYPES:
                            sp = sres[st][b]["pred"]
                            row.update(s_pred=sp, s_correct=sres[st][b]["correct"], at_content=r["pred"] == sp)
                        if st == "self":
                            row.update(same_as_none=r["pred"] == rn[b]["pred"],
                                       max_abs_score_diff=max(abs(r["scores"][k] - rn[b]["scores"][k]) for k in r["scores"]))
                        fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"groups {i + len(gb)}/{len(GR)}: {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)
