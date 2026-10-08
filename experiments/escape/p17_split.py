"""P17 (PREREG amendment 29): one source per object, or one source per feature?

Feature grids as in P15/P16 (nine colours x nine shapes, each a permutation per grid; labelled text "top-left: red
circle" or image; one letter code book per feature). Per grid, three random triples of distinct cells (q, b, c) with a
disjoint pair (d, e) (seed "p17trip-<grid>"). Every item asks one feature (colour or shape) of the tile in q.

Family S, one operation (a copy; q's sources stay unchanged):
  S0   "The tile in the q cell takes the color and the shape of the tile in the b cell."           (positive control)
  S1c  "The tile in the q cell takes the color of the tile in the b cell; its shape does not change."   (and S1s)
  S2cs "The tile in the q cell takes the color of the tile in the b cell and the shape of the tile in the c cell."
  S2sc the same with the shape clause first. In both, colour comes from b and shape from c.
Family X, two exchanges:
  X2cs "1. Swap the colors of the tiles in q and b; ... 2. Swap the shapes of the tiles in q and c; ..." (and X2sc,
       shape exchange first). Final q = (colour of b, shape of c), as in S2.
  X1d  one one-feature exchange of q and b plus a whole-tile swap of d and e, the distractor first or last
       (length-matched over-update baseline).
  O2   whole-tile swaps of q and b, then q and c (composition positive control; final q = c's tile).
M0 mention only ("Compare the tiles in the b, c and q cells; nothing changes.").
Conditions: L labelled text, A image (families S, X, M0), LQ labelled text with the question "the <feature> in the q
cell" (S1, S2), LJ labelled text with one whole-tile answer among six tiles (q, b, c, the conjunction (colour b, shape
c), the reverse conjunction (colour c, shape b), d) after S0, S2, X2, O2. Readback of both features of all cells (L, A)
and, in images, with the image of another grid (AO: answers should follow the image shown).
Boxes (--sets): four boxes, one object each with a colour and a kind (P15 boxes format); S0, S1c, S1k, S2ck, S2kc and
readback, with box q taking from boxes b and c.
--written: 40 S2 items (labelled text) answered after written reasoning (greedy, <= 600 new tokens; no prefill).

Rows carry every original value of the queried feature (vals), so all outcomes are rebuilt from the row.
Usage: python experiments/escape/p17_split.py --model internvl3.5-8b --prefix "Answer: **" --grids 0-19 --exp p17_pilot"""
import argparse
import json
import os
import random
import re
import time

import torch

from experiments.escape.feature_swap import COLS, OPTXT, SHAPES, render
from experiments.escape import boxes_swap
from gridsim.grid import CODE_POOL
from gridsim.items import grid_colours
from gridsim.swaps import NAMES

FEATS = ("color", "shape")
OTHER = {"color": "shape", "shape": "color"}
HEAD = {"L": ["Here is a 3x3 grid of tiles; each tile shows one colored shape:"],
        "A": ["The image shows a 3x3 grid of tiles; each tile shows one colored shape."]}


def grid(g):
    """Colours, shapes and code books exactly as feature_swap.py / p16_interchange.py build them."""
    cols = grid_colours(g)
    shapes = SHAPES[:]
    random.Random(f"fshape-{g}").shuffle(shapes)
    rng = random.Random(f"fcode-{g}")
    codes = rng.sample(CODE_POOL, 18)
    ccode, scode = dict(zip(COLS, codes[:9])), dict(zip(SHAPES, codes[9:]))
    corder, sorder = COLS[:], SHAPES[:]
    rng.shuffle(corder)
    rng.shuffle(sorder)
    return dict(g=g, cols=cols, shapes=shapes, cb={"color": ccode, "shape": scode},
                order={"color": corder, "shape": sorder})


def triples(g):
    rng = random.Random(f"p17trip-{g}")
    return [tuple(rng.sample(range(9), 5)) for _ in range(3)]   # (q, b, c, d, e)


def copy_text(q, src, first):
    """src: {feature: cell}; first: the feature whose clause comes first when both are copied."""
    Q = NAMES[q]
    if len(src) == 2 and src["color"] == src["shape"]:
        return f"The tile in the {Q} cell takes the color and the shape of the tile in the {NAMES[src['color']]} cell."
    if len(src) == 1:
        (f, s), = src.items()
        return f"The tile in the {Q} cell takes the {f} of the tile in the {NAMES[s]} cell; its {OTHER[f]} does not change."
    f2 = OTHER[first]
    return (f"The tile in the {Q} cell takes the {first} of the tile in the {NAMES[src[first]]} cell and the {f2} of "
            f"the tile in the {NAMES[src[f2]]} cell.")


XOP = {"obj": "obj", "color": "col", "shape": "shp"}


def ops_for(seq_id, q, b, c, d, e):
    """[(kind, args, text)] for one sequence id."""
    pr = lambda x, y: tuple(sorted((x, y)))
    xt = lambda k, x, y: OPTXT[XOP[k]].format(NAMES[pr(x, y)[0]], NAMES[pr(x, y)[1]])
    if seq_id == "S0":
        return [("copy", {"color": b, "shape": b}, copy_text(q, {"color": b, "shape": b}, "color"))]
    if seq_id in ("S1c", "S1s"):
        f = "color" if seq_id == "S1c" else "shape"
        return [("copy", {f: b}, copy_text(q, {f: b}, f))]
    if seq_id in ("S2cs", "S2sc"):
        src = {"color": b, "shape": c}
        return [("copy", src, copy_text(q, src, "color" if seq_id == "S2cs" else "shape"))]
    if seq_id in ("X2cs", "X2sc"):
        a1, a2 = (("color", b), ("shape", c)) if seq_id == "X2cs" else (("shape", c), ("color", b))
        return [("xchg", (a1[0], q, a1[1]), xt(a1[0], q, a1[1])), ("xchg", (a2[0], q, a2[1]), xt(a2[0], q, a2[1]))]
    if seq_id.startswith("X1d"):   # X1d_<feature>_<distractor position>
        _, f, pos = seq_id.split("_")
        ex, ds = ("xchg", (f, q, b), xt(f, q, b)), ("xchg", ("obj", d, e), xt("obj", d, e))
        return [ds, ex] if pos == "first" else [ex, ds]
    if seq_id == "O2":
        return [("xchg", ("obj", q, b), xt("obj", q, b)), ("xchg", ("obj", q, c), xt("obj", q, c))]
    if seq_id.startswith("W_"):   # interchange targets and controls: one whole-tile swap of cells x and y
        x, y = map(int, seq_id[2:].split("_"))
        return [("xchg", ("obj", x, y), xt("obj", x, y))]
    if seq_id == "M0":
        x, y, z = sorted((q, b, c))
        return [("none", None, f"Compare the tiles in the {NAMES[x]}, {NAMES[y]} and {NAMES[z]} cells; nothing changes.")]
    raise ValueError(seq_id)


def run_ops(G, q, ops):
    st = {"color": G["cols"][:], "shape": G["shapes"][:]}
    for kind, args, _ in ops:
        if kind == "copy":
            new = {f: st[f][s] for f, s in args.items()}
            for f, v in new.items():
                st[f][q] = v
        elif kind == "xchg":
            k, x, y = args
            for f in (FEATS if k == "obj" else (k,)):
                st[f][x], st[f][y] = st[f][y], st[f][x]
    return st


SEQS = {"S": ["S0", "S1c", "S1s", "S2cs", "S2sc"],
        "X": ["X2cs", "X2sc", "X1d_color_first", "X1d_color_last", "X1d_shape_first", "X1d_shape_last", "O2"],
        "M": ["M0"]}
JOINT_SEQS = ["S0", "S2cs", "S2sc", "X2cs", "X2sc", "O2"]


def family_of(seq_id):
    if seq_id.startswith("W_"):
        return "W"
    return seq_id[:2] if seq_id[:2] in ("S0", "S1", "S2", "X2", "O2", "M0") else "X1d"


def grid_item(G, t, tri, seq_id, feat, cond):
    """One grid item; cond in L, A, LQ (alternative question), LJ (whole-tile answer; feat is ignored)."""
    q, b, c, d, e = tri
    ops = ops_for(seq_id, q, b, c, d, e)
    fin = run_ops(G, q, ops)
    lab = "\n".join(f"{NAMES[k]}: {G['cols'][k]} {G['shapes'][k]}" for k in range(9))
    head = HEAD["A"] if cond == "A" else HEAD["L"] + [lab]
    steps = "\n".join(f"{i + 1}. {txt}" for i, (_, _, txt) in enumerate(ops))
    if cond == "LJ":
        tiles = {"q": (G["cols"][q], G["shapes"][q]), "b": (G["cols"][b], G["shapes"][b]),
                 "c": (G["cols"][c], G["shapes"][c]), "conj": (G["cols"][b], G["shapes"][c]),
                 "rev": (G["cols"][c], G["shapes"][b]), "d": (G["cols"][d], G["shapes"][d])}
        rng = random.Random(f"p17joint-{G['g']}-{t}-{seq_id}")
        letters = rng.sample(CODE_POOL, 6)
        labels = list(tiles)
        rng.shuffle(labels)
        codeline = "Tile codes: " + ", ".join(f"{tiles[l][0]} {tiles[l][1]} = {x}" for l, x in zip(labels, letters)) + "."
        ques = f"After all the operations, what is the code of the tile in the {NAMES[q]} cell? Answer with one letter."
        final = (fin["color"][q], fin["shape"][q])
        target = next(l for l in labels if tiles[l] == final)
        return dict(id=f"grid|LJ|{G['g']}|{t}|{seq_id}|tile", task="grid", cond="LJ", grid=G["g"], t=t, seq=seq_id,
                    family=family_of(seq_id), feat="tile", q=q, b=b, c=c, d=d, e=e, target=target, vals=None,
                    image=None, prompt="\n".join(head + ["Apply the following operations to the grid, in order.", steps,
                                                         codeline, ques]),
                    opts=dict(zip(letters, labels)))
    cb, order = G["cb"][feat], G["order"][feat]
    codeline = ("Color codes: " if feat == "color" else "Shape codes: ") + ", ".join(f"{x} = {cb[x]}" for x in order) + "."
    what = f"the {feat} in the {NAMES[q]} cell" if cond == "LQ" else f"the {feat} of the tile in the {NAMES[q]} cell"
    ques = f"After all the operations, what is the code of {what}? Answer with one letter."
    vals = G["cols"] if feat == "color" else G["shapes"]
    return dict(id=f"grid|{cond}|{G['g']}|{t}|{seq_id}|{feat}", task="grid", cond=cond, grid=G["g"], t=t, seq=seq_id,
                family=family_of(seq_id), feat=feat, q=q, b=b, c=c, d=d, e=e, target=fin[feat][q], vals=vals,
                image="own" if cond == "A" else None,
                prompt="\n".join(head + ["Apply the following operations to the grid, in order.", steps, codeline, ques]),
                opts={cb[x]: x for x in order})


def readback_item(G, q, feat, cond, img_grid=None):
    """cond L or A (own image) or AO (the image of grid img_grid: the target is that grid's value)."""
    cb, order = G["cb"][feat], G["order"][feat]
    codeline = ("Color codes: " if feat == "color" else "Shape codes: ") + ", ".join(f"{x} = {cb[x]}" for x in order) + "."
    lab = "\n".join(f"{NAMES[k]}: {G['cols'][k]} {G['shapes'][k]}" for k in range(9))
    head = HEAD["L"] + [lab] if cond == "L" else HEAD["A"]
    shown = grid(img_grid) if cond == "AO" else G
    vals = shown["cols"] if feat == "color" else shown["shapes"]
    return dict(id=f"grid|{cond}|{G['g']}|rb|{q}|{feat}", task="grid", cond=cond, grid=G["g"], t=None, seq="RB",
                family="RB", feat=feat, q=q, b=None, c=None, d=None, e=None, target=vals[q], vals=vals,
                image=None if cond == "L" else ("own" if cond == "A" else img_grid),
                prompt="\n".join(head + [codeline, f"What is the code of the {feat} of the tile in the {NAMES[q]} cell? "
                                                   "Answer with one letter."]),
                opts={cb[x]: x for x in order})


BOX_SEQ = {"S0": ("color and the kind", None), "S1c": ("color", "its kind does not change"),
           "S1k": ("kind", "its color does not change")}


def box_items(s):
    rng = random.Random(f"boxes-{s}")   # the P15 boxes construction (values and code books)
    cols, kinds = rng.sample(boxes_swap.COLS, 4), rng.sample(boxes_swap.KINDS, 4)
    codes = rng.sample(CODE_POOL, 18)
    ccode, kcode = dict(zip(boxes_swap.COLS, codes[:9])), dict(zip(boxes_swap.KINDS, codes[9:]))
    corder, korder = boxes_swap.COLS[:], boxes_swap.KINDS[:]
    rng.shuffle(corder)
    rng.shuffle(korder)
    q, b, c, d = random.Random(f"p17box-{s}").sample(range(4), 4)
    B = boxes_swap.BOXES
    intro = "\n".join(f"Box {B[i]} contains a {cols[i]} {kinds[i]}." for i in range(4))
    out = []
    seqs = {"S0": f"The object in box {B[q]} takes the color and the kind of the object in box {B[b]}.",
            "S1c": f"The object in box {B[q]} takes the color of the object in box {B[b]}; its kind does not change.",
            "S1k": f"The object in box {B[q]} takes the kind of the object in box {B[b]}; its color does not change.",
            "S2ck": f"The object in box {B[q]} takes the color of the object in box {B[b]} and the kind of the object in box {B[c]}.",
            "S2kc": f"The object in box {B[q]} takes the kind of the object in box {B[c]} and the color of the object in box {B[b]}."}
    fin = {"S0": (b, b), "S1c": (b, q), "S1k": (q, b), "S2ck": (b, c), "S2kc": (b, c)}
    for seq_id in list(seqs) + ["RB"]:
        for feat in ("color", "kind"):
            cb, order = (ccode, corder) if feat == "color" else (kcode, korder)
            vals = cols if feat == "color" else kinds
            codeline = ("Color codes: " if feat == "color" else "Object codes: ") + ", ".join(f"{v} = {cb[v]}" for v in order) + "."
            what = "the color of the object" if feat == "color" else "the kind of object"
            lines = ["There are four boxes, each containing one object:", intro]
            qs = [q] if seq_id != "RB" else range(4)
            for qq in qs:
                if seq_id == "RB":
                    target = vals[qq]
                    ques = f"What is the code of {what} in box {B[qq]}? Answer with one letter."
                    p = "\n".join(lines + [codeline, ques])
                else:
                    target = vals[fin[seq_id][0 if feat == "color" else 1]]
                    ques = f"After all the operations, what is the code of {what} in box {B[q]}? Answer with one letter."
                    p = "\n".join(lines + ["Then the following operations happen, in order:", "1. " + seqs[seq_id], codeline, ques])
                fam = "RB" if seq_id == "RB" else seq_id[:2]
                out.append(dict(id=f"boxes|B|{s}|{seq_id}|{qq}|{feat}", task="boxes", cond="B", grid=s, t=None, seq=seq_id,
                                family=fam, feat=feat, q=qq, b=b, c=c, d=d, e=None, target=target, vals=vals,
                                image=None, prompt=p, opts={cb[v]: v for v in order}))
    return out


def parse(txt, letters):
    hits = re.findall(r"(?=Answer:\s*[\*\"']*\s*([A-Z])\b)", txt)
    hits = [h for h in hits if h in letters]
    return hits[-1] if hits else None


def build(a):
    items = []
    if a.grids:
        lo, hi = map(int, a.grids.split("-"))
        for g in range(lo, hi + 1):
            G = grid(g)
            for t, tri in enumerate(triples(g)):
                for fam in a.families:
                    for seq_id in SEQS[fam]:
                        for feat in FEATS:
                            for cond in a.conds:
                                if cond in ("L", "A"):
                                    items.append(grid_item(G, t, tri, seq_id, feat, cond))
                                elif cond == "LQ" and seq_id[:2] in ("S1", "S2"):
                                    items.append(grid_item(G, t, tri, seq_id, feat, "LQ"))
                        if "LJ" in a.conds and seq_id in JOINT_SEQS:
                            items.append(grid_item(G, t, tri, seq_id, None, "LJ"))
            if not a.no_readback:
                for q in range(9):
                    for feat in FEATS:
                        for cond in a.conds:
                            if cond in ("L", "A"):
                                items.append(readback_item(G, q, feat, cond))
                        if "A" in a.conds:   # another grid's image: half way through the block
                            items.append(readback_item(G, q, feat, "AO", img_grid=lo + (g - lo + (hi - lo + 1) // 2) % (hi - lo + 1)))
    if a.sets:
        lo, hi = map(int, a.sets.split("-"))
        for s in range(lo, hi + 1):
            items += box_items(s)
    return items


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--grids", default="")
    ap.add_argument("--sets", default="")
    ap.add_argument("--families", nargs="+", default=["S", "X", "M"])
    ap.add_argument("--conds", nargs="+", default=["L", "A", "LQ", "LJ"])
    ap.add_argument("--no_readback", action="store_true")
    ap.add_argument("--written", type=int, default=0, help="number of S2 items answered with written reasoning")
    ap.add_argument("--max_new", type=int, default=600)
    ap.add_argument("--exp", default="p17_pilot")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N items per condition")
    a = ap.parse_args()
    from gridsim.harness import Scorer
    sc = Scorer(a.model, answer_prefix=a.prefix)
    os.makedirs(f"results/{a.model}", exist_ok=True)
    t0 = time.time()

    if a.written:   # written reasoning on S2 items, labelled text
        lo, hi = map(int, a.grids.split("-"))
        pool = [grid_item(grid(g), t, tri, sq, f, "L") for g in range(lo, hi + 1) for t, tri in enumerate(triples(g))
                for sq in ("S2cs", "S2sc") for f in FEATS]
        rng = random.Random("p17written")
        sample = []
        for sq in ("S2cs", "S2sc"):
            for f in FEATS:
                sample += rng.sample([x for x in pool if x["seq"] == sq and x["feat"] == f], a.written // 4)
        out = f"results/{a.model}/{a.exp}_written.jsonl"
        sc.answer_prefix = None
        with open(out, "w") as fh:
            for i in range(0, len(sample), 8):
                ch = sample[i:i + 8]
                texts = [sc.chat_text(x["prompt"].replace("Answer with one letter.",
                                                          "Think step by step, then finish with 'Answer: <letter>'."), False)
                         for x in ch]
                enc = sc.processor(text=texts, padding=True, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    gen = sc.model.generate(**enc, max_new_tokens=a.max_new, do_sample=False)
                for x, gt in zip(ch, gen):
                    new = gt[enc["input_ids"].shape[1]:]
                    txt = sc.tok.decode(new, skip_special_tokens=True)
                    code = parse(txt, set(x["opts"]))
                    pred = x["opts"].get(code)
                    row = {k: x[k] for k in ("id", "task", "cond", "grid", "t", "seq", "family", "feat", "q", "b", "c",
                                             "d", "e", "target", "vals")}
                    row.update(cond="W", pred=pred, correct=pred == x["target"], parsed=code is not None, text=txt,
                               n_gen=int((new != sc.tok.pad_token_id).sum()))
                    fh.write(json.dumps(row) + "\n")
                print(f"written {i + len(ch)}/{len(sample)}: {time.time() - t0:.0f} s", flush=True)
        print("DONE", flush=True)
        raise SystemExit

    items = build(a)
    out = f"results/{a.model}/{a.exp}.jsonl"
    done = set()
    if os.path.exists(out) and not a.limit:
        done = {json.loads(l)["id"] for l in open(out)}
    items = [it for it in items if it["id"] not in done]
    if a.limit:
        keep, seen = [], {}
        for it in items:
            seen[it["cond"]] = seen.get(it["cond"], 0) + 1
            if seen[it["cond"]] <= a.limit:
                keep.append(it)
        items = keep
        out = f"results/{a.model}/{a.exp}_smoke.jsonl"
    imgs = {}

    def image(it):
        key = (it["grid"], it["image"])
        if key not in imgs:
            G = grid(it["grid"] if it["image"] == "own" else it["image"])
            imgs[key] = render(G["cols"], G["shapes"], sc.family)
        return imgs[key]
    print(f"{a.model} P17: {len(items)} items to score ({len(done)} already done)", flush=True)
    with open(out, "w" if a.limit else "a") as fh:
        for has_img in (False, True):
            sub = [it for it in items if (it["image"] is not None) == has_img]
            for i in range(0, len(sub), a.bs):
                ch = sub[i:i + a.bs]
                pairs = [(image(it) if has_img else None, it["prompt"]) for it in ch]
                res, _ = sc.score_pairs(pairs, [None] * len(ch), [it["opts"] for it in ch], [it["target"] for it in ch],
                                        [it["id"] for it in ch], use_vis_cache=False)
                for it, r in zip(ch, res):
                    row = {k: it[k] for k in ("id", "task", "cond", "grid", "t", "seq", "family", "feat", "q", "b", "c",
                                              "d", "e", "target", "vals", "image")}
                    row.update(model=a.model, pred=r["pred"], correct=r["correct"], option_mass=r["option_mass"],
                               top_token=r["top_token"],
                               ans_cell=(it["vals"].index(r["pred"]) if it["vals"] and r["pred"] in it["vals"] else None))
                    fh.write(json.dumps(row) + "\n")
                fh.flush()
            print(f"done {'image' if has_img else 'text'}: {len(sub)} items, {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)
