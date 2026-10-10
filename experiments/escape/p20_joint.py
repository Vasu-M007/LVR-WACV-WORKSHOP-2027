"""P20a (PREREG amendment 31): is P17's joint-answer failure a property of the answer interface?

P17's whole-tile question (LJ) offered six tiles while its feature questions offered nine codes per feature, so the gap
between "both features right" and "the whole tile right" mixed composition with the answer interface. Here every
question about an item uses ONE candidate set: the three cells named in the item (q, b, c) give three colours and three
shapes; the joint question lists all nine colour-shape combinations, each feature question lists the same three values.
Feature grids, code-free labelled lines and images as P17 (fresh grids; triples from seed "p20trip-<grid>").
Sequences (one operation; operation sentences as P17):
  RB    no operation (readback of an existing combination)
  E2    "The tile in the q cell changes: its color is now <colour of b> and its shape is now a <shape of c>."
        (explicit new combination: no retrieval, the burden of a novel joint answer)
  S0    whole copy from b                       S1c / S1s  colour / shape copy from b
  S2cs / S2sc  colour from b and shape from c   X2cs / X2sc  colour exchange q-b and shape exchange q-c (both orders)
  O2    whole-tile swaps (q, b) then (q, c)
Questions: J (joint: one letter among nine "<colour> <shape>" codes), C (colour: one letter among three), S (shape: one
letter among three); letters and listing order drawn per item and question (seed "p20code-..."). Conditions L (labelled
text) and A (image).
Usage: python experiments/escape/p20_joint.py --model internvl3.5-8b --prefix "Answer: **" --grids 1800-1819 --exp p20a_dev
Writes results/<model>/<exp>.jsonl."""
import argparse
import json
import os
import random
import time

from experiments.escape.feature_swap import render
from experiments.escape.p17_split import HEAD, grid, ops_for, run_ops
from gridsim.grid import CODE_POOL
from gridsim.swaps import NAMES

SEQS = ["RB", "E2", "S0", "S1c", "S1s", "S2cs", "S2sc", "X2cs", "X2sc", "O2"]
QTYPES = ["J", "C", "S"]


def article(w):
    return "an" if w[0] in "aeiou" else "a"


def triples20(g):
    rng = random.Random(f"p20trip-{g}")
    return [tuple(rng.sample(range(9), 3)) for _ in range(3)]   # (q, b, c)


def item(G, t, tri, seq, qtype, cond):
    q, b, c = tri
    cols, shapes = G["cols"], G["shapes"]
    if seq == "RB":
        ops, fin = [], (cols[q], shapes[q])
    elif seq == "E2":
        ops = [("set", None, f"The tile in the {NAMES[q]} cell changes: its color is now {cols[b]} and its shape is now "
                             f"{article(shapes[c])} {shapes[c]}.")]
        fin = (cols[b], shapes[c])
    else:
        ops = ops_for(seq, q, b, c, None, None)
        st = run_ops(G, q, ops)
        fin = (st["color"][q], st["shape"][q])
    cvals = [cols[q], cols[b], cols[c]]
    svals = [shapes[q], shapes[b], shapes[c]]
    rng = random.Random(f"p20code-{G['g']}-{t}-{seq}-{qtype}-{cond}")
    if qtype == "J":
        cands = [(x, y) for x in cvals for y in svals]
        rng.shuffle(cands)
        letters = rng.sample(CODE_POOL, 9)
        opts = {l: f"{x} {y}" for l, (x, y) in zip(letters, cands)}
        codeline = "Tile codes: " + ", ".join(f"{v} = {l}" for l, v in opts.items()) + "."
        what, target = "the tile", f"{fin[0]} {fin[1]}"
    else:
        feat = "color" if qtype == "C" else "shape"
        vals = cvals[:] if qtype == "C" else svals[:]
        rng.shuffle(vals)
        letters = rng.sample(CODE_POOL, 3)
        opts = dict(zip(letters, vals))
        codeline = ("Color codes: " if qtype == "C" else "Shape codes: ") + ", ".join(f"{v} = {l}" for l, v in opts.items()) + "."
        what, target = f"the {feat} of the tile", fin[0] if qtype == "C" else fin[1]
    lab = "\n".join(f"{NAMES[k]}: {cols[k]} {shapes[k]}" for k in range(9))
    head = HEAD["A"] if cond == "A" else HEAD["L"] + [lab]
    if ops:
        steps = "\n".join(f"{i + 1}. {txt}" for i, (_, _, txt) in enumerate(ops))
        body = ["Apply the following operations to the grid, in order.", steps, codeline,
                f"After all the operations, what is the code of {what} in the {NAMES[q]} cell? Answer with one letter."]
    else:
        body = [codeline, f"What is the code of {what} in the {NAMES[q]} cell? Answer with one letter."]
    return dict(id=f"p20a|{cond}|{G['g']}|{t}|{seq}|{qtype}", cond=cond, grid=G["g"], t=t, seq=seq, qtype=qtype,
                q=q, b=b, c=c, target=target, final=list(fin), cvals=cvals, svals=svals, opts=opts,
                prompt="\n".join(head + body))


def build(lo, hi, conds):
    out = []
    for g in range(lo, hi + 1):
        G = grid(g)
        for t, tri in enumerate(triples20(g)):
            for seq in SEQS:
                for qt in QTYPES:
                    for cond in conds:
                        out.append(item(G, t, tri, seq, qt, cond))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--grids", required=True)
    ap.add_argument("--conds", nargs="+", default=["L", "A"])
    ap.add_argument("--exp", default="p20a_dev")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N items per condition")
    a = ap.parse_args()
    from gridsim.harness import Scorer
    sc = Scorer(a.model, answer_prefix=a.prefix)
    lo, hi = map(int, a.grids.split("-"))
    items = build(lo, hi, a.conds)
    out = f"results/{a.model}/{a.exp}{'_smoke' if a.limit else ''}.jsonl"
    done = set()
    if os.path.exists(out) and not a.limit:
        done = {json.loads(l)["id"] for l in open(out)}
    items = [it for it in items if it["id"] not in done]
    if a.limit:
        seen, keep = {}, []
        for it in items:
            seen[it["cond"]] = seen.get(it["cond"], 0) + 1
            if seen[it["cond"]] <= a.limit:
                keep.append(it)
        items = keep
    imgs = {}

    def image(g):
        if g not in imgs:
            G = grid(g)
            imgs[g] = render(G["cols"], G["shapes"], sc.family)
        return imgs[g]
    t0 = time.time()
    print(f"{a.model} P20a: {len(items)} items to score ({len(done)} already done)", flush=True)
    with open(out, "w" if a.limit else "a") as fh:
        for cond in a.conds:
            sub = [it for it in items if it["cond"] == cond]
            for i in range(0, len(sub), a.bs):
                ch = sub[i:i + a.bs]
                pairs = [(image(it["grid"]) if cond == "A" else None, it["prompt"]) for it in ch]
                res, _ = sc.score_pairs(pairs, [None] * len(ch), [it["opts"] for it in ch], [it["target"] for it in ch],
                                        [it["id"] for it in ch], use_vis_cache=False)
                for it, r in zip(ch, res):
                    row = {k: it[k] for k in ("id", "cond", "grid", "t", "seq", "qtype", "q", "b", "c", "target", "final",
                                              "cvals", "svals", "opts")}
                    row.update(model=a.model, pred=r["pred"], correct=r["correct"], option_mass=r["option_mass"],
                               scores={k: round(v, 4) for k, v in r["scores"].items()})
                    fh.write(json.dumps(row) + "\n")
                fh.flush()
            print(f"done {cond}: {len(sub)} items, {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)
