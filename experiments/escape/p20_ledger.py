"""P20b (PREREG amendment 31): does a feature-wise provenance ledger repair collateral errors beyond ordinary reasoning?

Items: feature grids as P17 (fresh grids), one tile asked as a whole (colour and shape) after a history of operations on
four cells (q and three others, seed "p20cells-<grid>-<t>"). Operation sentences are P17's: whole-tile swaps, one-feature
exchanges, whole / one-feature / split copies. Three items per grid, one per final-provenance stratum of q:
  partial  one feature of q keeps its own value, the other comes from another cell (collateral errors measurable)
  whole    both features come from the same other cell
  split    colour and shape come from two different other cells (a new combination)
Histories have --nops operations (3 primary, 1 secondary), drawn with rejection (seed "p20ops-...") so that q takes part
in at least two operations (all, for one operation) and the stratum is met; the ground truth comes from
analysis/provenance.py (the independent executor). The answer is one letter among the 16 combinations of the four
cells' colours and shapes (letters and listing order per item). Conditions A (image, primary) and L (labelled text).
Development (10-11 Oct): at 256 new tokens every generating arm of InternVL hit the limit (it restates the grid after
each step), so the budget is 1024 for every generating arm; the "direct" arm is dropped (InternVL ignored its one-line
format and reasoned anyway, duplicating cot); defaults are now the image condition and 3-operation histories.
Arms (identical items; generation greedy, <= --max_new tokens for every generating arm):
  silent   one-letter answer scored at the answer position (the paper's protocol; prefill)
  direct   "Answer in exactly this form: 'Color: <color>. Shape: <shape>. Answer: <letter>'" (format only)
  cot      "Think step by step, then finish with 'Answer: <letter>'." (generic reasoning; P17's wording)
  ledger   the feature-wise provenance ledger (LEDGER below)
  oracle   ORACLE: the correct source cell of each feature is stated; one letter scored (diagnoses read-out; never a
           method score)
Usage: python experiments/escape/p20_ledger.py --model internvl3.5-8b --prefix "Answer: **" --grids 1820-1839 --exp p20b_dev
Writes results/<model>/<exp>.jsonl (one row per item x arm)."""
import argparse
import json
import os
import random
import re
import time

from analysis.provenance import GRID_CELLS, run as prov_run
from experiments.escape.feature_swap import OPTXT, render
from experiments.escape.p17_split import HEAD, grid
from gridsim.grid import CODE_POOL
from gridsim.swaps import NAMES

ARMS = ["silent", "direct", "cot", "ledger", "oracle"]
STRATA = ["partial", "whole", "split"]
LEDGER = ("Work it out with a ledger, one feature at a time. Go through the operations in order. After each operation, "
          "write one line for every cell whose tile it changes, in the form '<cell>: color from <cell>, shape from "
          "<cell>', naming the cells whose STARTING color and STARTING shape that tile now has. A feature that an "
          "operation does not change keeps its previous entry; a cell not yet changed has its own starting color and "
          "shape. After the last operation, take the {Q} cell's entry, look up those starting values in the grid, and "
          "finish with 'Answer: <letter>'.")
DIRECT = "Answer in exactly this form: 'Color: <color>. Shape: <shape>. Answer: <letter>'."
COT = "Think step by step, then finish with 'Answer: <letter>'."


def op_text(op):
    k = op[0]
    if k == "xo":
        x, y = sorted(op[1:])
        return OPTXT["obj"].format(NAMES[x], NAMES[y])
    if k == "xf":
        f, x, y = op[1], *sorted(op[2:])
        return OPTXT["col" if f == "color" else "shp"].format(NAMES[x], NAMES[y])
    dst, fmap = op[1], op[2]
    if len(fmap) == 2 and fmap["color"] == fmap["shape"]:
        return f"The tile in the {NAMES[dst]} cell takes the color and the shape of the tile in the {NAMES[fmap['color']]} cell."
    if len(fmap) == 1:
        (f, s), = fmap.items()
        o = "shape" if f == "color" else "color"
        return f"The tile in the {NAMES[dst]} cell takes the {f} of the tile in the {NAMES[s]} cell; its {o} does not change."
    return (f"The tile in the {NAMES[dst]} cell takes the color of the tile in the {NAMES[fmap['color']]} cell and the "
            f"shape of the tile in the {NAMES[fmap['shape']]} cell.")


def random_op(rng, cells, q, must_q):
    kind = rng.choice(["xo", "xf", "xf", "copy_whole", "copy_one", "copy_one", "split"])
    others = [c for c in cells if c != q]
    if kind in ("xo", "xf"):
        x = q if must_q else rng.choice(cells)
        y = rng.choice([c for c in cells if c != x])
        return ("xo", x, y) if kind == "xo" else ("xf", rng.choice(["color", "shape"]), x, y)
    dst = q if must_q else rng.choice(cells)
    pool = [c for c in cells if c != dst]
    if kind == "copy_whole":
        s = rng.choice(pool)
        return ("copy", dst, {"color": s, "shape": s})
    if kind == "copy_one":
        return ("copy", dst, {rng.choice(["color", "shape"]): rng.choice(pool)})
    s1, s2 = rng.sample(pool, 2)
    return ("copy", dst, {"color": s1, "shape": s2})


def stratum(src, q):
    cc, sc = src[(q, "color")][0], src[(q, "shape")][0]
    if cc == q and sc == q:
        return "unchanged"
    if cc == q or sc == q:
        return "partial"
    return "whole" if cc == sc else "split"


def make_item(g, t, nops):
    G = grid(g)
    cells = random.Random(f"p20cells-{g}-{t}").sample(range(9), 4)
    q = cells[0]
    want = STRATA[t % 3]
    init = {k: {"color": G["cols"][k], "shape": G["shapes"][k]} for k in range(9)}
    rng = random.Random(f"p20ops-{g}-{t}-{nops}")
    for _ in range(10000):
        ops = []
        must = sorted(rng.sample(range(nops), min(nops, 2)))
        for i in range(nops):
            ops.append(random_op(rng, cells, q, i in must))
        final, src = prov_run(init, ops, ("color", "shape"))
        if stratum(src, q) == want:
            break
    else:
        raise RuntimeError("no history found")
    cvals = [G["cols"][k] for k in cells]
    svals = [G["shapes"][k] for k in cells]
    crng = random.Random(f"p20code-b-{g}-{t}-{nops}")
    cands = [(x, y) for x in cvals for y in svals]
    crng.shuffle(cands)
    letters = crng.sample(CODE_POOL, 16)
    opts = {l: f"{x} {y}" for l, (x, y) in zip(letters, cands)}
    fin = (final[q]["color"], final[q]["shape"])
    return dict(g=g, t=t, nops=nops, q=q, cells=cells, ops=ops, stratum=want, opts=opts, target=f"{fin[0]} {fin[1]}",
                final=list(fin), orig=[G["cols"][q], G["shapes"][q]],
                src_color=src[(q, "color")][0], src_shape=src[(q, "shape")][0],
                steps="\n".join(f"{i + 1}. {op_text(o)}" for i, o in enumerate(ops)))


def prompt(it, cond, arm):
    G = grid(it["g"])
    lab = "\n".join(f"{NAMES[k]}: {G['cols'][k]} {G['shapes'][k]}" for k in range(9))
    head = HEAD["A"] if cond == "A" else HEAD["L"] + [lab]
    codeline = "Tile codes: " + ", ".join(f"{v} = {l}" for l, v in it["opts"].items()) + "."
    Q = NAMES[it["q"]]
    ques = f"After all the operations, what is the code of the tile in the {Q} cell?"
    if arm == "oracle":
        ques = (f"After all the operations, the tile in the {Q} cell has the starting color of the tile in the "
                f"{NAMES[it['src_color']]} cell and the starting shape of the tile in the {NAMES[it['src_shape']]} cell. "
                f"What is the code of the tile in the {Q} cell?")
    tail = {"silent": "Answer with one letter.", "oracle": "Answer with one letter.", "direct": DIRECT, "cot": COT,
            "ledger": LEDGER.format(Q=Q)}[arm]
    return "\n".join(head + ["Apply the following operations to the grid, in order.", it["steps"], codeline,
                             f"{ques} {tail}"])


def parse(txt, letters):
    """The last 'Answer: X' (bold, quotes or brackets allowed) or \\boxed{X} whose X is one of the item's letters."""
    hits = [(m.start(), m.group(1)) for m in re.finditer(r"Answer:\s*[\*\"'<]*\s*([A-Z])\b", txt)]
    hits += [(m.start(), m.group(1)) for m in re.finditer(r"\\boxed\{\s*([A-Z])\s*\}", txt)]
    hits = [h for _, h in sorted(hits) if h in letters]
    return hits[-1] if hits else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--grids", required=True)
    ap.add_argument("--nops", type=int, nargs="+", default=[3])
    ap.add_argument("--conds", nargs="+", default=["A"])
    ap.add_argument("--arms", nargs="+", default=["silent", "cot", "ledger", "oracle"])
    ap.add_argument("--per_grid", type=int, default=3)
    ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--exp", default="p20b_dev")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N items")
    a = ap.parse_args()
    import torch
    from gridsim.harness import Scorer
    sc = Scorer(a.model, answer_prefix=a.prefix)
    lo, hi = map(int, a.grids.split("-"))
    items = [make_item(g, t, n) for n in a.nops for g in range(lo, hi + 1) for t in range(a.per_grid)]
    if a.limit:
        items = items[:a.limit]
    out = f"results/{a.model}/{a.exp}{'_smoke' if a.limit else ''}.jsonl"
    done = set()
    if os.path.exists(out) and not a.limit:
        done = {json.loads(l)["id"] for l in open(out)}
    imgs = {}

    def image(g):
        if g not in imgs:
            G = grid(g)
            imgs[g] = render(G["cols"], G["shapes"], sc.family)
        return imgs[g]
    t0 = time.time()
    print(f"{a.model} P20b: {len(items)} items x {len(a.conds)} conditions x {len(a.arms)} arms", flush=True)
    with open(out, "w" if a.limit else "a") as fh:
        for cond in a.conds:
            for arm in a.arms:
                todo = [it for it in items if f"p20b|{cond}|{arm}|{it['nops']}|{it['g']}|{it['t']}" not in done]
                for i in range(0, len(todo), a.bs):
                    ch = todo[i:i + a.bs]
                    ps = [prompt(it, cond, arm) for it in ch]
                    ims = [image(it["g"]) for it in ch] if cond == "A" else None
                    tb = time.time()
                    if arm in ("silent", "oracle"):
                        res, _ = sc.score_pairs([(im, p) for im, p in zip(ims or [None] * len(ch), ps)], [None] * len(ch),
                                                [it["opts"] for it in ch], [it["target"] for it in ch],
                                                list(range(len(ch))), use_vis_cache=False)
                        outs = [dict(pred=r["pred"], letter=None, text=None, n_gen=0, parsed=True,
                                     option_mass=r["option_mass"]) for r in res]
                    else:
                        saved, sc.answer_prefix = sc.answer_prefix, None
                        texts = [sc.chat_text(p, cond == "A") for p in ps]
                        sc.answer_prefix = saved
                        enc = sc.processor(text=texts, images=sc.batch_images(ims) if ims else None, padding=True,
                                           return_tensors="pt", **(sc.proc_kw if ims else {})).to("cuda")
                        with torch.no_grad():
                            gen = sc.model.generate(**enc, max_new_tokens=a.max_new, do_sample=False)
                        outs = []
                        for it, gt in zip(ch, gen):
                            new = gt[enc["input_ids"].shape[1]:]
                            txt = sc.tok.decode(new, skip_special_tokens=True)
                            letter = parse(txt, set(it["opts"]))
                            n_gen = int((new != sc.tok.pad_token_id).sum())
                            outs.append(dict(pred=it["opts"].get(letter), letter=letter, text=txt, n_gen=n_gen,
                                             parsed=letter is not None, hit_limit=n_gen >= a.max_new, option_mass=None))
                    dt = (time.time() - tb) / len(ch)
                    for it, o in zip(ch, outs):
                        row = dict(id=f"p20b|{cond}|{arm}|{it['nops']}|{it['g']}|{it['t']}", model=a.model, cond=cond,
                                   arm=arm, **{k: it[k] for k in ("g", "t", "nops", "q", "cells", "stratum", "target",
                                                                  "final", "orig", "src_color", "src_shape", "opts",
                                                                  "steps")},
                                   correct=o["pred"] == it["target"], sec_per_item=round(dt, 3),
                                   **o)
                        fh.write(json.dumps(row) + "\n")
                    fh.flush()
                print(f"{cond} {arm}: {len(todo)} items, {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)
