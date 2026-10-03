"""Diagnostic (feasibility of a pivot): tile-swap operations instead of D4 rotations/flips.
Same design: endpoint-fixed families (net = one swap), noopK vs noncancelK, image vs text, silent forced choice.
For each query we also record `hops` = how many swaps moved the tile that ends up in the queried cell."""
import itertools
import json
import random
import sys

import pandas as pd

from gridsim.grid import COLOURS, CELL_NAMES, GridSpace
from gridsim.harness import Scorer
from gridsim.items import grid_colours

S = GridSpace(3)
NAMES = CELL_NAMES[3]
PAIRS = list(itertools.combinations(range(9), 2))
NOOP = "Keep all the tiles exactly where they are."
PAUSE = "Do nothing in this step."
FILLER = ["Each tile is a solid square of one color.", "Tiles never change color."]


def apply(seq):
    st = list(range(9))
    traj = [tuple(st)]
    for p in seq:
        if isinstance(p, tuple):
            a, b = p
            st[a], st[b] = st[b], st[a]
        traj.append(tuple(st))
    return traj


def noncancel(net, k, rng, tries=200000):
    e, g = tuple(range(9)), apply([net])[-1]
    for _ in range(tries):
        seq = [rng.choice(PAIRS) for _ in range(k - 1)]
        st = apply(seq)[-1]
        # last swap must turn st into g: it is a transposition iff st and g differ in exactly 2 cells
        diff = [i for i in range(9) if st[i] != g[i]]
        if len(diff) != 2:
            continue
        seq.append(tuple(diff))
        traj = apply(seq)
        mids = traj[1:-1]
        if any(seq[i] == seq[i + 1] for i in range(k - 1)) or set(mids) & {e, g} or len(set(mids)) != len(mids):
            continue
        return seq
    raise RuntimeError


def hops(seq, q):
    """Number of swaps that moved the tile which ends at cell q."""
    pos, n = q, 0
    for p in reversed([p for p in seq if isinstance(p, tuple)]):
        if pos in p:
            pos = p[1] if pos == p[0] else p[0]
            n += 1
    return n


def step_text(p):
    if p is None or p == "noop":
        return NOOP
    if p == "pause":
        return PAUSE
    return f"Swap the tiles in the {NAMES[p[0]]} and {NAMES[p[1]]} cells."


def prompt(seq, q, has_image, state_text, filler=False):
    head = ([f"The image shows a 3x3 grid of colored tiles."] if has_image
            else ["Here is a 3x3 grid of colored tiles:", state_text])
    head.append("Apply the following operations to the grid, in order. Each operation moves whole tiles; "
                "tiles keep their color.")
    steps = "\n".join(f"{i + 1}. {step_text(p)}" for i, p in enumerate(seq))
    if filler:
        steps += "\n" + " ".join(FILLER)
    return "\n".join(head + [steps, f"After all the operations, what color is the tile in the {NAMES[q]} cell? "
                                    "Answer with one word."])


model = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-vl-7b"
prefix = sys.argv[2] if len(sys.argv) > 2 else None
sc = Scorer(model, answer_prefix=prefix)
tag = "_prefix" if prefix else ""
rows = []
for cond in ("A_img_grid", "B_txt_rows"):
    batch = []
    for g in range(20):
        names = grid_colours(g)
        image, text = S.make_input(cond, names, family=sc.family)
        rng = random.Random(f"swap-{g}")
        for net in rng.sample(PAIRS, 5):
            fams = {"minimal": ([net], False), "filler3": ([net], True)}
            for name, marker in (("noop3", "noop"), ("pause3", "pause")):
                s = [marker] * 3
                s[rng.randrange(3)] = net
                fams[name] = (s, False)
            fams["noncancel3"] = (noncancel(net, 3, rng), False)
            # chain2: two swaps sharing a cell (net is a 3-cycle, so it has its own endpoint)
            c = rng.choice([x for x in range(9) if x not in net])
            fams["chain2"] = ([net, tuple(sorted((net[1], c)))], False)
            for f, (seq, fil) in fams.items():
                final = apply(seq)[-1]
                for q in range(9):
                    if final[q] == q:      # fixed cell: answer equals the visible colour
                        continue
                    batch.append(dict(cond=cond, grid=g, family=f, q=q, target=names[final[q]], hops=hops(seq, q),
                                      u=sum(isinstance(p, tuple) for p in seq), orig=names[q],
                                      pair=(image, prompt(seq, q, image is not None, text, fil)),
                                      key=("swapdiag", cond, tuple(names))))
    for i in range(0, len(batch), 32):
        ch = batch[i:i + 32]
        res, _ = sc.score_pairs([b["pair"] for b in ch], [b["key"] for b in ch], [{c: c for c in COLOURS}] * len(ch),
                                [b["target"] for b in ch], list(range(len(ch))))
        for b, r in zip(ch, res):
            rows.append({k: v for k, v in b.items() if k not in ("pair", "key")} | {"correct": r["correct"],
                                                                                   "pred": r["pred"]})
df = pd.DataFrame(rows)
import os
os.makedirs(f"results/{model}", exist_ok=True)
df["capture"] = df.pred == df.orig
df.to_json(f"results/{model}/diag_swap_v2{tag}.jsonl", orient="records", lines=True)
pd.set_option("display.width", 200)
cols = ["minimal", "filler3", "pause3", "noop3", "chain2", "noncancel3"]
print(df.pivot_table(index="cond", columns="family", values="correct", aggfunc="mean")[cols].round(3))
print("capture share")
print(df.pivot_table(index="cond", columns="family", values="capture", aggfunc="mean")[cols].round(3))
print(df.pivot_table(index="cond", columns="hops", values="correct", aggfunc=["mean", "count"]).round(3))
