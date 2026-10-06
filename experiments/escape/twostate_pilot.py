"""Escape sprint pilot: two complete text states, the original S0 and the state after some moves S1 (stated, no
operations to apply). Which one does the answer read? Practice grids only."""
import argparse, json, os, random, time
from gridsim.grid import COLOURS, GridSpace, make_codebook
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, NAMES, apply, families, noncancel

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--grids", default="0-19")
ap.add_argument("--exp", default="esc_twostate_pilot")
ap.add_argument("--bs", type=int, default=24)
a = ap.parse_args()
from experiments.escape.textscorer import LLM_IDS, TextScorer
if a.model in LLM_IDS:
    sc = TextScorer(a.model, answer_prefix=a.prefix)
else:
    from gridsim.harness import Scorer
    sc = Scorer(a.model, answer_prefix=a.prefix)
S = GridSpace(3)
lab = lambda names, order=None: "\n".join(f"{NAMES[k]}: {names[k]}" for k in (order or range(9)))
VARIANTS = {
    "s1_full": lambda s0, s1, rng: ["Here is a 3x3 grid of colored tiles:", lab(s0),
                                     "Some tiles were then moved. Here is the grid after the moves:", lab(s1)],
    "s1_full_shuf": lambda s0, s1, rng: ["Here is a 3x3 grid of colored tiles:", lab(s0),
                                          "Some tiles were then moved. Here is the grid after the moves:",
                                          lab(s1, rng.sample(range(9), 9))],
    "s1_only": lambda s0, s1, rng: ["Here is a 3x3 grid of colored tiles, after some tiles were moved:", lab(s1)],
}
lo, hi = map(int, a.grids.split("-"))
out = f"results/{a.model}/{a.exp}.jsonl"
t0 = time.time()
batch = []
for g in range(lo, hi + 1):
    s0 = grid_colours(g)
    cb, order = make_codebook(random.Random(f"code-{g}"))
    opts = {cb[c]: c for c in COLOURS}
    rng = random.Random(f"swap-{g}")
    for net in rng.sample(PAIRS, 5):
        fams = families(net, rng)
        for f in ("minimal", "noncancel3"):
            seq = fams[f][0]
            final = apply(seq)[-1]
            s1 = [s0[final[k]] for k in range(9)]
            for q in range(9):
                if final[q] == q:
                    continue
                for v, mk in VARIANTS.items():
                    lines = mk(s0, s1, random.Random(f"shuf-{g}-{net}-{f}"))
                    lines += ["Color codes: " + ", ".join(f"{c} = {cb[c]}" for c in order) + ".",
                              f"What is the code of the color of the tile in the {NAMES[q]} cell now? Answer with one letter."]
                    batch.append(dict(variant=v, grid=g, family=f, q=q, target=s1[q], orig=s0[q],
                                      pair=(None, "\n".join(lines)), opts=opts))
with open(out, "a") as fh:
    for i in range(0, len(batch), a.bs):
        ch = batch[i:i + a.bs]
        res, _ = sc.score_pairs([b["pair"] for b in ch], [None] * len(ch), [b["opts"] for b in ch],
                                [b["target"] for b in ch], [str(j) for j in range(len(ch))])
        for b, r in zip(ch, res):
            row = {k: v for k, v in b.items() if k not in ("pair", "opts")}
            row.update(pred=r["pred"], correct=r["correct"], capture=r["pred"] == b["orig"], option_mass=r["option_mass"])
            fh.write(json.dumps(row) + "\n")
print("DONE", time.time() - t0, flush=True)
