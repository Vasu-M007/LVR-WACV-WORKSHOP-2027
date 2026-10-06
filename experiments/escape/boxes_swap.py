"""Escape sprint C16, text task family 2 (classic box entity tracking, Kim & Schuster 2023 style, no space): four boxes,
each holding one object with a colour and a kind (each value unique). Operations between two boxes:
  obj  "Swap the objects in boxes X and Y."                                         (colour and kind move together)
  col  "Swap the colors of the objects in boxes X and Y; each object stays in its box."   (only the colour moves)
  knd  "Swap the kinds of the objects in boxes X and Y; each box keeps its color."         (only the kind moves)
One operation (n1) or three of the same kind with the same net exchange (n3). Queries: colour code or kind code of the
object in one of the two boxes. Here colour and kind are properties of ONE object (unlike people_swap.py, where hat and
pet are two possessions). Usage: python experiments/escape/boxes_swap.py --model internvl3.5-8b --prefix "Answer: **" --sets 0-59"""
import argparse, json, random, time
from gridsim.grid import CODE_POOL
from gridsim.harness import Scorer
from experiments.escape.people_swap import noncancel3, apply

BOXES = ["A", "B", "C", "D"]
COLS = ["red", "blue", "green", "yellow", "purple", "orange", "pink", "brown", "black"]
KINDS = ["ball", "cup", "key", "book", "shoe", "bell", "coin", "lamp", "spoon"]
OPT = {"obj": "Swap the objects in boxes {X} and {Y}.",
       "col": "Swap the colors of the objects in boxes {X} and {Y}; each object stays in its box.",
       "knd": "Swap the kinds of the objects in boxes {X} and {Y}; each box keeps its color."}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--sets", default="0-59")
    ap.add_argument("--exp", default="esc_boxes_pilot")
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    sc = Scorer(a.model, answer_prefix=a.prefix)
    lo, hi = map(int, a.sets.split("-"))
    items = []
    for s in range(lo, hi + 1):
        rng = random.Random(f"boxes-{s}")
        cols = rng.sample(COLS, 4); kinds = rng.sample(KINDS, 4)
        codes = rng.sample(CODE_POOL, 18)
        ccode, kcode = dict(zip(COLS, codes[:9])), dict(zip(KINDS, codes[9:]))
        corder, korder = COLS[:], KINDS[:]; rng.shuffle(corder); rng.shuffle(korder)
        intro = "\n".join(f"Box {BOXES[i]} contains a {cols[i]} {kinds[i]}." for i in range(4))
        x, y = rng.sample(range(4), 2)
        others = [i for i in range(4) if i not in (x, y)]
        for depth in ("n1", "n3", "readback"):
            seq = [] if depth == "readback" else [(x, y)] if depth == "n1" else noncancel3(x, y, others, rng)
            perm = apply(seq, 4)
            for op in (["none"] if depth == "readback" else ["obj", "col", "knd"]):
                steps = "\n".join(f"{i + 1}. " + OPT[op].format(X=BOXES[u], Y=BOXES[v]) for i, (u, v) in enumerate(seq))
                for q in ((x, y) if seq else range(4)):
                    p = perm[q]
                    for feat in ("color", "kind"):
                        moved = op == "obj" or (op == "col" and feat == "color") or (op == "knd" and feat == "kind")
                        val = cols if feat == "color" else kinds
                        target = val[p] if moved else val[q]
                        cb, order = (ccode, corder) if feat == "color" else (kcode, korder)
                        codeline = ("Color codes: " if feat == "color" else "Object codes: ") + ", ".join(f"{v} = {cb[v]}" for v in order) + "."
                        what = "the color of the object" if feat == "color" else "the kind of object"
                        ques = f"{'After all the operations, w' if seq else 'W'}hat is the code of {what} in box {BOXES[q]}? Answer with one letter."
                        lines = ["There are four boxes, each containing one object:", intro]
                        if seq:
                            lines += ["Then the following operations happen, in order:", steps]
                        items.append(dict(set=s, depth=depth, op=op, feat=feat, q=q, target=target, orig=val[q],
                                          partner=(val[p] if seq else None), changed=target != val[q],
                                          pair=(None, "\n".join(lines + [codeline, ques])), opts={cb[v]: v for v in order}))
    out = f"results/{a.model}/{a.exp}.jsonl"
    t0 = time.time()
    with open(out, "a") as fh:
        for i in range(0, len(items), a.bs):
            ch = items[i:i + a.bs]
            res, _ = sc.score_pairs([it["pair"] for it in ch], [None] * len(ch), [it["opts"] for it in ch],
                                    [it["target"] for it in ch], [str(j) for j in range(len(ch))])
            for it, r in zip(ch, res):
                row = {k: it[k] for k in ("set", "depth", "op", "feat", "q", "target", "orig", "partner", "changed")}
                row.update(task="boxes", pred=r["pred"], correct=r["correct"], stale=r["pred"] == it["orig"],
                           leak=it["partner"] is not None and r["pred"] == it["partner"], option_mass=r["option_mass"])
                fh.write(json.dumps(row) + "\n")
    print(f"done {len(items)} items, {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)
