"""Escape sprint C16, second task family: entity tracking in text (no grid, no space). Four people, each with a hat
colour and a pet (each value unique). Operations between two people: swap hats only, swap pets only, or swap both
(hats and pets). Queries: the hat colour or the pet of one of the two people, code mode. For the attribute the
operation does not touch, answering the partner's value is an over-update (leak).
One operation, or three operations of the same kind composing to one net exchange (n3, as in feature_swap.py).
Usage: python experiments/escape/people_swap.py --model internvl3.5-8b --prefix "Answer: **" --sets 0-59"""
import argparse, json, random, time
from gridsim.grid import CODE_POOL
from gridsim.harness import Scorer

NAMES = ["Anna", "Ben", "Carla", "David", "Elena", "Farid", "Grace", "Hugo", "Iris", "Jonas", "Kira", "Liam"]
HATS = ["red", "blue", "green", "yellow", "purple", "orange", "pink", "brown", "black"]
PETS = ["cat", "dog", "rabbit", "parrot", "hamster", "turtle", "goldfish", "lizard", "frog"]
OPT = {"hat": "{X} and {Y} swap hats; each keeps their own pet.",
       "pet": "{X} and {Y} swap pets; each keeps their own hat.",
       "both": "{X} and {Y} swap their hats and their pets."}


def noncancel3(x, y, others, rng):
    """Three exchanges among four people whose composition is the single exchange (x y): (x z)(y z)(x z) = (x y)."""
    z = rng.choice(others)
    return [(x, z), (y, z), (x, z)]


def apply(seq, n):
    perm = list(range(n))   # perm[i] = original owner of what person i holds now
    for u, v in seq:
        perm[u], perm[v] = perm[v], perm[u]
    return perm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--sets", default="0-59")
    ap.add_argument("--exp", default="esc_people_pilot")
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    sc = Scorer(a.model, answer_prefix=a.prefix)
    lo, hi = map(int, a.sets.split("-"))
    items = []
    for s in range(lo, hi + 1):
        rng = random.Random(f"people-{s}")
        ppl = rng.sample(NAMES, 4); hats = rng.sample(HATS, 4); pets = rng.sample(PETS, 4)
        codes = rng.sample(CODE_POOL, 18)
        hcode, pcode = dict(zip(HATS, codes[:9])), dict(zip(PETS, codes[9:]))
        horder, porder = HATS[:], PETS[:]; rng.shuffle(horder); rng.shuffle(porder)
        intro = "\n".join(f"{ppl[i]} has a {hats[i]} hat and a {pets[i]}." for i in range(4))
        x, y = rng.sample(range(4), 2)
        others = [i for i in range(4) if i not in (x, y)]
        for depth in ("n1", "n3", "readback"):
            seq = [] if depth == "readback" else [(x, y)] if depth == "n1" else noncancel3(x, y, others, rng)
            perm = apply(seq, 4)
            for op in (["none"] if depth == "readback" else ["hat", "pet", "both"]):
                steps = "\n".join(f"{i + 1}. " + OPT[op].format(X=ppl[u], Y=ppl[v]) for i, (u, v) in enumerate(seq))
                for q in ((x, y) if seq else range(4)):
                    p = perm[q]
                    for feat in ("hat", "pet"):
                        moved = op in (feat, "both")
                        val = (hats if feat == "hat" else pets)
                        target = val[p] if moved else val[q]
                        cb, order = (hcode, horder) if feat == "hat" else (pcode, porder)
                        codeline = ("Hat color codes: " if feat == "hat" else "Pet codes: ") + ", ".join(f"{v} = {cb[v]}" for v in order) + "."
                        ques = (f"{'After all the exchanges, w' if seq else 'W'}hat is the code of "
                                f"{'the color of ' + ppl[q] + chr(39) + 's hat' if feat == 'hat' else ppl[q] + chr(39) + 's pet'}? Answer with one letter.")
                        lines = ["Four people each have a hat and a pet:", intro]
                        if seq:
                            lines += ["Then the following exchanges happen, in order:", steps]
                        prompt = "\n".join(lines + [codeline, ques])
                        items.append(dict(set=s, depth=depth, op=op, feat=feat, q=q, target=target, orig=val[q],
                                          partner=(val[p] if seq else None), changed=target != val[q],
                                          pair=(None, prompt), opts={cb[v]: v for v in order}))
    out = f"results/{a.model}/{a.exp}.jsonl"
    t0 = time.time()
    with open(out, "a") as fh:
        for i in range(0, len(items), a.bs):
            ch = items[i:i + a.bs]
            res, _ = sc.score_pairs([it["pair"] for it in ch], [None] * len(ch), [it["opts"] for it in ch],
                                    [it["target"] for it in ch], [str(j) for j in range(len(ch))])
            for it, r in zip(ch, res):
                row = {k: it[k] for k in ("set", "depth", "op", "feat", "q", "target", "orig", "partner", "changed")}
                row.update(pred=r["pred"], correct=r["correct"], stale=r["pred"] == it["orig"],
                           leak=it["partner"] is not None and r["pred"] == it["partner"], option_mass=r["option_mass"])
                fh.write(json.dumps(row) + "\n")
    print(f"done {len(items)} items, {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)
