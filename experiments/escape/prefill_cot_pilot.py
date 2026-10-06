"""Escape sprint: does the answer read the model's own (prefilled) updated state, or the original input?
After the usual prompt, the assistant turn is prefilled with a written state, then the usual answer prefill:
  cot_correct  "After all the operations, the grid is:\\n<labelled final grid>\\n" + prefix
  cot_wrong    the same with a different permutation (a wrong final grid whose queried cell holds a third colour)
  cot_none     prefix only (baseline)
Labelled text and image arms, code mode, 3 swaps (noncancel3) and 1 swap. Practice grids only."""
import argparse, json, random, time
from gridsim.grid import COLOURS, GridSpace, make_codebook
from gridsim.items import grid_colours
from gridsim.swaps import NAMES, PAIRS, apply, families, noncancel, prompt
from gridsim.harness import Scorer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--grids", default="0-19")
ap.add_argument("--conds", nargs="+", default=["L_txt_labelled", "A_img_grid"])
ap.add_argument("--fams", nargs="+", default=["minimal", "noncancel3"])
ap.add_argument("--exp", default="esc_prefillcot_pilot")
ap.add_argument("--bs", type=int, default=16)
a = ap.parse_args()
sc = Scorer(a.model, answer_prefix=a.prefix)
count = lambda s: len(sc.tok(s, add_special_tokens=False).input_ids)
S = GridSpace(3)
lo, hi = map(int, a.grids.split("-"))
out = f"results/{a.model}/{a.exp}.jsonl"
orig_chat = sc.chat_text
lab = lambda cols: "\n".join(f"{NAMES[k]}: {cols[k]}" for k in range(9))
t0 = time.time()
for cond in a.conds:
    items = []
    for g in range(lo, hi + 1):
        names = grid_colours(g)
        image, text = S.make_input(cond, names, family=sc.family, pad_to_tokens=sc.img_tokens, count_tokens=count)
        cb, order = make_codebook(random.Random(f"code-{g}"))
        opts = {cb[c]: c for c in COLOURS}
        rng = random.Random(f"swap-{g}")
        for net in rng.sample(PAIRS, 5):
            fams = families(net, rng)
            for f, (seq, fil) in fams.items():
                if f not in a.fams:
                    continue
                final = apply(seq)[-1]
                s1 = [names[final[k]] for k in range(9)]
                for q in range(9):
                    if final[q] == q:
                        continue
                    r2 = random.Random(f"wrong-{g}-{seq}-{q}")
                    while True:   # wrong grid: queried cell holds a colour that is neither stale nor correct
                        perm = list(range(9)); r2.shuffle(perm)
                        wrong = [s1[perm[k]] for k in range(9)]
                        if wrong[q] not in (s1[q], names[q]):
                            break
                    items.append(dict(cond=cond, grid=g, family=f, seq=seq, q=q, target=s1[q], orig=names[q],
                                      wrong=wrong[q], s1=s1, wgrid=wrong,
                                      pair=(image, prompt(cond, seq, q, image is not None, text, False, cb, order)),
                                      key=("esc", cond, tuple(names)), opts=opts))
    for arm in ["cot_none", "cot_correct", "cot_wrong"]:
        with open(out, "a") as fh:
            for i in range(0, len(items), a.bs):
                ch = items[i:i + a.bs]
                m = {}
                for b in ch:
                    t = orig_chat(b["pair"][1], b["pair"][0] is not None)[:-len(a.prefix)]
                    state = "" if arm == "cot_none" else "After all the operations, the grid is:\n" + lab(b["s1"] if arm == "cot_correct" else b["wgrid"]) + "\n"
                    m[b["pair"][1]] = t + state + a.prefix
                sc.chat_text = lambda p, h, m=m: m[p]
                res, _ = sc.score_pairs([b["pair"] for b in ch], [b["key"] for b in ch], [b["opts"] for b in ch],
                                        [b["target"] for b in ch], [str(j) for j in range(len(ch))])
                for b, r in zip(ch, res):
                    row = {k: b[k] for k in ("cond", "grid", "family", "seq", "q", "target", "orig", "wrong")}
                    row.update(arm=arm, pred=r["pred"], correct=r["correct"], capture=r["pred"] == b["orig"],
                               follows_wrong=r["pred"] == b["wrong"], option_mass=r["option_mass"])
                    fh.write(json.dumps(row) + "\n")
        print(f"done {cond} {arm}: {len(items)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
