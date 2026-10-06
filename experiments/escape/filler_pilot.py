"""Escape sprint: do content-free tokens between the question and the answer change the stale default?
The assistant turn starts with a filler, then the model's usual prefill. Fillers: none; think_empty (the Qwen3-style
empty think block); dots (". " x 8); newlines ("\\n" x 6); cue (a short content-free sentence). Labelled text and
image, code mode. Practice grids only."""
import argparse, json, os, random, time
from gridsim.grid import COLOURS, GridSpace, make_codebook
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, families, noncancel, prompt
from gridsim.harness import Scorer

FILLERS = {"none": "", "think_empty": "<think>\n\n</think>\n\n", "dots": ". . . . . . . . ", "newlines": "\n" * 6,
           "cue": "Let me work out where each tile goes.\n"}
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--grids", default="0-19")
ap.add_argument("--conds", nargs="+", default=["L_txt_labelled", "A_img_grid"])
ap.add_argument("--fillers", nargs="+", default=list(FILLERS))
ap.add_argument("--fams", nargs="+", default=["readback", "minimal", "noncancel3"])
ap.add_argument("--exp", default="esc_filler_pilot")
ap.add_argument("--bs", type=int, default=16)
a = ap.parse_args()
sc = Scorer(a.model, answer_prefix=a.prefix)
count = lambda s: len(sc.tok(s, add_special_tokens=False).input_ids)
S = GridSpace(3)
lo, hi = map(int, a.grids.split("-"))
out = f"results/{a.model}/{a.exp}.jsonl"
orig_chat = sc.chat_text
t0 = time.time()
for cond in a.conds:
    items = []
    for g in range(lo, hi + 1):
        names = grid_colours(g)
        image, text = S.make_input(cond, names, family=sc.family, pad_to_tokens=sc.img_tokens, count_tokens=count)
        cb, order = make_codebook(random.Random(f"code-{g}"))
        opts = {cb[c]: c for c in COLOURS}
        rng = random.Random(f"swap-{g}")
        specs = [("readback", None, [], q) for q in range(9)]
        for net in rng.sample(PAIRS, 5):
            fams = families(net, rng)
            fams["noncancel5"] = (noncancel(net, 5, random.Random(f"nc5-{g}-{net}")), False)
            for f, (seq, fil) in fams.items():
                final = apply(seq)[-1]
                specs += [(f, net, seq, q) for q in range(9) if final[q] != q]
        for f, net, seq, q in specs:
            if f not in a.fams:
                continue
            final = apply(seq)[-1] if seq else list(range(9))
            items.append(dict(cond=cond, grid=g, family=f, seq=seq, q=q, target=names[final[q]], orig=names[q],
                              pair=(image, prompt(cond, seq, q, image is not None, text, False, cb, order)),
                              key=("esc", cond, tuple(names)), opts=opts))
    for fill in a.fillers:
        def chat(p, has_image, fill=fill):
            t = orig_chat(p, has_image)
            assert t.endswith(a.prefix)
            return t[:-len(a.prefix)] + FILLERS[fill] + a.prefix
        sc.chat_text = chat
        with open(out, "a") as fh:
            for i in range(0, len(items), a.bs):
                ch = items[i:i + a.bs]
                res, _ = sc.score_pairs([b["pair"] for b in ch], [b["key"] for b in ch], [b["opts"] for b in ch],
                                        [b["target"] for b in ch], [str(j) for j in range(len(ch))])
                for b, r in zip(ch, res):
                    row = {k: v for k, v in b.items() if k not in ("pair", "key", "opts")}
                    row.update(filler=fill, pred=r["pred"], correct=r["correct"], capture=r["pred"] == b["orig"],
                               option_mass=r["option_mass"])
                    fh.write(json.dumps(row) + "\n")
        print(f"done {cond} {fill}: {len(items)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
