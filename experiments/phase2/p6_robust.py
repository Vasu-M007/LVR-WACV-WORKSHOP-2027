"""P6 (PREREG amendment 5): robustness of the code-mode image advantage. Grids 160-219, code mode, minimal + noncancel3.
Variants: "para" (paraphrased head, instruction, steps, codebook line and question; A and B), "misalign" (grid drawn on a
490-px canvas with a 7-px offset, so tile edges do not sit on 28-px patch edges; A only, B is unchanged), "digits"
(codes 1-9 instead of letters; A and B). Writes results/<model>/p6_robust.jsonl.
Usage: python experiments/phase2/p6_robust.py --model qwen2.5-vl-32b-4bit --prefix "Answer: **" """
import argparse
import json
import os
import random
import time

from PIL import Image, ImageDraw

from gridsim.grid import COLOURS, PALETTE, GridSpace, make_codebook
from gridsim.harness import Scorer
from gridsim.items import grid_colours
from gridsim.swaps import NAMES, PAIRS, apply, families, hops, prompt

S = GridSpace(3)


def misaligned_grid(names, size=490, offset=7, border_frac=0.12, bg=(200, 200, 200)):
    img = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(img)
    cell = (size - 2 * offset) / 3
    pad = cell * border_frac
    for q, c in enumerate(names):
        r, k = divmod(q, 3)
        x0, y0 = offset + k * cell + pad, offset + r * cell + pad
        d.rectangle([x0, y0, x0 + cell - 2 * pad, y0 + cell - 2 * pad], fill=PALETTE[c])
    return img


def para_prompt(has_image, state_text, seq, q, cb, order):
    h = (["This picture contains a 3 by 3 arrangement of colored squares."] if has_image
         else ["Below is a 3 by 3 arrangement of colored squares:", state_text])
    h.append("Carry out these steps one after another. Every step moves complete squares; a square never changes its color.")
    h.append("\n".join(f"Step {i + 1}: exchange the squares at the {NAMES[p[0]]} and {NAMES[p[1]]} positions."
                       for i, p in enumerate(seq)))
    h.append("Each color has a code letter: " + ", ".join(f"{c} = {cb[c]}" for c in order) + ".")
    h.append(f"Once every step is done, which code letter belongs to the color of the square at the {NAMES[q]} position? "
             "Reply with a single letter.")
    return "\n".join(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--grids", default="160-219")
    a = ap.parse_args()
    lo, hi = map(int, a.grids.split("-"))
    sc = Scorer(a.model, answer_prefix=a.prefix)
    out = f"results/{a.model}/p6_robust.jsonl"
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    t0 = time.time()
    for variant, cond in (("para", "A_img_grid"), ("para", "B_txt_rows"), ("misalign", "A_img_grid"),
                          ("digits", "A_img_grid"), ("digits", "B_txt_rows")):
        batch = []
        for g in range(lo, hi + 1):
            names = grid_colours(g)
            image, text = S.make_input(cond, names, family=sc.family)
            if variant == "misalign":
                image = misaligned_grid(names)
            cb, order = make_codebook(random.Random(f"code-{g}"))
            if variant == "digits":
                digits = [str(i) for i in range(1, 10)]
                random.Random(f"digit-{g}").shuffle(digits)
                cb = dict(zip(COLOURS, digits))
            key = (f"p6{variant}", cond, tuple(names))
            rng = random.Random(f"swap-{g}")
            for net in rng.sample(PAIRS, 5):
                for f, (seq, fil) in families(net, rng).items():
                    if f not in ("minimal", "noncancel3"):
                        continue
                    final = apply(seq)[-1]
                    for q in range(9):
                        iid = f"{variant}|{cond}|{g}|{f}|{seq}|{q}"
                        if final[q] == q or iid in done:
                            continue
                        p = (para_prompt(image is not None, text, seq, q, cb, order) if variant == "para"
                             else prompt(cond, seq, q, image is not None, text, fil, cb, order))
                        if variant == "digits":
                            p = p.replace("Answer with one letter.", "Answer with one digit.")
                        batch.append(dict(id=iid, variant=variant, cond=cond, mode="code", grid=g, family=f, seq=seq, q=q,
                                          target=names[final[q]], orig=names[q], hops=hops(seq, q), pair=(image, p),
                                          key=key, opts={cb[c]: c for c in COLOURS}))
        bs = 16 if batch and batch[0]["pair"][0] is not None else 32
        with open(out, "a") as fh:
            for i in range(0, len(batch), bs):
                ch = batch[i:i + bs]
                res, _ = sc.score_pairs([b["pair"] for b in ch], [b["key"] for b in ch], [b["opts"] for b in ch],
                                        [b["target"] for b in ch], [b["id"] for b in ch])
                for b, r in zip(ch, res):
                    row = {k: v for k, v in b.items() if k not in ("pair", "key", "opts")}
                    row.update(correct=r["correct"], pred=r["pred"], capture=r["pred"] == b["orig"],
                               option_mass=r["option_mass"], n_tokens=r["n_tokens"], prefix=a.prefix)
                    fh.write(json.dumps(row) + "\n")
        print(f"done {variant} {cond}: {len(batch)} items, {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
