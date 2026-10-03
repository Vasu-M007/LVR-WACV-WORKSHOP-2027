"""P2 (PREREG amendment 5): state format x codebook format. New cells: A_legend (grid image + legend image) and
L_legend (labelled text + legend image), code mode, grids 160-219, readback + minimal + noncancel3. The word-codebook
cells (A, L) come from the P1 run on the same items. The legend image lists the colours in the SAME random order as the
word codebook ("code-<grid>" seed): one row per colour, a swatch followed by "= <letter>".
Writes results/<model>/p2_legend.jsonl. Usage: python experiments/phase2/p2_legend.py --model qwen2.5-vl-32b-4bit --prefix "Answer: **" """
import argparse
import json
import math
import os
import random
import time

import torch
from PIL import Image, ImageDraw, ImageFont

from gridsim.grid import COLOURS, PALETTE, TOKEN_PX, GridSpace, make_codebook
from gridsim.harness import Scorer
from gridsim.items import grid_colours
from gridsim.swaps import NAMES, PAIRS, apply, families, hops, step_text

S = GridSpace(3)
LEGEND_HEAD = "The {which} shows the color codes: each colored square is followed by its code letter."


def legend_image(codebook, order, family):
    size = TOKEN_PX[family] * 18
    img = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(img)
    row = size // 9
    pad = int(row * 0.15)
    font = ImageFont.load_default(size=int(row * 0.6))
    for i, c in enumerate(order):
        y = i * row
        d.rectangle([size // 6, y + pad, size // 6 + row - 2 * pad, y + row - pad], fill=PALETTE[c])
        d.text((size // 6 + row + row // 3, y + pad // 2), f"= {codebook[c]}", fill=(0, 0, 0), font=font)
    return img


def build_prompt(cond, seq, q, state_text):
    if cond == "A_legend":
        h = ["The first image shows a 3x3 grid of colored tiles. " + LEGEND_HEAD.format(which="second image")]
    else:
        h = [LEGEND_HEAD.format(which="image"), "Here is a 3x3 grid of colored tiles:", state_text]
    where = f"the tile in the {NAMES[q]} cell"
    if not seq:
        return "\n".join(h + [f"What is the code of the color of {where}? Answer with one letter."])
    h.append("Apply the following operations to the grid, in order. Each operation moves whole tiles; tiles keep their color.")
    h.append("\n".join(f"{i + 1}. {step_text(p)}" for i, p in enumerate(seq)))
    return "\n".join(h + [f"After all the operations, what is the code of the color of {where}? Answer with one letter."])


@torch.no_grad()
def score_multi(sc, batch):
    """Forced choice over the code letters for items with one or more images (no vision cache)."""
    texts = []
    for it in batch:
        content = [{"type": "image"}] * len(it["images"]) + [{"type": "text", "text": it["prompt"]}]
        t = sc.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        texts.append(t + sc.answer_prefix)
    images = [it["images"] for it in batch] if sc.family == "gemma3" else [im for it in batch for im in it["images"]]
    enc = sc.processor(text=texts, images=images, padding=True, return_tensors="pt", **sc.proc_kw).to(sc.device)
    n_img = (enc["input_ids"] == sc.image_pad_id).sum(1).tolist()
    logp = torch.log_softmax(sc.model(**enc, use_cache=False).logits[:, -1, :].float(), dim=-1)
    res = []
    for b, it in enumerate(batch):
        scores = {label: torch.logsumexp(logp[b, sc.token_ids(code)], dim=0).item() for code, label in it["opts"].items()}
        pred = max(scores, key=scores.get)
        res.append(dict(pred=pred, correct=pred == it["target"], n_image_tokens=n_img[b],
                        option_mass=math.fsum(math.exp(v) for v in scores.values())))
    return res


def items_for(cond, g, family):
    names = grid_colours(g)
    cb, order = make_codebook(random.Random(f"code-{g}"))
    legend = legend_image(cb, order, family)
    grid_img, _ = S.make_input("A_img_grid", names, family=family)
    _, labelled = S.make_input("L_txt_labelled", names, family=family)
    images = [grid_img, legend] if cond == "A_legend" else [legend]
    opts = {cb[c]: c for c in COLOURS}
    rng = random.Random(f"swap-{g}")
    specs = [("readback", [], q) for q in range(9)]
    for net in rng.sample(PAIRS, 5):
        for f, (seq, fil) in families(net, rng).items():
            if f in ("minimal", "noncancel3"):
                final = apply(seq)[-1]
                specs += [(f, seq, q) for q in range(9) if final[q] != q]
    for f, seq, q in specs:
        final = apply(seq)[-1]
        yield dict(id=f"{cond}|code|{g}|{f}|{seq}|{q}", cond=cond, mode="code", grid=g, family=f, seq=seq, q=q,
                   target=names[final[q]], orig=names[q], hops=hops(seq, q), images=images, opts=opts,
                   prompt=build_prompt(cond, seq, q, labelled))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--grids", default="160-219")
    ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    lo, hi = map(int, a.grids.split("-"))
    sc = Scorer(a.model, answer_prefix=a.prefix)
    out = f"results/{a.model}/p2_legend.jsonl"
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    t0 = time.time()
    for cond in ("A_legend", "L_legend"):
        batch = [it for g in range(lo, hi + 1) for it in items_for(cond, g, sc.family) if it["id"] not in done]
        with open(out, "a") as fh:
            for i in range(0, len(batch), a.bs):
                ch = batch[i:i + a.bs]
                for b, r in zip(ch, score_multi(sc, ch)):
                    row = {k: v for k, v in b.items() if k not in ("images", "opts", "prompt")}
                    row.update(r, capture=r["pred"] == b["orig"], prefix=a.prefix)
                    fh.write(json.dumps(row) + "\n")
        print(f"done {cond}: {len(batch)} items, {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
