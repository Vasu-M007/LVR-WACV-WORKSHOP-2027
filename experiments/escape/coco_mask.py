"""Escape sprint, generalisation task, PIXEL arms: object swaps in real photographs (COCO). Same items as coco_swap.py;
instead of attention knockouts, the photo itself is edited: mask_q greys out the object now on the QUERIED side (its
box expanded by 5%), mask_s the object on the other side, mask_c a background box of the same size (no overlap with
either object box). The objects stay named in the swap sentence and the code list.

Original docstring:

Each photo has exactly two large objects (>= 3% of the image) of different, unique categories, clearly separated left
and right (experiments/escape/coco_candidates.json). The photo is letterboxed to a square (no crop) at the family's
grid size, so image token (i, j) covers the same normalised region in every model.
Items per photo (code mode; 9 options = the two objects + 7 absent COCO categories, per-photo random codes):
  readback_left / readback_right   "What is the code of the object on the left / right side of the photo?"
  swap_left / swap_right           "Imagine that the A and the B swap places in this scene. After the swap, what is
                                    the code of the object on the left / right side of the photo?"  (stale = the
                                    object now on that side)
  swap3_left / swap3_right         three stated swaps of the same two objects (net: one swap)
Arms: none; ko_q (patches of the object now on the QUERIED side hidden from the read-out = code list + question +
answer, all layers from --layer); ko_s (patches of the object on the OTHER side: the correct object for swaps);
ko_c (a size-matched set of background patches, no overlap with either box).

Usage: python experiments/escape/coco_swap.py --model internvl3.5-8b --prefix "Answer: **" --images 0-49 --exp esc_coco_pilot"""
import argparse, io, json, math, os, random, time

import torch
from PIL import Image

from gridsim import interventions as iv
from gridsim.grid import TOKEN_PX
from gridsim.harness import Scorer

COCO = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"]
CODE_POOL = list("ABCDEFGHJKLMNPQRSTUVWXYZ")
FAMS = ["readback_left", "readback_right", "swap_left", "swap_right", "swap3_left", "swap3_right"]

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--images", default="0-49", help="index range into the candidate list")
ap.add_argument("--arms", nargs="+", default=["none", "mask_q", "mask_s", "mask_c"])
ap.add_argument("--cands", default="experiments/escape/coco_candidates.json")
ap.add_argument("--fams", nargs="+", default=FAMS)
ap.add_argument("--layer", type=int, default=0)
ap.add_argument("--exp", default="esc_cocomask_pilot")
ap.add_argument("--bs", type=int, default=8)
a = ap.parse_args()

sc = Scorer(a.model, answer_prefix=a.prefix)
side = int(round(math.sqrt(sc.img_tokens)))
S = TOKEN_PX[sc.family] * 18   # 504 px for every family (as the grids); the processors resize to their own grid
cands = json.load(open(a.cands))["two"]
lo, hi = map(int, a.images.split("-"))
cands = cands[lo:hi + 1]

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
need = {c["image_id"] for c in cands}
imgs = {}
for f in sorted({c["shard"] for c in cands}):
    t = pq.read_table(hf_hub_download("detection-datasets/coco", f, repo_type="dataset"), columns=["image_id", "image"])
    for r in t.to_pylist():
        if r["image_id"] in need:
            imgs[r["image_id"]] = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")


def letterbox(im, W, H):
    s = S / max(W, H)
    w, h = round(W * s), round(H * s)
    canvas = Image.new("RGB", (S, S), (128, 128, 128))
    ox, oy = (S - w) // 2, (S - h) // 2
    canvas.paste(im.resize((w, h), Image.LANCZOS), (ox, oy))
    return canvas, s, ox, oy


def box_tokens(b, s, ox, oy, shrink=0.1):
    x0, y0, x1, y1 = b
    dx, dy = (x1 - x0) * shrink, (y1 - y0) * shrink
    X0, X1 = (ox + (x0 + dx) * s) / S, (ox + (x1 - dx) * s) / S
    Y0, Y1 = (oy + (y0 + dy) * s) / S, (oy + (y1 - dy) * s) / S
    return [i * side + j for i in range(side) for j in range(side)
            if X0 <= (j + 0.5) / side <= X1 and Y0 <= (i + 0.5) / side <= Y1]


def grey(im, b, s, ox, oy, grow=0.05):
    x0, y0, x1, y1 = b
    dx, dy = (x1 - x0) * grow, (y1 - y0) * grow
    out = im.copy()
    from PIL import ImageDraw
    ImageDraw.Draw(out).rectangle([ox + (x0 - dx) * s, oy + (y0 - dy) * s, ox + (x1 + dx) * s, oy + (y1 + dy) * s],
                                  fill=(128, 128, 128))
    return out


def bg_box(c, A, B, rng):
    """A box of B's size... (size of the queried object's box) placed inside the photo without overlapping either
    object box; None if no placement is found in 200 tries."""
    W, H = c["W"], c["H"]
    def ov(p, q):
        return not (p[2] <= q[0] or q[2] <= p[0] or p[3] <= q[1] or q[3] <= p[1])
    return W, H, ov


SWAP1 = "Imagine that the {A} and the {B} swap places in this scene."
SWAP3 = ("Imagine that the {A} and the {B} swap places in this scene. Then they swap places again. "
         "Then they swap places once more.")
items = []
for c in cands:
    A, B = c["objs"][0], c["objs"][1]   # sorted left to right
    im, s, ox, oy = letterbox(imgs[c["image_id"]], c["W"], c["H"])
    toks = {A["cat"]: box_tokens(A["bbox"], s, ox, oy), B["cat"]: box_tokens(B["bbox"], s, ox, oy)}
    rng = random.Random(f"coco-{c['image_id']}")
    distract = rng.sample([x for x in COCO if x not in (A["cat"], B["cat"], "person", "dining table")], 7)
    opts_names = [A["cat"], B["cat"]] + distract
    rng.shuffle(opts_names)
    codes = rng.sample(CODE_POOL, 9)
    cb = dict(zip(opts_names, codes))
    used = set(toks[A["cat"]]) | set(toks[B["cat"]])
    # background control: size-matched to each object's token set, from tokens inside the photo but outside both boxes
    inside = box_tokens((0, 0, c["W"], c["H"]), s, ox, oy, shrink=0.0)
    bg = [t for t in inside if t not in used]
    for fam in a.fams:
        kind, sideq = fam.rsplit("_", 1)
        here, other = (A, B) if sideq == "left" else (B, A)
        target = here["cat"] if kind == "readback" else other["cat"]
        head = "The image is a photo."
        lines = [head]
        first, second = (A, B) if random.Random(f"order-{c['image_id']}-{fam}").random() < 0.5 else (B, A)
        if kind == "swap":
            lines.append(SWAP1.format(A=first["cat"], B=second["cat"]))
        elif kind == "swap3":
            lines.append(SWAP3.format(A=first["cat"], B=second["cat"]))
        lines.append("Object codes: " + ", ".join(f"{o} = {cb[o]}" for o in opts_names) + ".")
        when = "After the swaps, w" if kind == "swap3" else "After the swap, w" if kind == "swap" else "W"
        lines.append(f"{when}hat is the code of the object on the {sideq} side of the photo? Answer with one letter.")
        r2 = random.Random(f"bg-{c['image_id']}-{fam}")
        n_q = len(toks[here["cat"]])
        # pixel arms: the photo with one region greyed out
        W, H, ov = bg_box(c, A, B, None)
        hb, qb = here["bbox"], other["bbox"]
        bw, bh = hb[2] - hb[0], hb[3] - hb[1]
        r3 = random.Random(f"bgbox-{c['image_id']}-{fam}")
        cb_box = None
        for _ in range(500):
            x0, y0 = r3.uniform(0, max(1, W - bw)), r3.uniform(0, max(1, H - bh))
            cand = [x0, y0, x0 + bw, y0 + bh]
            if not ov(cand, A["bbox"]) and not ov(cand, B["bbox"]):
                cb_box = cand
                break
        masked = {"none": im, "mask_q": grey(im, hb, s, ox, oy), "mask_s": grey(im, qb, s, ox, oy),
                  "mask_c": grey(im, cb_box, s, ox, oy) if cb_box else None}
        items.append(dict(image_id=c["image_id"], fam=fam, kind=kind, side=sideq, target=target, orig=here["cat"],
                          masked=masked,
                          first=first["cat"],
                          other=other["cat"], prompt="\n".join(lines), image=im, opts={cb[o]: o for o in opts_names},
                          tok_q=toks[here["cat"]], tok_s=toks[other["cat"]],
                          tok_c=r2.sample(bg, min(n_q, len(bg))), key=("coco", c["image_id"])))

out = f"results/{a.model}/{a.exp}.jsonl"
os.makedirs(os.path.dirname(out), exist_ok=True)
t0 = time.time()
for arm in a.arms:
    with open(out, "a") as fh:
        for i in range(0, len(items), a.bs):
            ch = items[i:i + a.bs]

            def pre(enc, texts, ch=ch, arm=arm):
                return   # pixel arms: no attention intervention
                if arm == "none":
                    return
                pairs = []
                for b, it in enumerate(ch):
                    ids = enc["input_ids"][b].tolist()
                    img = [j for j, t in enumerate(ids) if t == sc.image_pad_id]
                    assert len(img) == sc.img_tokens, (len(img), sc.img_tokens)
                    chat = texts[b]
                    tail = chat[chat.index(it["prompt"]):]
                    e = sc.tok(tail, add_special_tokens=False, return_offsets_mapping=True)
                    base = len(ids) - len(e["input_ids"])
                    assert ids[base:] == e["input_ids"]
                    r0 = tail.index("Object codes:")
                    readout = [base + k for k, (x, y) in enumerate(e["offset_mapping"]) if y > r0 and y > x]
                    readout = sorted(set(readout) | {len(ids) - 1})
                    keys = {"ko_q": it["tok_q"], "ko_s": it["tok_s"], "ko_c": it["tok_c"]}[arm]
                    dev = enc["input_ids"].device
                    pairs.append((torch.tensor(readout, device=dev), torch.tensor([img[k] for k in keys], dtype=torch.long, device=dev)))
                return

            ch = [it for it in ch if it["masked"][arm] is not None]
            if not ch:
                continue
            res, _ = sc.score_pairs([(it["masked"][arm], it["prompt"]) for it in ch], [it["key"] for it in ch],
                                    [it["opts"] for it in ch], [it["target"] for it in ch],
                                    [str(j) for j in range(len(ch))], pre_forward=pre, use_vis_cache=False)
            iv.clear()
            for it, r in zip(ch, res):
                row = {k: it[k] for k in ("image_id", "fam", "kind", "side", "target", "orig", "other", "first")}
                row.update(arm=arm, layer=a.layer, pred=r["pred"], correct=r["correct"], capture=r["pred"] == it["orig"],
                           option_mass=r["option_mass"], n_q=len(it["tok_q"]), n_s=len(it["tok_s"]))
                fh.write(json.dumps(row) + "\n")
    print(f"done {arm}: {len(items)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
