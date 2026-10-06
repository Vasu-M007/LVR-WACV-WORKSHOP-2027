"""Importable item construction for the COCO swap task (same logic as coco_swap.py)."""
import io, json, math, random
from PIL import Image
from gridsim.grid import TOKEN_PX

COCO = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"]
CODE_POOL = list("ABCDEFGHJKLMNPQRSTUVWXYZ")
FAMS = ["readback_left", "readback_right", "swap_left", "swap_right", "swap3_left", "swap3_right"]



def build_coco_items(sc, lo=0, hi=101, fams=FAMS):
    side = int(round(math.sqrt(sc.img_tokens)))
    S = TOKEN_PX[sc.family] * 18
    cands = json.load(open("experiments/escape/coco_candidates.json"))["two"][lo:hi + 1]
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    need = {c["image_id"] for c in cands}
    imgs = {}
    for f in sorted({c["shard"] for c in cands}):
        t = pq.read_table(hf_hub_download("detection-datasets/coco", f, repo_type="dataset"), columns=["image_id", "image"])
        for r in t.to_pylist():
            if r["image_id"] in need:
                imgs[r["image_id"]] = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
    class _A: pass
    a = _A(); a.fams = fams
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
            items.append(dict(image_id=c["image_id"], fam=fam, kind=kind, side=sideq, target=target, orig=here["cat"],
                              first=first["cat"],
                              other=other["cat"], prompt="\n".join(lines), image=im, opts={cb[o]: o for o in opts_names},
                              tok_q=toks[here["cat"]], tok_s=toks[other["cat"]],
                              tok_c=r2.sample(bg, min(n_q, len(bg))), key=("coco", c["image_id"])))
    
    
    return items
