"""P21 (PREREG amendment 32): does the split-source over-update transfer to rendered 3-D scenes? (CLEVR forward update)

Scenes: official CLEVR v1.0 validation images and scene metadata (CC BY 4.0), selected by the frozen rule in
tools/p21_select.py (copier A, colour source B, shape source C: three colours, three shapes, A's material differs from
B's; every labellable object carries a neutral number tag, drawn here). Only the initial image is shown; the change is described in
words that name objects by their tags, never their attributes. Each object has a colour (8 values), a shape (cube,
sphere, cylinder) and a material (rubber, metal); every question asks one attribute of one object as a letter code
(all values of that attribute listed; letters per item).
Families (copier A):
  RB    readback of each attribute of A, B and C
  S0    "Object A takes the color, the shape and the material of object B."                      (positive control)
  S1c   "Object A takes the color of object B; its shape and material do not change."
  S2cs  "Object A takes the color of object B and the shape of object C; its material does not change."
  S2sc  the same with the shape clause first
  M0    "Compare objects A, B and C; nothing changes."                                           (mention only)
  AO    readback of the colour of a tag shown in ANOTHER selected scene's image (answers should follow the image)
Material after S1c / S2 is the untouched attribute: B's material there is a whole-object over-update.
Conditions: A (image) and N (no image: the same text without the image; chance-level control).
Usage: python experiments/transfer/p21_clevr.py --model internvl3.5-8b --prefix "Answer: **" --split dev --exp p21_dev"""
import argparse
import json
import os
import random
import time

from PIL import Image, ImageDraw, ImageFont

from gridsim.grid import CODE_POOL

ROOT = "data_ext/clevr"
VALUES = {"color": ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"],
          "shape": ["cube", "sphere", "cylinder"], "material": ["rubber", "metal"]}
ATTRS = ["color", "shape", "material"]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
HEAD_A = ("The image shows several objects on a floor. Some objects carry a white tag with a number. Every object has a "
          "color, a shape (cube, sphere or cylinder) and a material (rubber or metal).")
HEAD_N = ("Several objects stand on a floor. Some objects carry a tag with a number. Every object has a color, a shape "
          "(cube, sphere or cylinder) and a material (rubber or metal).")


def scenes(split):
    return [s for s in json.load(open(f"{ROOT}/p21_scenes.json")) if s["split"] == split]


def tag(s, i):
    """The number tag of object i (labels are stored with string keys)."""
    return s["labels"][str(i)]


def render(s):
    """CLEVR image (480x320) upscaled to 960x640 with a number tag above every labellable object."""
    im = Image.open(f"{ROOT}/CLEVR_v1.0/images/val/{s['image_filename']}").convert("RGB").resize((960, 640), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, 26)
    for i, (cx, cy) in s["tagpos"].items():
        n = str(tag(s, i))
        w = 22 if len(n) == 1 else 36
        d.rectangle([cx - w // 2 - 4, cy - 16, cx + w // 2 + 4, cy + 16], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
        d.text((cx, cy), n, fill=(0, 0, 0), font=font, anchor="mm")
    return im


def ops_text(seq, A, B, C):
    return {"S0": f"Object {A} takes the color, the shape and the material of object {B}.",
            "S1c": f"Object {A} takes the color of object {B}; its shape and material do not change.",
            "S2cs": f"Object {A} takes the color of object {B} and the shape of object {C}; its material does not change.",
            "S2sc": f"Object {A} takes the shape of object {C} and the color of object {B}; its material does not change.",
            "M0": f"Compare objects {min(A, B, C)}, {sorted((A, B, C))[1]} and {max(A, B, C)}; nothing changes."}[seq]


def final(s, seq):
    O, a, b, c = s["objects"], s["A"], s["B"], s["C"]
    src = {"S0": (b, b, b), "S1c": (b, a, a), "S2cs": (b, c, a), "S2sc": (b, c, a), "M0": (a, a, a)}[seq]
    return {f: O[i][f] for f, i in zip(ATTRS, src)}


def codeline(attr, key):
    rng = random.Random(key)
    vals = VALUES[attr][:]
    rng.shuffle(vals)
    letters = rng.sample(CODE_POOL, len(vals))
    return dict(zip(letters, vals)), f"{attr.capitalize()} codes: " + ", ".join(f"{v} = {l}" for l, v in zip(letters, vals)) + "."


def items(split):
    S = scenes(split)
    out = []
    for n, s in enumerate(S):
        O = s["objects"]
        A, B, C = tag(s, s["A"]), tag(s, s["B"]), tag(s, s["C"])
        base = dict(scene=s["image_index"], split=split, A=A, B=B, C=C,
                    vals={k: {f: O[i][f] for f in ATTRS} for k, i in (("A", s["A"]), ("B", s["B"]), ("C", s["C"]))})
        for cond in ("A", "N"):
            head = HEAD_A if cond == "A" else HEAD_N
            for who, idx in (("A", s["A"]), ("B", s["B"]), ("C", s["C"])):
                for attr in ATTRS:
                    opts, cl = codeline(attr, f"p21code-{s['image_index']}-RB-{who}-{attr}-{cond}")
                    out.append(dict(base, id=f"p21|{cond}|{s['image_index']}|RB|{who}|{attr}", cond=cond, seq="RB",
                                    who=who, attr=attr, target=O[idx][attr], opts=opts, image=s["image_index"],
                                    prompt="\n".join([head, cl, f"What is the code of the {attr} of object {tag(s, idx)}? "
                                                                "Answer with one letter."])))
            for seq in ("S0", "S1c", "S2cs", "S2sc", "M0"):
                fin = final(s, seq)
                for attr in ATTRS:
                    opts, cl = codeline(attr, f"p21code-{s['image_index']}-{seq}-{attr}-{cond}")
                    out.append(dict(base, id=f"p21|{cond}|{s['image_index']}|{seq}|A|{attr}", cond=cond, seq=seq,
                                    who="A", attr=attr, target=fin[attr], opts=opts, image=s["image_index"],
                                    prompt="\n".join([head, "Then the following change happens:",
                                                      "1. " + ops_text(seq, A, B, C), cl,
                                                      f"After the change, what is the code of the {attr} of object {A}? "
                                                      "Answer with one letter."])))
        # another scene's image: readback of the colour of a tag present in both scenes (answer follows the image shown)
        o = S[(n + len(S) // 2) % len(S)]
        k = min(len(s["labels"]), len(o["labels"]))
        t = random.Random(f"p21ao-{s['image_index']}").randint(1, k)
        oi = next(int(i) for i, v in o["labels"].items() if v == t)
        opts, cl = codeline("color", f"p21code-{s['image_index']}-AO")
        out.append(dict(base, id=f"p21|A|{s['image_index']}|AO|{t}|color", cond="A", seq="AO", who=str(t), attr="color",
                        target=o["objects"][oi]["color"], opts=opts, image=o["image_index"],
                        prompt="\n".join([HEAD_A, cl, f"What is the code of the color of object {t}? Answer with one letter."])))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--exp", default="p21_dev")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from gridsim.harness import Scorer
    sc = Scorer(a.model, answer_prefix=a.prefix)
    IT = items(a.split)
    if a.limit:
        IT = IT[:a.limit] + [x for x in IT if x["cond"] == "A"][:a.limit]
    out = f"results/{a.model}/{a.exp}{'_smoke' if a.limit else ''}.jsonl"
    done = set()
    if os.path.exists(out) and not a.limit:
        done = {json.loads(l)["id"] for l in open(out)}
    IT = [x for x in IT if x["id"] not in done]
    allsc = {s["image_index"]: s for s in json.load(open(f"{ROOT}/p21_scenes.json"))}
    imgs = {}

    def image(i):
        if i not in imgs:
            imgs[i] = render(allsc[i])
        return imgs[i]
    t0 = time.time()
    print(f"{a.model} P21 ({a.split}): {len(IT)} items", flush=True)
    with open(out, "w" if a.limit else "a") as fh:
        for cond in ("N", "A"):
            sub = [x for x in IT if x["cond"] == cond]
            for i in range(0, len(sub), a.bs):
                ch = sub[i:i + a.bs]
                pairs = [(image(x["image"]) if cond == "A" else None, x["prompt"]) for x in ch]
                res, _ = sc.score_pairs(pairs, [None] * len(ch), [x["opts"] for x in ch], [x["target"] for x in ch],
                                        [x["id"] for x in ch], use_vis_cache=False)
                for x, r in zip(ch, res):
                    row = {k: x[k] for k in ("id", "cond", "scene", "split", "seq", "who", "attr", "A", "B", "C", "vals",
                                             "target", "image")}
                    row.update(model=a.model, pred=r["pred"], correct=r["correct"], option_mass=r["option_mass"])
                    fh.write(json.dumps(row) + "\n")
                fh.flush()
            print(f"done {cond}: {len(sub)} items, {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)
