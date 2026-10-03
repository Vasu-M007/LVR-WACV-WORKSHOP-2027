"""Photo version of the tile-swap task (P10): each tile shows a natural photo of an object instead of a colour.

Photos come from Imagenette (fast.ai, imagenette2-320, Apache-2.0; 10 ImageNet classes), validation split, in
data/objects/ (git-ignored; fetch with the URL below). Each grid uses 9 of the 10 classes, one random photo per class,
both chosen by a seeded generator per grid id. Tiles have exactly the geometry of the colour grid (GridSpace.render:
cell edges on visual-token edges, 12% border), so the image-token positions of each tile are unchanged. Prompts are the
swap prompts with "object" in place of "color"; answers are codebook letters (code mode only).

  curl -O https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz && tar xzf imagenette2-320.tgz -C data/objects"""
import os
import random

from PIL import Image

from gridsim.grid import TOKEN_PX, make_codebook
from gridsim.swaps import NAMES, PAIRS, apply, families, hops, step_text

ROOT = "data/objects/imagenette2-320/val"
CLASSES = {"n01440764": "fish", "n02102040": "dog", "n02979186": "cassette player", "n03000684": "chainsaw",
           "n03028079": "church", "n03394916": "horn", "n03417042": "truck", "n03425413": "gas pump",
           "n03445777": "golf ball", "n03888257": "parachute"}
OBJECTS = list(CLASSES.values())
INSTRUCTION = ("Apply the following operations to the grid, in order. Each operation moves whole tiles; "
               "tiles keep their photo.")


def grid_objects(g):
    """(9 object names in cell order, 9 photo paths) for grid g."""
    rng = random.Random(f"obj-{g}")
    wnids = rng.sample(sorted(CLASSES), 9)
    paths = [f"{ROOT}/{w}/{rng.choice(sorted(os.listdir(f'{ROOT}/{w}')))}" for w in wnids]
    return [CLASSES[w] for w in wnids], paths


def _square(im):
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


def render(paths, family, tokens_per_side=18, border_frac=0.12, bg=(200, 200, 200), n=3):
    """Same geometry as GridSpace.render, with a centre-cropped photo in each tile's inner square."""
    cell = TOKEN_PX[family] * (tokens_per_side // n)
    img = Image.new("RGB", (cell * n, cell * n), bg)
    pad = int(cell * border_frac)
    for q, p in enumerate(paths):
        r, c = divmod(q, n)
        ph = _square(Image.open(p).convert("RGB")).resize((cell - 2 * pad, cell - 2 * pad), Image.LANCZOS)
        img.paste(ph, (c * cell + pad, r * cell + pad))
    return img


def labelled(names):
    return "\n".join(f"{NAMES[q]}: {names[q]}" for q in range(9))


def prompt(has_image, state_text, seq, q, codebook, order):
    head = (["The image shows a 3x3 grid of tiles; each tile shows a photo of one object."] if has_image else
            ["Here is a 3x3 grid of tiles; each tile shows a photo of one object:", state_text])
    cb = "Object codes: " + ", ".join(f"{o} = {codebook[o]}" for o in order) + "."
    where = f"the tile in the {NAMES[q]} cell"
    if not seq:   # readback
        return "\n".join(head + [cb, f"What is the code of the object in {where}? Answer with one letter."])
    steps = "\n".join(f"{i + 1}. {step_text(p)}" for i, p in enumerate(seq))
    return "\n".join(head + [INSTRUCTION, steps, cb,
                             f"After all the operations, what is the code of the object in {where}? Answer with one letter."])


def build(sc, cond, grids, fams=("minimal", "noncancel3"), readback=False):
    """Items with the fields of gridsim.positions.build, plus readback items (all 9 cells) when readback=True."""
    assert cond in ("A_img_grid", "L_txt_labelled")
    has_image = cond == "A_img_grid"
    items = []
    for g in grids:
        names, paths = grid_objects(g)
        image = render(paths, sc.family) if has_image else None
        text = None if has_image else labelled(names)
        cb, order = make_codebook(random.Random(f"objcode-{g}"), colours=names)   # the grid's 9 objects: chance 1/9
        common = dict(cond=cond, grid=g, names=names, image=image, key=("obj", g),   # photos differ per grid
                      opts={cb[o]: o for o in names})
        if readback:
            for q in range(9):
                items.append(dict(common, family="readback", seq=[], q=q, src=q, untouched=list(range(9)),
                                  target=names[q], orig=names[q], hops=0, prompt=prompt(has_image, text, [], q, cb, order)))
        rng = random.Random(f"swap-{g}")
        for net in rng.sample(PAIRS, 5):
            for f, (seq, fil) in families(net, rng).items():
                if f not in fams:
                    continue
                final = apply(seq)[-1]
                involved = {k for p in seq if isinstance(p, tuple) for k in p}
                for q in range(9):
                    if final[q] == q:
                        continue
                    items.append(dict(common, family=f, seq=seq, q=q, src=final[q],
                                      untouched=[k for k in range(9) if k not in involved], target=names[final[q]],
                                      orig=names[q], hops=hops(seq, q), prompt=prompt(has_image, text, seq, q, cb, order)))
    return items
