"""P23 (CLEVR scene interchange): frozen scene selection and pairing, written before any model output on these scenes.

Input: the official CLEVR v1.0 validation scene file (CC BY 4.0). Metadata only; no model output is read.
  1. Exclude every scene selected by P21 (tools/p21_select.py: development, confirmation and reserve, 270 scenes) and
     every scene whose image was fetched for P21 (data_ext/clevr/CLEVR_v1.0/images/val), so no P23 scene was ever shown
     to a model.
  2. Order the remaining validation scenes by sha256("p23scene-<image_index>"); labellable objects as in P21 (centre
     >= 60 px from every other centre; the tag >= 25 px outside every other object's disk, at 2x scale).
  3. A scene is usable if it has >= 5 labellable objects and a role assignment (q, b, c, d, e) of distinct labellable
     objects with q, b, c of three different colours and three different shapes, and d, e differing in colour or shape.
     Candidate assignments are ordered by sha256("p23roles-<image_index>-<q>-<b>-<c>-<d>-<e>").
  4. Partition before pairing: the first 48 usable scenes are development, the next 320 confirmation (a further 80 are a
     reserve, used only to replace scenes whose image cannot be fetched or fails the render audit, in order).
  5. Pairs are formed within a partition, greedily in partition order: a scene is paired with the first later unpaired
     scene for which some role assignment of each satisfies, in BOTH directions,
       colour: the six colours of (q, b, c) in the two scenes are all different;
       shape:  S.shape[c] == T.shape[q] and T.shape[c] == S.shape[q]
     (so a source's split-copy shape answer equals the target's stale value, never its value at b or c). Scenes left
     unpaired are dropped (counted). Pairs never share a scene.
  6. Tags: per pair, the roles q, b, c, d, e get the same tag numbers in both scenes (a random permutation of 1..5,
     seed "p23tags-<pair>"); other labellable objects get the numbers 6.. in hash order. Swapped-tag overlay (target
     reference-frame extension): the numbers of b and c are exchanged, nothing else changes.
  7. Code books (colour questions): per pair and direction the target's letters are drawn so that, for every colour v
     among the source's (q, b, c), the target's letter of v differs from the source's letter of v and the source's
     letter of v names, in the target's code book, a colour outside the target's (q, b, c). So address, content,
     letter, stale and other-source predictions are five different colours. Shape questions use disjoint letter sets
     in the two scenes of a pair (a copied source letter is outside the target's code book).
Usage: python3 -I tools/p23_select.py <CLEVR_val_scenes.json> <p21_scenes.json> <images_dir> <out.json>"""
import hashlib
import itertools
import json
import math
import os
import random
import sys

H = lambda s: hashlib.sha256(s.encode()).hexdigest()
CODE_POOL = list("BDFGHJKLMNPQRSTVWXZ")   # same pool as gridsim.grid.CODE_POOL (checked in p23_validate.py)
COLORS = ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"]
N_DEV, N_CONF, N_RES = 48, 320, 80


def labellable(O):
    rad = [(900 if o["size"] == "large" else 480) / o["pixel_coords"][2] for o in O]
    tagpos = [(min(max(2 * o["pixel_coords"][0], 22), 938), max(2 * o["pixel_coords"][1] - rad[i] - 22, 20))
              for i, o in enumerate(O)]
    lab = [i for i, o in enumerate(O)
           if all(math.dist(o["pixel_coords"][:2], p["pixel_coords"][:2]) >= 60 for j, p in enumerate(O) if j != i)
           and all(math.dist(tagpos[i], (2 * p["pixel_coords"][0], 2 * p["pixel_coords"][1])) >= rad[j] + 25
                   for j, p in enumerate(O) if j != i)]
    return lab, tagpos


def role_sets(s, lab):
    O = s["objects"]
    out = []
    for q, b, c in itertools.permutations(lab, 3):
        if len({O[q]["color"], O[b]["color"], O[c]["color"]}) < 3 or len({O[q]["shape"], O[b]["shape"], O[c]["shape"]}) < 3:
            continue
        for d, e in itertools.permutations([i for i in lab if i not in (q, b, c)], 2):
            if (O[d]["color"], O[d]["shape"]) != (O[e]["color"], O[e]["shape"]):
                out.append((q, b, c, d, e))
    return sorted(out, key=lambda r: H(f"p23roles-{s['image_index']}-" + "-".join(map(str, r))))


def compatible(S, rs, T, rt):
    cs = {S["objects"][i]["color"] for i in rs[:3]}
    ct = {T["objects"][i]["color"] for i in rt[:3]}
    if cs & ct:
        return False
    sh = lambda X, r, k: X["objects"][r[k]]["shape"]
    return sh(S, rs, 2) == sh(T, rt, 0) and sh(T, rt, 2) == sh(S, rs, 0)


def colour_books(S, rs, T, rt, seed):
    """Target code book for colour questions given the source's (see rule 7); returns (source book, target book)."""
    rng = random.Random(seed)
    for _ in range(10000):
        sl = rng.sample(CODE_POOL, 8)
        sbook = dict(zip(COLORS, sl))
        tl = rng.sample(CODE_POOL, 8)
        tbook = dict(zip(COLORS, tl))
        tdec = {l: c for c, l in tbook.items()}
        tq = {T["objects"][i]["color"] for i in rt[:3]}
        ok = True
        for i in rs[:3]:
            v = S["objects"][i]["color"]
            if tbook[v] == sbook[v] or tdec.get(sbook[v]) in tq or sbook[v] not in tdec:
                ok = False
                break
        if ok:
            return sbook, tbook
    raise RuntimeError("no code book")


if __name__ == "__main__":
    scenes = json.load(open(sys.argv[1]))["scenes"]
    used = {s["image_index"] for s in json.load(open(sys.argv[2]))}
    fetched = {int(f.split("_")[-1].split(".")[0]) for f in os.listdir(sys.argv[3]) if f.endswith(".png")}
    scenes = [s for s in scenes if s["image_index"] not in used and s["image_index"] not in fetched]
    scenes.sort(key=lambda s: H(f"p23scene-{s['image_index']}"))
    usable = []
    for s in scenes:
        lab, tagpos = labellable(s["objects"])
        if len(lab) < 5:
            continue
        rs = role_sets(s, lab)
        if rs:
            usable.append(dict(s=s, lab=lab, tagpos=tagpos, roles=rs))
        if len(usable) == N_DEV + N_CONF + N_RES:
            break
    parts = {"dev": usable[:N_DEV], "conf": usable[N_DEV:N_DEV + N_CONF], "reserve": usable[N_DEV + N_CONF:]}
    out = dict(rule=__doc__, excluded_p21=len(used), excluded_fetched=len(fetched), pairs=[], unpaired={})
    pid = 0
    for part in ("dev", "conf"):
        U = parts[part]
        paired = set()
        for i, A in enumerate(U):
            if i in paired:
                continue
            hit = None
            for j in range(i + 1, len(U)):
                if j in paired:
                    continue
                B = U[j]
                for ra in A["roles"]:
                    rb = next((r for r in B["roles"] if compatible(A["s"], ra, B["s"], r) and compatible(B["s"], r, A["s"], ra)), None)
                    if rb is not None:
                        hit = (j, ra, rb)
                        break
                if hit:
                    break
            if not hit:
                continue
            j, ra, rb = hit
            paired |= {i, j}
            perm = random.Random(f"p23tags-{pid}").sample(range(1, 6), 5)
            members = []
            for X, r in ((A, ra), (U[j], rb)):
                s = X["s"]
                tags = {r[k]: perm[k] for k in range(5)}
                rest = sorted([o for o in X["lab"] if o not in r], key=lambda o: H(f"p23label-{s['image_index']}-{o}"))
                tags.update({o: 6 + n for n, o in enumerate(rest)})
                members.append(dict(image_index=s["image_index"], image_filename=s["image_filename"], objects=s["objects"],
                                    roles=dict(zip("qbcde", r)), tags={str(k): v for k, v in tags.items()},
                                    tagpos={str(o): X["tagpos"][o] for o in X["lab"]}))
            books = {}
            for d, (si, ti) in (("01", (0, 1)), ("10", (1, 0))):
                S, T = members[si], members[ti]
                rs = [S["roles"][k] for k in "qbcde"]
                rt = [T["roles"][k] for k in "qbcde"]
                sb, tb = colour_books(S, rs, T, rt, f"p23books-{pid}-{d}")
                books[d] = dict(source_color=sb, target_color=tb)
            shp = random.Random(f"p23shape-{pid}").sample(CODE_POOL, 6)
            out["pairs"].append(dict(pair=pid, split=part, members=members, colour_books=books,
                                     shape_letters=[shp[:3], shp[3:]]))
            pid += 1
        out["unpaired"][part] = len(U) - len(paired)
    out["reserve"] = [dict(image_index=X["s"]["image_index"]) for X in parts["reserve"]]
    json.dump(out, open(sys.argv[4], "w"))
    print({p: sum(x["split"] == p for x in out["pairs"]) for p in ("dev", "conf")}, "pairs; unpaired", out["unpaired"])
