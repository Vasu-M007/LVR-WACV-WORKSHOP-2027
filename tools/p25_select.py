"""P25 (CLEVR scene interchange with tag, position, shape and role varied independently): frozen scene selection and
pairing, written before any model output on these scenes.

Why: P23's pairing rule made the source's addressed object share its shape with the target object that carries the same
tag, so the registered cross-layout address test could not tell a tag reference from shape-keyed retrieval. P25 pairs
fresh scenes so that, in the target scene, the object carrying the source's addressed tag (NAME), the object nearest the
source's addressed object (POSITION) and the object the target's own instruction copies from (ROLE) are three different
objects with three different unique colours, and whether the NAME object shares the source object's shape is set by
design (half the pairs congruent, half incongruent).

Input: the official CLEVR v1.0 validation scene file (CC BY 4.0). Metadata only; no model output is read.
  1. Exclude every scene selected by P21 or P23 (development, confirmation and reserve) and every scene whose image was
     fetched for P21 or P23, so no P25 scene was ever shown to a model.
  2. Order the remaining scenes by sha256("p25scene-<image_index>"); labellable objects as in P23.
  3. A scene is usable if it has >= 4 labellable objects and >= 5 objects. Role assignments (q, b, d, e) are distinct
     labellable objects; candidate assignments ordered by sha256("p25roles-<image_index>-<q>-<b>-<d>-<e>"), the first
     150 kept.
  4. Partition before pairing: the first 80 usable scenes are development, the next 1400 confirmation; pairs are formed
     within a partition, greedily in partition order; for each scene the condition with fewer pairs so far is tried first
     (INCONGRUENT on ties), then the other, so the two conditions stay balanced. Selection stops at 16 development and
     200 confirmation pairs. A scene is paired with the first later unpaired scene for which role assignments of the two
     scenes satisfy, in BOTH directions (S = source, T = target):
       colour:   T.q, T.b, T.e and P (below) are four different objects whose colours are unique in T and different
                 from each other; the source's two answers (S.b's colour for the whole copy s0, S.q's colour for the
                 control sf) are not among these four colours;
       position: P = the object of T (any object, tagged or not) nearest in the image to S.b's pixel location, at least
                 20 px nearer than the second-nearest object; P is none of T.q, T.b, T.d, T.e;
       shape:    CONGRUENT: T.b.shape == S.b.shape; INCONGRUENT: T.b.shape != S.b.shape (the relation is symmetric);
       code books (rule 6) exist.
  5. Tags: per pair, the roles q, b, d, e get the same tag numbers in both scenes (a random permutation of 1..4, seed
     "p25tags-<pair>"); other labellable objects get 5.. in hash order; objects that are not labellable carry no tag.
  6. Colour code books, per pair and direction: for each source answer colour v (S.b's, S.q's), the target's letter of
     v differs from the source's letter of v, and the source's letter of v names, in the target's book, a colour that is
     none of T.q, T.b, T.e, P. So correct, name, position, role, content and letter predictions are distinct colours.
Usage: python3 -I tools/p25_select.py <CLEVR_val_scenes.json> <p21_scenes.json> <p23_pairs.json> <fetched_dir>...
       --out <out.json>"""
import hashlib
import itertools
import json
import math
import os
import random
import sys

H = lambda s: hashlib.sha256(s.encode()).hexdigest()
CODE_POOL = list("BDFGHJKLMNPQRSTVWXZ")
COLORS = ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"]
N_DEV_SCENES, N_CONF_SCENES = 80, 1400
N_DEV_PAIRS, N_CONF_PAIRS = 16, 200
MARGIN = 20
N_ROLESETS = 150


def labellable(O):
    """As tools/p23_select.py: centre >= 60 px from every other centre; tag >= 25 px outside every other object's disk."""
    rad = [(900 if o["size"] == "large" else 480) / o["pixel_coords"][2] for o in O]
    tagpos = [(min(max(2 * o["pixel_coords"][0], 22), 938), max(2 * o["pixel_coords"][1] - rad[i] - 22, 20))
              for i, o in enumerate(O)]
    lab = [i for i, o in enumerate(O)
           if all(math.dist(o["pixel_coords"][:2], p["pixel_coords"][:2]) >= 60 for j, p in enumerate(O) if j != i)
           and all(math.dist(tagpos[i], (2 * p["pixel_coords"][0], 2 * p["pixel_coords"][1])) >= rad[j] + 25
                   for j, p in enumerate(O) if j != i)]
    return lab, tagpos


def unique_colour(O, i):
    return sum(o["color"] == O[i]["color"] for o in O) == 1


def role_sets(s, lab):
    O = s["objects"]
    out = [r for r in itertools.permutations(lab, 4)
           if unique_colour(O, r[0]) and unique_colour(O, r[1]) and unique_colour(O, r[3])
           and len({O[r[0]]["color"], O[r[1]]["color"], O[r[3]]["color"]}) == 3]
    out.sort(key=lambda r: H(f"p25roles-{s['image_index']}-" + "-".join(map(str, r))))
    return out[:N_ROLESETS]


def nearest(T, xy):
    d = sorted((math.dist(o["pixel_coords"][:2], xy), i) for i, o in enumerate(T["objects"]))
    return d[0][1], d[1][0] - d[0][0]


def direction_ok(S, rs, T, rt, cond):
    """rs, rt: (q, b, d, e) object indices. Returns the position object of T or None."""
    OS, OT = S["objects"], T["objects"]
    q, b, d, e = rt
    sb = OS[rs[1]]
    p, gap = nearest(T, sb["pixel_coords"][:2])
    if gap < MARGIN or p in rt or not unique_colour(OT, p):
        return None
    cand = {OT[i]["color"] for i in (q, b, e, p)}
    if len(cand) < 4:
        return None
    if sb["color"] in cand or OS[rs[0]]["color"] in cand:
        return None
    same = OT[b]["shape"] == sb["shape"]
    if (cond == "congruent") != same:
        return None
    return p


def colour_books(S, rs, T, rt, p, seed):
    """(source book, target book) per rule 6, or None."""
    rng = random.Random(seed)
    tc = {T["objects"][i]["color"] for i in (rt[0], rt[1], rt[3], p)}
    srcv = [S["objects"][rs[1]]["color"], S["objects"][rs[0]]["color"]]
    for _ in range(3000):
        sbook = dict(zip(COLORS, rng.sample(CODE_POOL, 8)))
        tbook = dict(zip(COLORS, rng.sample(CODE_POOL, 8)))
        tdec = {l: c for c, l in tbook.items()}
        if all(tbook[v] != sbook[v] and sbook[v] in tdec and tdec[sbook[v]] not in tc for v in srcv):
            return sbook, tbook
    return None


def try_pair(A, B, cond, pid):
    for ra in A["roles"]:
        for rb in B["roles"]:
            pa = direction_ok(A["s"], ra, B["s"], rb, cond)       # A source, B target
            if pa is None:
                continue
            pb = direction_ok(B["s"], rb, A["s"], ra, cond)       # B source, A target
            if pb is None:
                continue
            bk01 = colour_books(A["s"], ra, B["s"], rb, pa, f"p25books-{pid}-01")
            bk10 = colour_books(B["s"], rb, A["s"], ra, pb, f"p25books-{pid}-10")
            if bk01 and bk10:
                return ra, rb, pa, pb, bk01, bk10
    return None


if __name__ == "__main__":
    args = sys.argv[1:]
    out_path = args[args.index("--out") + 1]
    args = args[:args.index("--out")]
    scenes = json.load(open(args[0]))["scenes"]
    used = {s["image_index"] for s in json.load(open(args[1]))}
    p23 = json.load(open(args[2]))
    used |= {m["image_index"] for p in p23["pairs"] for m in p["members"]} | {r["image_index"] for r in p23["reserve"]}
    fetched = set()
    for dr in args[3:]:
        fetched |= {int(f.split("_")[-1].split(".")[0]) for f in os.listdir(dr) if f.endswith(".png")}
    pool = [s for s in scenes if s["image_index"] not in used and s["image_index"] not in fetched]
    pool.sort(key=lambda s: H(f"p25scene-{s['image_index']}"))
    usable = []
    for s in pool:
        lab, tagpos = labellable(s["objects"])
        if len(lab) < 4 or len(s["objects"]) < 5:
            continue
        rs = role_sets(s, lab)
        if rs:
            usable.append(dict(s=s, lab=lab, tagpos=tagpos, roles=rs))
        if len(usable) == N_DEV_SCENES + N_CONF_SCENES:
            break
    parts = {"dev": (usable[:N_DEV_SCENES], N_DEV_PAIRS), "conf": (usable[N_DEV_SCENES:], N_CONF_PAIRS)}
    out = dict(rule=__doc__, excluded_used=len(used), excluded_fetched=len(fetched), pairs=[], unpaired={})
    pid = 0
    for part, (U, cap) in parts.items():
        paired, k, nc = set(), 0, {"incongruent": 0, "congruent": 0}
        for i, A in enumerate(U):
            if k == cap:
                break
            if i in paired:
                continue
            order = ["incongruent", "congruent"] if nc["incongruent"] <= nc["congruent"] else ["congruent", "incongruent"]
            hit = None
            for cond in order:
                for j in range(i + 1, len(U)):
                    if j in paired:
                        continue
                    r = try_pair(A, U[j], cond, pid)
                    if r is not None:
                        hit = (j, r)
                        break
                if hit is not None:
                    break
            if hit is None:
                continue
            nc[cond] += 1
            j, (ra, rb, pa, pb, bk01, bk10) = hit
            paired |= {i, j}
            perm = random.Random(f"p25tags-{pid}").sample(range(1, 5), 4)
            members = []
            for X, r, ppos in ((A, ra, pb), (U[j], rb, pa)):
                s = X["s"]
                tags = {r[n]: perm[n] for n in range(4)}
                rest = sorted([o for o in X["lab"] if o not in r], key=lambda o: H(f"p25label-{s['image_index']}-{o}"))
                tags.update({o: 5 + n for n, o in enumerate(rest)})
                # ppos: the position object of THIS scene when it is the target (pb for A, pa for B)
                members.append(dict(image_index=s["image_index"], image_filename=s["image_filename"], objects=s["objects"],
                                    roles=dict(zip("qbde", r)), pos_as_target=ppos,
                                    tags={str(k2): v for k2, v in tags.items()},
                                    tagpos={str(o): X["tagpos"][o] for o in X["lab"]}))
            books = {"01": dict(source_color=bk01[0], target_color=bk01[1]),
                     "10": dict(source_color=bk10[0], target_color=bk10[1])}
            out["pairs"].append(dict(pair=pid, split=part, cond=cond, members=members, colour_books=books))
            pid += 1
            k += 1
        out["unpaired"][part] = len(U) - len(paired)
        print(part, "pairs", k, flush=True)
    json.dump(out, open(out_path, "w"))
    n = {(p["split"], p["cond"]): 0 for p in out["pairs"]}
    for p in out["pairs"]:
        n[(p["split"], p["cond"])] += 1
    print(n)
