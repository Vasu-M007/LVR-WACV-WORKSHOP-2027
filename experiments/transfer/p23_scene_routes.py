"""P23: does the image-route interchange configuration of P19 transfer to rendered 3-D scenes, and what does the
transferred address refer to?

Scenes and pairs: tools/p23_select.py (fresh CLEVR v1.0 validation scenes, never shown to a model before; disjoint
pairs; roles q, b, c, d, e carry the same tag numbers in both scenes of a pair; colour code books constrained so that
the address, content, letter, stale and other-source predictions are five different colours). Objects are named only by
their number tags; operations name tags, never attributes. Two attributes are used: colour (8 values; primary) and
shape (3 values; secondary). Material is never mentioned.

--mode behaviour (no intervention; every scene of the split; conditions A = image, N = no image):
  RB    readback of the colour and the shape of q, b, c
  S0    "Object Q takes the color and the shape of object B."
  S2cs  "Object Q takes the color of object B and the shape of object C."      S2sc: shape clause first
  X1u   "Objects Q and B swap their shapes; their colors do not change." (asked: colour; and the colour version, asked:
        shape): the asked feature is untouched (correct = q's own value; intrusion = b's value; bystander = c's value)
  M1    "Objects Q and B are compared; nothing changes." (mention control matched to X1u)
  W     "Object D takes the color and the shape of object E." (unrelated update; the interchange targets' history)

--mode routes (P19's interchange, frozen layers): a TARGET on scene T asks feature f of q after W (correct: q's own
value). Its residual stream at the question positions ("After the change" to the answer position; tokens asserted
identical) is replaced at the input of one decoder layer by that of a SOURCE on the partner scene S with the same tags
and question: s2cs, s2sc (feature-specific route), s0 (whole copy from b; positive control), sf (W on S: control
source), x1u (the other feature of q and b exchanged: over-update route), self (identity). Patched layers: P19's L* and
its two neighbours (L* primary; neighbours reported only); identity at 0 and L*.
Swapped-tag overlay (reference-frame extension, at L* only): the same targets with the tags of b and c exchanged in
the target image (nothing else changes; the correct answer is unchanged); unpatched and patched with s0, s2cs, s2sc,
sf, x1u. A transferred reference to the tag predicts the answer follows the tag to the other object.
Usage: python experiments/transfer/p23_scene_routes.py --model internvl3.5-8b --prefix "Answer: **" --split dev
          --mode routes --layers 18,22,25 --lstar 22 [--tag dev] [--limit 4]
Writes results/<model>/p23_<mode>_<tag>.jsonl."""
import argparse
import json
import os
import random
import time

import torch
from PIL import Image, ImageDraw, ImageFont

PAIRS = "data/clevr/p23_pairs.json"   # committed copy of the tools/p23_select.py output (sha256 7998776a...)
IMDIR = "data_ext/clevr_p23/CLEVR_v1.0/images/val"
COLORS = ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"]
SHAPES = ["cube", "sphere", "cylinder"]
FEATS = ["color", "shape"]
OTHER = {"color": "shape", "shape": "color"}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
HEAD_A = ("The image shows several objects on a floor. Some objects carry a white tag with a number. Every object has a "
          "color and a shape (cube, sphere or cylinder).")
HEAD_N = ("Several objects stand on a floor. Some objects carry a tag with a number. Every object has a color and a "
          "shape (cube, sphere or cylinder).")
QSTART = "After the change"


def load(split):
    return [p for p in json.load(open(PAIRS))["pairs"] if p["split"] == split]


def tagmap(m, overlay="orig"):
    """object index (int) -> tag number; the swapped overlay exchanges the numbers of b and c."""
    t = {int(k): v for k, v in m["tags"].items()}
    if overlay == "swap":
        b, c = m["roles"]["b"], m["roles"]["c"]
        t[b], t[c] = t[c], t[b]
    return t


def render(m, overlay="orig"):
    """CLEVR image (480x320) upscaled to 960x640 with a number tag above every labellable object."""
    im = Image.open(f"{IMDIR}/{m['image_filename']}").convert("RGB").resize((960, 640), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, 26)
    tm = tagmap(m, overlay)
    for i, (cx, cy) in m["tagpos"].items():
        n = str(tm[int(i)])
        w = 22 if len(n) == 1 else 36
        d.rectangle([cx - w // 2 - 4, cy - 16, cx + w // 2 + 4, cy + 16], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
        d.text((cx, cy), n, fill=(0, 0, 0), font=font, anchor="mm")
    return im


def T(m, role):
    return m["tags"][str(m["roles"][role])]


def val(m, role, f):
    return m["objects"][m["roles"][role]][f]


def ops_text(seq, m, f=None):
    Q, B, C, D, E = (T(m, r) for r in "qbcde")
    return {"S0": f"Object {Q} takes the color and the shape of object {B}.",
            "S2cs": f"Object {Q} takes the color of object {B} and the shape of object {C}.",
            "S2sc": f"Object {Q} takes the shape of object {C} and the color of object {B}.",
            # X1u asked about f: the OTHER feature of q and b is exchanged
            "X1u": (f"Objects {Q} and {B} swap their shapes; their colors do not change." if f == "color" else
                    f"Objects {Q} and {B} swap their colors; their shapes do not change."),
            "M1": f"Objects {min(Q, B)} and {max(Q, B)} are compared; nothing changes.",
            "W": f"Object {D} takes the color and the shape of object {E}."}[seq]


def final(seq, m, f):
    """Correct value of feature f of q after seq (executor; independently recomputed in analysis/p23_validate.py)."""
    src = {"S0": "b", "S2cs": "b" if f == "color" else "c", "S2sc": "b" if f == "color" else "c", "X1u": "q",
           "M1": "q", "W": "q"}[seq]
    return val(m, src, f)


def codeline(f, book, key):
    """book: value -> letter. Listing order drawn per item."""
    vals = list(book)
    random.Random(key).shuffle(vals)
    return {book[v]: v for v in vals}, f"{f.capitalize()} codes: " + ", ".join(f"{v} = {book[v]}" for v in vals) + "."


def prompt(head, op, cl, f, Q):
    lines = [head]
    if op is not None:
        lines += ["Then the following change happens:", "1. " + op]
    lines += [cl, f"{QSTART}, what is the code of the {f} of object {Q}? Answer with one letter."]
    return "\n".join(lines)


def shape_book(p, idx, key):
    letters = p["shape_letters"][idx]
    shp = SHAPES[:]
    random.Random(key).shuffle(shp)
    return dict(zip(shp, letters))


def routes_groups(split):
    out = []
    for p in load(split):
        for d, (si, ti) in (("01", (0, 1)), ("10", (1, 0))):
            S, Tm = p["members"][si], p["members"][ti]
            for f in FEATS:
                if f == "color":
                    sbook, tbook = p["colour_books"][d]["source_color"], p["colour_books"][d]["target_color"]
                else:
                    sbook = shape_book(p, si, f"p23sb-{p['pair']}-{d}-s")
                    tbook = shape_book(p, ti, f"p23sb-{p['pair']}-{d}-t")
                key = f"{p['pair']}|{d}|{f}"
                topts, tcl = codeline(f, tbook, f"p23cl-{key}-t")
                tgt = dict(scene=Tm["image_index"], member=ti, prompt=prompt(HEAD_A, ops_text("W", Tm), tcl, f, T(Tm, "q")),
                           opts=topts, target=final("W", Tm, f), seq="W")
                src = {}
                for st, seq in (("s2cs", "S2cs"), ("s2sc", "S2sc"), ("s0", "S0"), ("sf", "W"), ("x1u", "X1u")):
                    sopts, scl = codeline(f, sbook, f"p23cl-{key}-{st}")
                    src[st] = dict(scene=S["image_index"], member=si, seq=seq, opts=sopts, target=final(seq, S, f),
                                   prompt=prompt(HEAD_A, ops_text(seq, S, f), scl, f, T(S, "q")))
                tv = {r: val(Tm, r, f) for r in "qbcde"}
                sv = {r: val(S, r, f) for r in "qbcde"}
                m_role = "b" if f == "color" else "c"
                out.append(dict(key=key, pair=p["pair"], dir=d, feat=f, m=m_role, o="c" if m_role == "b" else "b",
                                tvals=tv, svals=sv, T=Tm, S=S, target=tgt, src=src))
    return out


def behaviour_items(split):
    out = []
    for p in load(split):
        for mi, m in enumerate(p["members"]):
            for cond in ("A", "N"):
                head = HEAD_A if cond == "A" else HEAD_N
                for f in FEATS:
                    allv = COLORS if f == "color" else SHAPES
                    seqs = ["RB_q", "RB_b", "RB_c", "S0", "S2cs", "S2sc", "X1u", "M1", "W"]
                    if cond == "A":   # readback on the swapped-tag overlay (render validation for the extension)
                        seqs += ["RBs_q", "RBs_b", "RBs_c"]
                    for seq in seqs:
                        rng = random.Random(f"p23beh-{m['image_index']}-{cond}-{f}-{seq}")
                        book = dict(zip(allv, rng.sample(list("BDFGHJKLMNPQRSTVWXZ"), len(allv))))
                        opts, cl = codeline(f, book, f"p23behcl-{m['image_index']}-{cond}-{f}-{seq}")
                        if seq.startswith("RB"):
                            who = seq[-1]
                            pr = prompt(head, None, cl, f, T(m, who))
                            # on the swapped overlay the tag of b sits on c and vice versa
                            tgt = val(m, {"b": "c", "c": "b"}.get(who, who) if seq.startswith("RBs") else who, f)
                        else:
                            pr = prompt(head, ops_text(seq, m, f), cl, f, T(m, "q"))
                            tgt = final(seq, m, f)
                        out.append(dict(id=f"p23b|{cond}|{m['image_index']}|{seq}|{f}", pair=p["pair"], member=mi,
                                        overlay="swap" if seq.startswith("RBs") else "orig",
                                        scene=m["image_index"], cond=cond, seq=seq, feat=f, target=tgt, opts=opts,
                                        vals={r: val(m, r, f) for r in "qbcde"}, prompt=pr))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--mode", choices=["behaviour", "routes"], required=True)
    ap.add_argument("--layers", default="")
    ap.add_argument("--lstar", type=int, default=-1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from gridsim.harness import Scorer
    sc = Scorer(a.model, answer_prefix=a.prefix)
    tag = a.tag or a.split
    out_path = f"results/{a.model}/p23_{a.mode}_{'smoke' if a.limit else tag}.jsonl"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    allm = {(p["pair"], i): m for sp in ("dev", "conf") for p in load(sp) for i, m in enumerate(p["members"])}
    by_scene = {m["image_index"]: m for m in allm.values()}
    IMGS = {}

    def image(scene, overlay="orig"):
        if (scene, overlay) not in IMGS:
            IMGS[(scene, overlay)] = render(by_scene[scene], overlay)
        return IMGS[(scene, overlay)]

    t0 = time.time()
    if a.mode == "behaviour":
        IT = behaviour_items(a.split)
        if a.limit:
            IT = IT[:a.limit]
        done = set()
        if os.path.exists(out_path) and not a.limit:
            done = {json.loads(l)["id"] for l in open(out_path)}
        IT = [x for x in IT if x["id"] not in done]
        print(f"{a.model} P23 behaviour: {len(IT)} items", flush=True)
        with open(out_path, "w" if a.limit else "a") as fh:
            for cond in ("A", "N"):
                sub = [x for x in IT if x["cond"] == cond]
                for i in range(0, len(sub), a.bs):
                    b = sub[i:i + a.bs]
                    pairs = [(image(x["scene"], x["overlay"]) if cond == "A" else None, x["prompt"]) for x in b]
                    res, _ = sc.score_pairs(pairs, [None] * len(b), [x["opts"] for x in b], [x["target"] for x in b],
                                            [x["id"] for x in b], use_vis_cache=False)
                    for x, r in zip(b, res):
                        row = {k: v for k, v in x.items() if k not in ("prompt", "opts")}
                        row.update(model=a.model, pred=r["pred"], correct=r["correct"], option_mass=r["option_mass"],
                                   scores={k: round(v, 4) for k, v in r["scores"].items()}, opts=x["opts"],
                                   **{f"at_{k}": r["pred"] == v for k, v in x["vals"].items()})
                        fh.write(json.dumps(row) + "\n")
                    fh.flush()
                print(f"cond {cond}: {time.time() - t0:.0f} s", flush=True)
        print("DONE", flush=True)
        raise SystemExit

    # ---------------------------------------------------------------- routes (interchange)
    NL = sc.model.config.text_config.num_hidden_layers
    LAYERS = sorted({int(x) for x in a.layers.split(",")})
    LSTAR = a.lstar
    assert LSTAR in LAYERS
    SELF_LAYERS = [0, LSTAR]
    LAYER_MODS = next(m for n, m in sc.model.named_modules() if n.endswith(("language_model.layers", "text_model.layers")))
    assert len(LAYER_MODS) == NL and max(LAYERS) < NL
    STYPES = ["s2cs", "s2sc", "s0", "sf", "x1u"]
    SWAP_STYPES = ["s0", "s2cs", "s2sc", "sf", "x1u"]

    def qpos(prompt_text, ids_b):
        chat = sc.chat_text(prompt_text, True)
        tail = chat[chat.index(prompt_text):]
        s = prompt_text.index(QSTART)
        enc = sc.tok(tail, add_special_tokens=False, return_offsets_mapping=True)
        tids, offs = enc["input_ids"], enc["offset_mapping"]
        base = len(ids_b) - len(tids)
        if ids_b[base:] != tids:
            tail = chat[chat.index(prompt_text) + s:]
            enc = sc.tok(tail, add_special_tokens=False, return_offsets_mapping=True)
            tids, offs = enc["input_ids"], enc["offset_mapping"]
            base, s = len(ids_b) - len(tids), 0
        assert ids_b[base:] == tids, "prompt tokens do not match the end of the batch row"
        pos = [base + i for i, (x, y) in enumerate(offs) if y > s and y > x]
        assert pos and pos[-1] == len(ids_b) - 1
        return pos

    class Hooks:
        def __init__(self):
            self.handles = []

        def capture(self, rows_pos, layers):
            self.store = {l: [None] * len(rows_pos) for l in layers}

            def mk(l):
                def fn(mod, args):
                    h = args[0]
                    for b, p in enumerate(rows_pos):
                        self.store[l][b] = h[b, p].detach().clone()
                return fn
            self.handles = [LAYER_MODS[l].register_forward_pre_hook(mk(l)) for l in layers]

        def patch(self, layer, rows_pos, vecs):
            self.n_patched = 0

            def fn(mod, args):
                h = args[0].clone()
                for b, p in enumerate(rows_pos):
                    assert h[b, p].shape == vecs[b].shape
                    h[b, p] = vecs[b].to(h.dtype)
                self.n_patched += 1
                return (h,) + tuple(args[1:])
            self.handles = [LAYER_MODS[layer].register_forward_pre_hook(fn)]

        def clear(self):
            for h in self.handles:
                h.remove()
            self.handles = []

    HK = Hooks()

    def ids_rows(enc):
        return [enc["input_ids"][b].tolist() for b in range(enc["input_ids"].shape[0])]

    def run(items, opts, overlay="orig", setup=None):
        def pre(enc, texts):
            if setup is not None:
                setup(enc)
        try:
            res, _ = sc.score_pairs([(image(it["scene"], overlay), it["prompt"]) for it in items], [None] * len(items),
                                    opts, [it["target"] for it in items], list(range(len(items))), use_vis_cache=False,
                                    pre_forward=pre)
        finally:
            HK.clear()
        return res

    def capture_run(items, layers, overlay="orig"):
        pos, ids = [], []

        def setup(enc):
            for b, ids_b in enumerate(ids_rows(enc)):
                pos.append(qpos(items[b]["prompt"], ids_b))
                ids.append([ids_b[p] for p in pos[-1]])
            HK.capture(pos, layers)
        res = run(items, [it["opts"] for it in items], overlay, setup)
        return res, HK.store, ids

    GROUPS = routes_groups(a.split)
    if a.limit:
        GROUPS = GROUPS[:a.limit]
    done = set()
    if os.path.exists(out_path) and not a.limit:
        done = {json.loads(l)["id"] for l in open(out_path)}
    print(f"{a.model} P23 routes: {NL} layers, patch layers {LAYERS} (L* {LSTAR}), identity {SELF_LAYERS}; "
          f"{len(GROUPS)} target groups", flush=True)
    with open(out_path, "w" if a.limit else "a") as fh:
        for i in range(0, len(GROUPS), a.bs):
            gb = GROUPS[i:i + a.bs]
            if f"{gb[-1]['key']}|swap|self_end" in done:
                continue
            tb = [gr["target"] for gr in gb]
            cache, cids, sres = {}, {}, {}
            for st in STYPES:
                sres[st], cache[st], cids[st] = capture_run([gr["src"][st] for gr in gb], LAYERS)
            info = []
            for b, gr in enumerate(gb):
                pr = {}
                for st in STYPES:
                    s_it, sp = gr["src"][st], sres[st][b]["pred"]
                    letter = {v: k for k, v in s_it["opts"].items()}[sp]
                    pr[st] = dict(s_pred=sp, s_correct=sp == s_it["target"], s_letter=letter,
                                  s_role=next((r for r in "qbcde" if gr["svals"][r] == sp), None))
                info.append((pr, sorted({x["s_letter"] for x in pr.values()} - set(tb[b]["opts"]))))
            opts = [{**it["opts"], **{x: "x:" + x for x in extra}} for it, (_, extra) in zip(tb, info)]
            for overlay in ("orig", "swap"):
                pos_none, ids_none = [], []

                def setup_none(enc):
                    for b, ids_b in enumerate(ids_rows(enc)):
                        pos_none.append(qpos(tb[b]["prompt"], ids_b))
                        ids_none.append([ids_b[p] for p in pos_none[-1]])
                    HK.capture(pos_none, SELF_LAYERS)
                res_none = run(tb, opts, overlay, setup_none)
                self_cache = HK.store
                jobs = [("none", None)]
                if overlay == "orig":
                    jobs += [(st, l) for st in STYPES for l in LAYERS] + [("self", l) for l in SELF_LAYERS]
                else:
                    jobs += [(st, LSTAR) for st in SWAP_STYPES] + [("self", LSTAR)]
                for st, layer in jobs:
                    if st == "none":
                        res = res_none
                    else:
                        def setup_patch(enc, st=st, layer=layer):
                            pos_t = [qpos(it["prompt"], ids_b) for it, ids_b in zip(tb, ids_rows(enc))]
                            tids = [[ids_b[p] for p in pp] for ids_b, pp in zip(ids_rows(enc), pos_t)]
                            if st == "self":
                                assert tids == ids_none
                                vecs = [self_cache[layer][b] for b in range(len(tb))]
                            else:
                                assert tids == cids[st], "source and target question tokens differ"
                                vecs = [cache[st][layer][b] for b in range(len(tb))]
                            HK.patch(layer, pos_t, vecs)
                        res = run(tb, opts, overlay, setup_patch)
                        assert HK.n_patched == 1, "patch hook did not fire exactly once"
                    for b, (gr, r) in enumerate(zip(gb, res)):
                        t = gr["target"]
                        tv = dict(gr["tvals"])
                        if overlay == "swap":   # roles by the tag the object now carries: tag of b sits on old c
                            tagv = dict(tv, b=gr["tvals"]["c"], c=gr["tvals"]["b"])
                        else:
                            tagv = tv
                        pv = max((o for o in r["scores"] if not o.startswith("x:")), key=r["scores"].get)
                        top = max(r["scores"], key=r["scores"].get)
                        row = dict(id=f"{gr['key']}|{overlay}|{st}|{layer}", model=a.model, pair=gr["pair"], dir=gr["dir"],
                                   scene=t["scene"], s_scene=gr["S"]["image_index"], feat=gr["feat"], m=gr["m"], o=gr["o"],
                                   overlay=overlay, stype=st, layer=layer, n_layers=NL, lstar=LSTAR, target=t["target"],
                                   tvals=tv, pred=pv, top=top, correct=pv == t["target"],
                                   **{f"phys_{k}": pv == v for k, v in tv.items()},
                                   **{f"tag_{k}": pv == v for k, v in tagv.items()},
                                   option_mass=r["option_mass"], scores={k: round(v, 4) for k, v in r["scores"].items()})
                        if st not in ("none", "self"):
                            pr = info[b][0][st]
                            lv = t["opts"].get(pr["s_letter"])
                            row.update(pr, svals=gr["svals"], letter_val=lv, at_content=pv == pr["s_pred"],
                                       at_letter=(pv == lv) if lv is not None else top == "x:" + pr["s_letter"])
                        elif st == "self":
                            row.update(same_as_none=pv == res_none[b]["pred"],
                                       max_abs_score_diff=max(abs(r["scores"][k] - res_none[b]["scores"][k]) for k in r["scores"]))
                        fh.write(json.dumps(row) + "\n")
            for st in STYPES:
                for b, gr in enumerate(gb):
                    s_it, r = gr["src"][st], sres[st][b]
                    fh.write(json.dumps(dict(id=f"{gr['key']}|source:{st}", model=a.model, pair=gr["pair"], dir=gr["dir"],
                                             scene=s_it["scene"], feat=gr["feat"], stype="source:" + st, seq=s_it["seq"],
                                             target=s_it["target"], svals=gr["svals"], pred=r["pred"], correct=r["correct"],
                                             option_mass=r["option_mass"],
                                             scores={k: round(v, 4) for k, v in r["scores"].items()})) + "\n")
            for gr in gb:
                fh.write(json.dumps(dict(id=f"{gr['key']}|swap|self_end", stype="marker")) + "\n")
            fh.flush()
            print(f"groups {i + len(gb)}/{len(GROUPS)}: {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)
