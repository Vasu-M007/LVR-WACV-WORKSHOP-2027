"""P25: in CLEVR scene pairs with different layouts, does a transplanted question state follow the source object's TAG,
its POSITION, its SHAPE, or the ROLE in the target's own instruction? (amendment 36; pairs from tools/p25_select.py)

Each pair is designed so that, in the target scene, the object carrying the source's addressed tag (NAME = the target's
b), the object nearest the source's addressed object (POSITION) and the object the target's own instruction copies from
(ROLE = the target's e) are three different objects with unique colours, and the NAME object shares the source object's
shape in half the pairs (congruent) and not in the other half (incongruent). Objects are named only by number tags.

--mode behaviour (no intervention, image): readback of the colour of q, b, d, e; S0 ("Object Q takes the color and the
  shape of object B.", correct: b's colour); W ("Object D takes the color and the shape of object E.", correct: q's own).
--mode routes (P19/P23 interchange at the frozen layer L* only): a TARGET on scene T asks the colour of q after W. Its
  residual stream at the question positions ("After the change" to the answer position; tokens asserted identical) is
  replaced at the input of decoder layer L* by that of a SOURCE on the partner scene S with the same tags and question:
  s0 (S0 on S: the source answers from S's b) or sf (W on S: control source, answers from S's q); self = identity.
Usage: python experiments/transfer/p25_factorial.py --model internvl3.5-8b --prefix "Answer: **" --split dev
          --mode routes --lstar 22 [--limit 4]
Writes results/<model>/p25_<mode>_<split>.jsonl (p25_<mode>_smoke.jsonl with --limit)."""
import argparse
import json
import os
import random
import time

from PIL import Image, ImageDraw, ImageFont

PAIRS = "data/clevr/p25_pairs.json"
IMDIR = "data_ext/clevr_p25/CLEVR_v1.0/images/val"
COLORS = ["gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
HEAD_A = ("The image shows several objects on a floor. Some objects carry a white tag with a number. Every object has a "
          "color and a shape (cube, sphere or cylinder).")
QSTART = "After the change"


def load(split):
    return [p for p in json.load(open(PAIRS))["pairs"] if p["split"] == split]


def render(m):
    """CLEVR image (480x320) upscaled to 960x640 with a number tag above every labellable object (as P23)."""
    im = Image.open(f"{IMDIR}/{m['image_filename']}").convert("RGB").resize((960, 640), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, 26)
    for i, (cx, cy) in m["tagpos"].items():
        n = str(m["tags"][i])
        w = 22 if len(n) == 1 else 36
        d.rectangle([cx - w // 2 - 4, cy - 16, cx + w // 2 + 4, cy + 16], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
        d.text((cx, cy), n, fill=(0, 0, 0), font=font, anchor="mm")
    return im


def tag(m, role):
    return m["tags"][str(m["roles"][role])]


def colour(m, role):
    return m["objects"][m["roles"][role]]["color"]


def ops_text(seq, m):
    Q, B, D, E = (tag(m, r) for r in "qbde")
    return {"S0": f"Object {Q} takes the color and the shape of object {B}.",
            "W": f"Object {D} takes the color and the shape of object {E}."}[seq]


def final(seq, m):
    """Correct colour of q after seq (recomputed independently in analysis/p25_validate.py)."""
    return colour(m, {"S0": "b", "W": "q"}[seq])


def codeline(book, key):
    vals = list(book)
    random.Random(key).shuffle(vals)
    return {book[v]: v for v in vals}, "Color codes: " + ", ".join(f"{v} = {book[v]}" for v in vals) + "."


def prompt(op, cl, Q):
    lines = [HEAD_A]
    if op is not None:
        lines += ["Then the following change happens:", "1. " + op]
    lines += [cl, f"{QSTART}, what is the code of the color of object {Q}? Answer with one letter."]
    return "\n".join(lines)


def routes_groups(split):
    out = []
    for p in load(split):
        for d, (si, ti) in (("01", (0, 1)), ("10", (1, 0))):
            S, Tm = p["members"][si], p["members"][ti]
            sbook, tbook = p["colour_books"][d]["source_color"], p["colour_books"][d]["target_color"]
            key = f"{p['pair']}|{d}"
            topts, tcl = codeline(tbook, f"p25cl-{key}-t")
            tgt = dict(scene=Tm["image_index"], prompt=prompt(ops_text("W", Tm), tcl, tag(Tm, "q")), opts=topts,
                       target=final("W", Tm), seq="W")
            src = {}
            for st, seq in (("s0", "S0"), ("sf", "W")):
                sopts, scl = codeline(sbook, f"p25cl-{key}-{st}")
                src[st] = dict(scene=S["image_index"], seq=seq, opts=sopts, target=final(seq, S),
                               prompt=prompt(ops_text(seq, S), scl, tag(S, "q")))
            out.append(dict(key=key, pair=p["pair"], cond=p["cond"], dir=d, T=Tm, S=S, target=tgt, src=src,
                            pos=Tm["pos_as_target"]))
    return out


def behaviour_items(split):
    out = []
    for p in load(split):
        for mi, m in enumerate(p["members"]):
            for seq in ("RB_q", "RB_b", "RB_d", "RB_e", "S0", "W"):
                rng = random.Random(f"p25beh-{m['image_index']}-{seq}")
                book = dict(zip(COLORS, rng.sample(list("BDFGHJKLMNPQRSTVWXZ"), 8)))
                opts, cl = codeline(book, f"p25behcl-{m['image_index']}-{seq}")
                if seq.startswith("RB"):
                    who = seq[-1]
                    pr, tgt = prompt(None, cl, tag(m, who)), colour(m, who)
                else:
                    pr, tgt = prompt(ops_text(seq, m), cl, tag(m, "q")), final(seq, m)
                out.append(dict(id=f"p25b|{m['image_index']}|{seq}", pair=p["pair"], member=mi, scene=m["image_index"],
                                seq=seq, target=tgt, opts=opts, prompt=pr))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--mode", choices=["behaviour", "routes"], required=True)
    ap.add_argument("--lstar", type=int, default=-1)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from gridsim.harness import Scorer
    sc = Scorer(a.model, answer_prefix=a.prefix)
    out_path = f"results/{a.model}/p25_{a.mode}_{'smoke' if a.limit else a.split}.jsonl"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    by_scene = {m["image_index"]: m for sp in ("dev", "conf") for p in load(sp) for m in p["members"]}
    IMGS = {}

    def image(scene):
        if scene not in IMGS:
            IMGS[scene] = render(by_scene[scene])
        return IMGS[scene]

    t0 = time.time()
    if a.mode == "behaviour":
        IT = behaviour_items(a.split)
        if a.limit:
            IT = IT[:a.limit]
        done = set()
        if os.path.exists(out_path) and not a.limit:
            done = {json.loads(l)["id"] for l in open(out_path)}
        IT = [x for x in IT if x["id"] not in done]
        print(f"{a.model} P25 behaviour: {len(IT)} items", flush=True)
        with open(out_path, "w" if a.limit else "a") as fh:
            for i in range(0, len(IT), a.bs):
                b = IT[i:i + a.bs]
                res, _ = sc.score_pairs([(image(x["scene"]), x["prompt"]) for x in b], [None] * len(b),
                                        [x["opts"] for x in b], [x["target"] for x in b], [x["id"] for x in b],
                                        use_vis_cache=False)
                for x, r in zip(b, res):
                    row = {k: v for k, v in x.items() if k not in ("prompt",)}
                    row.update(model=a.model, pred=r["pred"], correct=r["correct"], option_mass=r["option_mass"],
                               scores={k: round(v, 4) for k, v in r["scores"].items()})
                    fh.write(json.dumps(row) + "\n")
                fh.flush()
        print(f"behaviour: {time.time() - t0:.0f} s", flush=True)
        print("DONE", flush=True)
        raise SystemExit

    # ---------------------------------------------------------------- routes (interchange at L*)
    NL = sc.model.config.text_config.num_hidden_layers
    LSTAR = a.lstar
    LAYER_MODS = next(m for n, m in sc.model.named_modules() if n.endswith(("language_model.layers", "text_model.layers")))
    assert len(LAYER_MODS) == NL and 0 <= LSTAR < NL
    STYPES = ["s0", "sf"]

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

    def run(items, setup=None):
        def pre(enc, texts):
            if setup is not None:
                setup(enc)
        try:
            res, _ = sc.score_pairs([(image(it["scene"]), it["prompt"]) for it in items], [None] * len(items),
                                    [it["opts"] for it in items], [it["target"] for it in items],
                                    list(range(len(items))), use_vis_cache=False, pre_forward=pre)
        finally:
            HK.clear()
        return res

    def capture_run(items):
        pos, ids = [], []

        def setup(enc):
            for b, ids_b in enumerate(ids_rows(enc)):
                pos.append(qpos(items[b]["prompt"], ids_b))
                ids.append([ids_b[p] for p in pos[-1]])
            HK.capture(pos, [LSTAR])
        res = run(items, setup)
        return res, HK.store, ids

    GROUPS = routes_groups(a.split)
    if a.limit:
        GROUPS = GROUPS[:a.limit]
    done = set()
    if os.path.exists(out_path) and not a.limit:
        done = {json.loads(l)["id"] for l in open(out_path)}
    print(f"{a.model} P25 routes: {NL} layers, L* {LSTAR}; {len(GROUPS)} target groups", flush=True)
    with open(out_path, "w" if a.limit else "a") as fh:
        for i in range(0, len(GROUPS), a.bs):
            gb = GROUPS[i:i + a.bs]
            if f"{gb[-1]['key']}|end" in done:
                continue
            tb = [gr["target"] for gr in gb]
            cache, cids, sres = {}, {}, {}
            for st in STYPES:
                sres[st], cache[st], cids[st] = capture_run([gr["src"][st] for gr in gb])
            pos_none, ids_none = [], []

            def setup_none(enc):
                for b, ids_b in enumerate(ids_rows(enc)):
                    pos_none.append(qpos(tb[b]["prompt"], ids_b))
                    ids_none.append([ids_b[p] for p in pos_none[-1]])
                HK.capture(pos_none, [LSTAR])
            res_none = run(tb, setup_none)
            self_cache = HK.store
            for st in ["none"] + STYPES + ["self"]:
                if st == "none":
                    res = res_none
                else:
                    def setup_patch(enc, st=st):
                        pos_t = [qpos(it["prompt"], ids_b) for it, ids_b in zip(tb, ids_rows(enc))]
                        tids = [[ids_b[p] for p in pp] for ids_b, pp in zip(ids_rows(enc), pos_t)]
                        if st == "self":
                            assert tids == ids_none
                            vecs = [self_cache[LSTAR][b] for b in range(len(tb))]
                        else:
                            assert tids == cids[st], "source and target question tokens differ"
                            vecs = [cache[st][LSTAR][b] for b in range(len(tb))]
                        HK.patch(LSTAR, pos_t, vecs)
                    res = run(tb, setup_patch)
                    assert HK.n_patched == 1, "patch hook did not fire exactly once"
                for b, (gr, r) in enumerate(zip(gb, res)):
                    t = gr["target"]
                    row = dict(id=f"{gr['key']}|{st}", model=a.model, pair=gr["pair"], cond=gr["cond"], dir=gr["dir"],
                               scene=t["scene"], s_scene=gr["S"]["image_index"], stype=st, layer=LSTAR, n_layers=NL,
                               target=t["target"], pred=r["pred"], correct=r["correct"], option_mass=r["option_mass"],
                               scores={k: round(v, 4) for k, v in r["scores"].items()}, opts=t["opts"])
                    if st in STYPES:
                        s_it, sr = gr["src"][st], sres[st][b]
                        letter = {v: k for k, v in s_it["opts"].items()}[sr["pred"]]
                        row.update(s_pred=sr["pred"], s_correct=sr["correct"], s_target=s_it["target"], s_letter=letter,
                                   letter_val=t["opts"].get(letter))
                    elif st == "self":
                        row.update(same_as_none=r["pred"] == res_none[b]["pred"],
                                   max_abs_score_diff=max(abs(r["scores"][k] - res_none[b]["scores"][k]) for k in r["scores"]))
                    fh.write(json.dumps(row) + "\n")
            for gr in gb:
                fh.write(json.dumps(dict(id=f"{gr['key']}|end", stype="marker")) + "\n")
            fh.flush()
            print(f"groups {i + len(gb)}/{len(GROUPS)}: {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)
