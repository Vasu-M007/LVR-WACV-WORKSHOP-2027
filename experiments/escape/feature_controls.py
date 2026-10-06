"""Escape sprint C16 controls (one operation, same grids/shapes/codes as feature_swap.py):
  wording   three phrasings of a colour-only / shape-only exchange (w1 = feature_swap.py's)
  explicit  the new values stated (no exchange): "The shape in the X cell is now <colour of Y> and the shape in the Y
            cell is now <colour of X>; no shape moves." (and the shape analogue)
  probe     comprehension, no codes: "After this operation, has the <feature> of the tile in the X cell changed?
            Answer yes or no." for both features (forced choice yes/no)
  ko        text arm, w1: the partner cell's line hidden from the read-out (code list + question + answer, layer 0), or a
            control line (an uninvolved cell); for unchanged and changed features
Usage: python experiments/escape/feature_controls.py --model internvl3.5-8b --prefix "Answer: **" --grids 0-19"""
import argparse, json, random, time
import torch
from experiments.escape.feature_swap import COLS, SHAPES, render
from gridsim import interventions as iv
from gridsim.grid import CODE_POOL
from gridsim.harness import Scorer
from gridsim.items import grid_colours
from gridsim.swaps import NAMES, PAIRS

W = {"col": {"w1": "Swap the colors of the tiles in the {X} and {Y} cells; the shapes do not move.",
             "w2": "The tiles in the {X} and {Y} cells exchange colors. Each shape stays in its own cell.",
             "w3": "Recolor: the shape in the {X} cell takes the color of the shape in the {Y} cell, and the shape in "
                   "the {Y} cell takes the color of the shape in the {X} cell. No shape moves.",
             "explicit": "The shape in the {X} cell is now {cy}, and the shape in the {Y} cell is now {cx}. No shape moves."},
     "shp": {"w1": "Swap the shapes of the tiles in the {X} and {Y} cells; the colors do not move.",
             "w2": "The tiles in the {X} and {Y} cells exchange shapes. Each color stays in its own cell.",
             "w3": "Reshape: the {X} cell takes the shape of the {Y} cell, and the {Y} cell takes the shape of the "
                   "{X} cell. Each cell keeps its color.",
             "explicit": "The {X} cell now shows a {sy}, and the {Y} cell now shows a {sx}. Each cell keeps its color."}}

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--grids", default="0-19")
ap.add_argument("--conds", nargs="+", default=["L", "A"])
ap.add_argument("--parts", nargs="+", default=["wording", "probe", "ko"])
ap.add_argument("--exp", default="esc_featctl_pilot")
ap.add_argument("--bs", type=int, default=16)
a = ap.parse_args()
sc = Scorer(a.model, answer_prefix=a.prefix)
lo, hi = map(int, a.grids.split("-"))
out = f"results/{a.model}/{a.exp}.jsonl"


def grid_setup(g):
    cols = grid_colours(g)
    shapes = SHAPES[:]; random.Random(f"fshape-{g}").shuffle(shapes)
    rng = random.Random(f"fcode-{g}")
    codes = rng.sample(CODE_POOL, 18)
    ccode, scode = dict(zip(COLS, codes[:9])), dict(zip(SHAPES, codes[9:]))
    corder, sorder = COLS[:], SHAPES[:]; rng.shuffle(corder); rng.shuffle(sorder)
    return cols, shapes, ccode, scode, corder, sorder


items = []
for g in range(lo, hi + 1):
    cols, shapes, ccode, scode, corder, sorder = grid_setup(g)
    img = render(cols, shapes, sc.family)
    lab = "\n".join(f"{NAMES[k]}: {cols[k]} {shapes[k]}" for k in range(9))
    r2 = random.Random(f"fpairs-{g}")
    for net in r2.sample(PAIRS, 3):
        x, y = net
        for op in ("col", "shp"):
            for wv in ("w1", "w2", "w3", "explicit"):
                if "wording" not in a.parts and not (wv == "w1" and "ko" in a.parts):
                    continue
                step = W[op][wv].format(X=NAMES[x], Y=NAMES[y], cx=cols[x], cy=cols[y], sx=shapes[x], sy=shapes[y])
                for q, p in ((x, y), (y, x)):
                    newc = cols[p] if op == "col" else cols[q]
                    news = shapes[p] if op == "shp" else shapes[q]
                    for feat in ("color", "shape"):
                        cb, order = (ccode, corder) if feat == "color" else (scode, sorder)
                        target = newc if feat == "color" else news
                        orig = cols[q] if feat == "color" else shapes[q]
                        partner = cols[p] if feat == "color" else shapes[p]
                        codeline = ("Color codes: " if feat == "color" else "Shape codes: ") + ", ".join(f"{v} = {cb[v]}" for v in order) + "."
                        ques = f"After the operation, what is the code of the {feat} of the tile in the {NAMES[q]} cell? Answer with one letter."
                        for cond in a.conds:
                            head = (["The image shows a 3x3 grid of tiles; each tile shows one colored shape."] if cond == "A"
                                    else ["Here is a 3x3 grid of tiles; each tile shows one colored shape:", lab])
                            pr = "\n".join(head + ["Apply the following operation to the grid.", "1. " + step, codeline, ques])
                            base = dict(cond=cond, grid=g, op=op, wording=wv, feat=feat, q=q, p=p, target=target, orig=orig,
                                        partner=partner, changed=target != orig, pair=(img if cond == "A" else None, pr),
                                        key=("feat", g), opts={cb[v]: v for v in order}, part="wording", arm="none")
                            if "wording" in a.parts:
                                items.append(base)
                            if "ko" in a.parts and cond == "L" and wv == "w1":
                                ctl = random.Random(f"fctl-{g}-{net}-{q}").choice([k for k in range(9) if k not in net])
                                items.append(dict(base, part="ko", arm="ko_partner", hide=p))
                                items.append(dict(base, part="ko", arm="ko_control", hide=ctl))
                if "probe" in a.parts:
                    for q in (x, y):
                        for feat in ("color", "shape"):
                            changed = (feat == "color") == (op == "col")
                            ques = f"After this operation, has the {feat} of the tile in the {NAMES[q]} cell changed? Answer yes or no."
                            for cond in a.conds:
                                head = (["The image shows a 3x3 grid of tiles; each tile shows one colored shape."] if cond == "A"
                                        else ["Here is a 3x3 grid of tiles; each tile shows one colored shape:", lab])
                                step = W[op]["w1"].format(X=NAMES[x], Y=NAMES[y])
                                pr = "\n".join(head + ["Consider the following operation on the grid.", "1. " + step, ques])
                                items.append(dict(cond=cond, grid=g, op=op, wording="w1", feat=feat, q=q, p=None,
                                                  target="yes" if changed else "no", orig=None, partner=None,
                                                  changed=changed, pair=(img if cond == "A" else None, pr), key=("feat", g),
                                                  opts={"yes": "yes", "no": "no"}, part="probe", arm="none"))


NOVEL = {"color": "gray", "shape": "ring"}
ONESIDED = {"col_exist": "The shape in the {X} cell is now {cy}. No shape moves.",
            "col_novel": "The shape in the {X} cell is now gray. No shape moves.",
            "shp_exist": "The {X} cell now shows a {sy}; it keeps its color.",
            "shp_novel": "The {X} cell now shows a ring; it keeps its color."}
if "novel" in a.parts:
    for g in range(lo, hi + 1):
        cols, shapes, ccode, scode, corder, sorder = grid_setup(g)
        img = render(cols, shapes, sc.family)
        lab = "\n".join(f"{NAMES[k]}: {cols[k]} {shapes[k]}" for k in range(9))
        rr = random.Random(f"fpairs-{g}")
        cc = dict(ccode, gray=[c for c in CODE_POOL if c not in ccode.values()][0])
        ss = dict(scode, ring=[c for c in CODE_POOL if c not in scode.values()][0])
        co = corder + ["gray"]; so = sorder + ["ring"]
        random.Random(f"nov-{g}").shuffle(co); random.Random(f"nov2-{g}").shuffle(so)
        for net in rr.sample(PAIRS, 3):
            for x, y in (net, net[::-1]):
                for kind, tmpl in ONESIDED.items():
                    step = tmpl.format(X=NAMES[x], cy=cols[y], sy=shapes[y])
                    changed_feat = "color" if kind.startswith("col") else "shape"
                    newval = (cols[y] if kind == "col_exist" else "gray") if changed_feat == "color" else \
                             (shapes[y] if kind == "shp_exist" else "ring")
                    for feat in ("color", "shape"):
                        cb, order = (cc, co) if feat == "color" else (ss, so)
                        orig = cols[x] if feat == "color" else shapes[x]
                        target = newval if feat == changed_feat else orig
                        partner = (cols[y] if feat == "color" else shapes[y]) if kind.endswith("exist") else None
                        codeline = ("Color codes: " if feat == "color" else "Shape codes: ") + ", ".join(f"{v} = {cb[v]}" for v in order) + "."
                        ques = f"After the operation, what is the code of the {feat} of the tile in the {NAMES[x]} cell? Answer with one letter."
                        for cond in a.conds:
                            head = (["The image shows a 3x3 grid of tiles; each tile shows one colored shape."] if cond == "A"
                                    else ["Here is a 3x3 grid of tiles; each tile shows one colored shape:", lab])
                            pr = "\n".join(head + ["Apply the following operation to the grid.", "1. " + step, codeline, ques])
                            items.append(dict(cond=cond, grid=g, op=kind, wording="onesided", feat=feat, q=x, p=y,
                                              target=target, orig=orig, partner=partner, changed=target != orig,
                                              pair=(img if cond == "A" else None, pr), key=("feat", g),
                                              opts={cb[v]: v for v in order}, part="novel", arm="none"))


MENTION = {"stay": "The tiles in the {X} and {Y} cells stay where they are.",
           "compare": "Compare the colors and shapes of the tiles in the {X} and {Y} cells; nothing moves."}
if "mention" in a.parts:
    for g in range(lo, hi + 1):
        cols, shapes, ccode, scode, corder, sorder = grid_setup(g)
        img = render(cols, shapes, sc.family)
        lab = "\n".join(f"{NAMES[k]}: {cols[k]} {shapes[k]}" for k in range(9))
        rr = random.Random(f"fpairs-{g}")
        for net in rr.sample(PAIRS, 3):
            x, y = net
            for kind, tmpl in MENTION.items():
                step = tmpl.format(X=NAMES[x], Y=NAMES[y])
                for q, p_ in ((x, y), (y, x)):
                    for feat in ("color", "shape"):
                        cb, order = (ccode, corder) if feat == "color" else (scode, sorder)
                        val = cols if feat == "color" else shapes
                        codeline = ("Color codes: " if feat == "color" else "Shape codes: ") + ", ".join(f"{v} = {cb[v]}" for v in order) + "."
                        ques = f"After the operation, what is the code of the {feat} of the tile in the {NAMES[q]} cell? Answer with one letter."
                        for cond in a.conds:
                            head = (["The image shows a 3x3 grid of tiles; each tile shows one colored shape."] if cond == "A"
                                    else ["Here is a 3x3 grid of tiles; each tile shows one colored shape:", lab])
                            pr = "\n".join(head + ["Apply the following operation to the grid.", "1. " + step, codeline, ques])
                            items.append(dict(cond=cond, grid=g, op=kind, wording="mention", feat=feat, q=q, p=p_,
                                              target=val[q], orig=val[q], partner=val[p_], changed=False,
                                              pair=(img if cond == "A" else None, pr), key=("feat", g),
                                              opts={cb[v]: v for v in order}, part="mention", arm="none"))


if "conj" in a.parts:   # which whole tile is in X now? four conjunction options
    for g in range(lo, hi + 1):
        cols, shapes, ccode, scode, corder, sorder = grid_setup(g)
        img = render(cols, shapes, sc.family)
        lab = "\n".join(f"{NAMES[k]}: {cols[k]} {shapes[k]}" for k in range(9))
        rr = random.Random(f"fpairs-{g}")
        for net in rr.sample(PAIRS, 3):
            x, y = net
            for op in ("obj", "col", "shp", "none"):
                step = None if op == "none" else (W[op]["w1"].format(X=NAMES[x], Y=NAMES[y]) if op != "obj"
                                                  else f"Swap the tiles in the {NAMES[x]} and {NAMES[y]} cells.")
                for q, p_ in ((x, y), (y, x)):
                    conj = {"orig": (cols[q], shapes[q]), "partner": (cols[p_], shapes[p_]),
                            "new_cp": (cols[p_], shapes[q]), "new_pc": (cols[q], shapes[p_])}
                    target = {"obj": "partner", "col": "new_cp", "shp": "new_pc", "none": "orig"}[op]
                    keys = list(conj); random.Random(f"conj-{g}-{net}-{q}-{op}").shuffle(keys)
                    letters = random.Random(f"conjl-{g}-{net}-{q}-{op}").sample(CODE_POOL, 4)
                    opts = {L: k for L, k in zip(letters, keys)}
                    codeline = "Options: " + "; ".join(f"{L} = {conj[k][0]} {conj[k][1]}" for L, k in zip(letters, keys)) + "."
                    ques = (f"{'After the operation, w' if step else 'W'}hich tile is in the {NAMES[q]} cell? "
                            "Answer with one letter.")
                    for cond in a.conds:
                        head = (["The image shows a 3x3 grid of tiles; each tile shows one colored shape."] if cond == "A"
                                else ["Here is a 3x3 grid of tiles; each tile shows one colored shape:", lab])
                        pr = "\n".join(head + (["Apply the following operation to the grid.", "1. " + step] if step else [])
                                       + [codeline, ques])
                        items.append(dict(cond=cond, grid=g, op=op, wording="conj", feat="conj", q=q, p=p_,
                                          target=target, orig="orig", partner="partner", changed=op != "none",
                                          pair=(img if cond == "A" else None, pr), key=("feat", g), opts=opts,
                                          part="conj", arm="none"))


def ko_pre(ch):
    def pre(enc, texts):
        pairs = []
        for b, it in enumerate(ch):
            ids = enc["input_ids"][b].tolist()
            chat = texts[b]
            tail = chat[chat.index(it["pair"][1]):]
            e = sc.tok(tail, add_special_tokens=False, return_offsets_mapping=True)
            base = len(ids) - len(e["input_ids"])
            assert ids[base:] == e["input_ids"]
            pr = it["pair"][1]
            line = next(l for l in pr.split("\n") if l.startswith(NAMES[it["hide"]] + ":"))
            s0 = pr.index(line); s1 = s0 + len(line)
            r0 = pr.index("Color codes:" if it["feat"] == "color" else "Shape codes:")
            keys = [base + k for k, (u, v) in enumerate(e["offset_mapping"]) if u < s1 and v > s0 and v > u]
            qs = sorted({base + k for k, (u, v) in enumerate(e["offset_mapping"]) if v > r0 and v > u} | {len(ids) - 1})
            dev = enc["input_ids"].device
            pairs.append((torch.tensor(qs, device=dev), torch.tensor(keys, device=dev)))
        iv.set_knockout(0, pairs)
    return pre


t0 = time.time()
groups = {}
for it in items:
    groups.setdefault((it["part"], it["arm"], it["cond"]), []).append(it)
with open(out, "a") as fh:
    for (part, arm, cond), sub in groups.items():
        for i in range(0, len(sub), a.bs):
            ch = sub[i:i + a.bs]
            pre = ko_pre(ch) if part == "ko" else None
            res, _ = sc.score_pairs([it["pair"] for it in ch], [it["key"] for it in ch], [it["opts"] for it in ch],
                                    [it["target"] for it in ch], [str(j) for j in range(len(ch))], use_vis_cache=False,
                                    pre_forward=pre)
            iv.clear()
            for it, r in zip(ch, res):
                row = {k: it[k] for k in ("part", "arm", "cond", "grid", "op", "wording", "feat", "q", "p", "target", "orig",
                                          "partner", "changed")}
                row.update(pred=r["pred"], correct=r["correct"], stale=r["pred"] == it["orig"],
                           leak=it["partner"] is not None and r["pred"] == it["partner"], option_mass=r["option_mass"])
                fh.write(json.dumps(row) + "\n")
        print(f"done {part} {arm} {cond}: {len(sub)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
