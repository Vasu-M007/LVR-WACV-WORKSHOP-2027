"""P22: where does the joint answer fail? Separate queries, one two-field response, and a nine-way joint code.

P20a found both features of a recombined tile right (two separate questions) more often than the tile itself (one
nine-way code). The two differ in the number of model calls AND in the response: two single codes versus one joint
code. P22 adds a ONE-response, TWO-field answer on the same item, which splits the P20a gap G = B_sep - J9 into
  Delta2 = B_sep - J2f   (two calls vs. one response that names both features)
  Delta1 = J2f  - J9     (two fields vs. one joint code, both in one response)
and a forced-first-field arm that asks whether the second field follows the OBJECT named by the first field.

Items: P17 feature grids, labelled lines (L) or image (A); per grid three triples (q, b, c) (seed "p22trip-<grid>");
sequences (P20a sentences): RB (no operation), E2 (explicitly stated new combination), S0 (whole copy from b), S1c
(colour copy from b), S2cs / S2sc (colour from b and shape from c, either clause first).
One colour code book (the three colours of q, b, c) and one shape code book (their three shapes) per item context
(grid, triple, sequence, condition), shared by C, S and every two-field arm; both code lines are shown in C, S and the
two-field arms, which differ only in the question sentence and the answer format. J9 is P20a's interface (nine tile
codes, its own letters).
Interfaces:
  C, S        one letter (colour / shape): "Answer in the form: Color code: <letter>." (prefill "Color code:")
  TFcs, TFsc  neutral two-field question, colour first / shape first:
              "Answer in the form: Color code: <letter>. Shape code: <letter>."
  TXcs, TXsc  feature-explicit two-field question (each feature followed through the operations on its own), same form
  J9          one letter among the nine colour-shape combinations ("Tile code: <letter>"; P20a's candidate set)
Two-field answers are scored by constrained greedy decoding: the first field's letter is the argmax of the next-token
log-probabilities over its three letters (with or without a leading space) after the assistant prefill "Color code:" (or
"Shape code:"; every interface uses this response style and no model-specific prefix: development format check,
docs/upgrade/UPGRADE_DECISION.md);
then " <letter>. Shape code:" is appended and the second field is scored the same way. Forced arm (TFcs/TFsc on RB, E2, S2cs, S2sc): the second field
is also scored after each of the three possible first-field letters.
Usage: python experiments/escape/p22_fields.py --model internvl3.5-8b --prefix "Answer: **" --grids 2300-2319 --exp p22_dev
Writes results/<model>/<exp>.jsonl."""
import argparse
import json
import math
import os
import random
import time

import torch

from experiments.escape.feature_swap import render
from experiments.escape.p17_split import HEAD, grid, ops_for, run_ops
from experiments.escape.p20_joint import article
from gridsim.grid import CODE_POOL
from gridsim.swaps import NAMES

SEQS = ["RB", "E2", "S0", "S1c", "S2cs", "S2sc"]
FORCED_SEQS = {"RB", "E2", "S2cs", "S2sc"}
IFACES = ["C", "S", "TFcs", "TFsc", "TXcs", "TXsc", "J9"]


def triples22(g):
    rng = random.Random(f"p22trip-{g}")
    return [tuple(rng.sample(range(9), 3)) for _ in range(3)]


def context(G, t, tri, seq, cond):
    """Shared parts of every interface for one item context."""
    q, b, c = tri
    cols, shapes = G["cols"], G["shapes"]
    if seq == "RB":
        ops, fin = [], (cols[q], shapes[q])
    elif seq == "E2":
        ops = [("set", None, f"The tile in the {NAMES[q]} cell changes: its color is now {cols[b]} and its shape is now "
                             f"{article(shapes[c])} {shapes[c]}.")]
        fin = (cols[b], shapes[c])
    else:
        ops = ops_for(seq, q, b, c, None, None)
        st = run_ops(G, q, ops)
        fin = (st["color"][q], st["shape"][q])
    cvals, svals = [cols[q], cols[b], cols[c]], [shapes[q], shapes[b], shapes[c]]
    rng = random.Random(f"p22code-{G['g']}-{t}-{seq}-{cond}")
    lc = rng.sample(CODE_POOL, 6)
    cl, sl = cvals[:], svals[:]
    rng.shuffle(cl)
    rng.shuffle(sl)
    cbook = dict(zip(lc[:3], cl))   # letter -> colour
    sbook = dict(zip(lc[3:], sl))
    lab = "\n".join(f"{NAMES[k]}: {cols[k]} {shapes[k]}" for k in range(9))
    head = HEAD["A"] if cond == "A" else HEAD["L"] + [lab]
    steps = ["Apply the following operations to the grid, in order.",
             "\n".join(f"{i + 1}. {txt}" for i, (_, _, txt) in enumerate(ops))] if ops else []
    return dict(q=q, b=b, c=c, fin=fin, cvals=cvals, svals=svals, cbook=cbook, sbook=sbook, head=head, steps=steps,
                after="After all the operations, " if ops else "")


def item(G, t, tri, seq, iface, cond):
    X = context(G, t, tri, seq, cond)
    q = X["q"]
    cell = NAMES[q]
    cline = "Color codes: " + ", ".join(f"{v} = {l}" for l, v in X["cbook"].items()) + "."
    sline = "Shape codes: " + ", ".join(f"{v} = {l}" for l, v in X["sbook"].items()) + "."
    A = X["after"]
    cap = lambda s: s[0].upper() + s[1:]
    base = dict(cond=cond, grid=G["g"], t=t, seq=seq, iface=iface, q=q, b=X["b"], c=X["c"], final=list(X["fin"]),
                cvals=X["cvals"], svals=X["svals"])
    if iface == "J9":
        rng = random.Random(f"p22j9-{G['g']}-{t}-{seq}-{cond}")
        cands = [(x, y) for x in X["cvals"] for y in X["svals"]]
        rng.shuffle(cands)
        letters = rng.sample(CODE_POOL, 9)
        opts = {l: f"{x} {y}" for l, (x, y) in zip(letters, cands)}
        codes = ["Tile codes: " + ", ".join(f"{v} = {l}" for l, v in opts.items()) + "."]
        qs = cap(f"{A}what is the code of the tile in the {cell} cell? Answer in the form: Tile code: <letter>.")
        return dict(base, id=f"p22|{cond}|{G['g']}|{t}|{seq}|J9", opts=opts, target=f"{X['fin'][0]} {X['fin'][1]}", field="Tile",
                    prompt="\n".join(X["head"] + X["steps"] + codes + [qs]))
    codes = [cline, sline]
    if iface in ("C", "S"):
        f = "color" if iface == "C" else "shape"
        qs = cap(f"{A}what is the code of the {f} of the tile in the {cell} cell? Answer in the form: {f.capitalize()} code: <letter>.")
        return dict(base, id=f"p22|{cond}|{G['g']}|{t}|{seq}|{iface}", opts=X["cbook"] if f == "color" else X["sbook"], field=f.capitalize(),
                    target=X["fin"][0] if f == "color" else X["fin"][1], prompt="\n".join(X["head"] + X["steps"] + codes + [qs]))
    order = ("color", "shape") if iface.endswith("cs") else ("shape", "color")
    form = f"Answer in the form: {order[0].capitalize()} code: <letter>. {order[1].capitalize()} code: <letter>."
    if iface.startswith("TF"):
        qs = cap(f"{A}what are the codes of the {order[0]} and the {order[1]} of the tile in the {cell} cell? {form}")
    else:
        qs = cap(f"{A}work out the {order[0]} of the tile in the {cell} cell and, separately, its {order[1]}: follow each "
                 f"feature on its own. {form}" if X["steps"] else
                 f"work out the {order[0]} of the tile in the {cell} cell and, separately, its {order[1]}. {form}")
    books = {"color": X["cbook"], "shape": X["sbook"]}
    tg = {"color": X["fin"][0], "shape": X["fin"][1]}
    return dict(base, id=f"p22|{cond}|{G['g']}|{t}|{seq}|{iface}", order=list(order), opts1=books[order[0]],
                opts2=books[order[1]], target1=tg[order[0]], target2=tg[order[1]],
                forced=(iface.startswith("TF") and seq in FORCED_SEQS), prompt="\n".join(X["head"] + X["steps"] + codes + [qs]))


def build(lo, hi, conds):
    out = []
    for g in range(lo, hi + 1):
        G = grid(g)
        for t, tri in enumerate(triples22(g)):
            for seq in SEQS:
                for cond in conds:
                    for iface in IFACES:
                        out.append(item(G, t, tri, seq, iface, cond))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--grids", required=True)
    ap.add_argument("--conds", nargs="+", default=["L", "A"])
    ap.add_argument("--exp", default="p22_dev")
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    from gridsim.harness import Scorer
    sc = Scorer(a.model, answer_prefix=a.prefix)
    lo, hi = map(int, a.grids.split("-"))
    items = build(lo, hi, a.conds)
    out = f"results/{a.model}/{a.exp}{'_smoke' if a.limit else ''}.jsonl"
    done = set()
    if os.path.exists(out) and not a.limit:
        done = {json.loads(l)["id"] for l in open(out)}
    items = [it for it in items if it["id"] not in done]
    if a.limit:
        items = [it for it in items if it["cond"] == "L"][:a.limit] + [it for it in items if it["cond"] == "A"][:a.limit]
    imgs = {}

    def image(g):
        if g not in imgs:
            G = grid(g)
            imgs[g] = render(G["cols"], G["shapes"], sc.family)
        return imgs[g]

    LID = {}

    def letter_ids(L):
        if L not in LID:
            ids = set()
            for w in (L, " " + L):
                t = sc.tok(w, add_special_tokens=False).input_ids
                if len(t) == 1:
                    ids.add(t[0])
            assert ids, L
            LID[L] = sorted(ids)
        return LID[L]


    @torch.no_grad()
    def score_texts(imlist, texts, letter_sets):
        has = imlist[0] is not None
        enc = sc.processor(text=texts, images=sc.batch_images(imlist) if has else None, padding=True,
                           return_tensors="pt", **(sc.proc_kw if has else {})).to(sc.device)
        logits = sc.forward(enc, None).logits[:, -1, :].float()
        logp = torch.log_softmax(logits, dim=-1)
        res = []
        for b, Ls in enumerate(letter_sets):
            s = {L: torch.logsumexp(logp[b, letter_ids(L)], dim=0).item() for L in Ls}
            res.append(dict(scores=s, pred=max(s, key=s.get), mass=math.fsum(math.exp(v) for v in s.values()),
                            n_tokens=int(enc["attention_mask"][b].sum())))
        return res

    t0 = time.time()
    n_pass = 0
    print(f"{a.model} P22: {len(items)} items to score ({len(done)} already done)", flush=True)
    with open(out, "w" if a.limit else "a") as fh:
        for cond in a.conds:
            sub = [it for it in items if it["cond"] == cond]
            for i in range(0, len(sub), a.bs):
                ch = sub[i:i + a.bs]
                ims = [image(it["grid"]) if cond == "A" else None for it in ch]
                one = [it for it in ch if "opts" in it]
                two = [it for it in ch if "opts1" in it]
                rows = []
                sc.answer_prefix = None   # every interface uses its own "<Field> code:" prefill (see the docstring)
                if one:
                    res = score_texts([image(it["grid"]) if cond == "A" else None for it in one],
                                      [sc.chat_text(it["prompt"], cond == "A") + f"{it['field']} code:" for it in one],
                                      [list(it["opts"]) for it in one])
                    n_pass += 1
                    for it, r in zip(one, res):
                        row = {k: v for k, v in it.items() if k != "prompt"}
                        row.update(pred=it["opts"][r["pred"]], correct=it["opts"][r["pred"]] == it["target"],
                                   option_mass=r["mass"], scores={k: round(v, 4) for k, v in r["scores"].items()},
                                   n_tokens=r["n_tokens"])
                        rows.append(row)
                if two:
                    tim = [image(it["grid"]) if cond == "A" else None for it in two]
                    base = [sc.chat_text(it["prompt"], cond == "A") + f"{it['order'][0].capitalize()} code:" for it in two]
                    r1 = score_texts(tim, base, [list(it["opts1"]) for it in two])
                    n_pass += 1
                    # second field after every first-field letter needed: the greedy one, plus all three if forced
                    jobs = []
                    for k, (it, r) in enumerate(zip(two, r1)):
                        Ls = list(it["opts1"]) if it["forced"] else [r["pred"]]
                        jobs += [(k, L) for L in Ls]
                    r2 = {}
                    for j in range(0, len(jobs), a.bs):
                        jb = jobs[j:j + a.bs]
                        rr = score_texts([tim[k] for k, _ in jb],
                                         [base[k] + f" {L}. {two[k]['order'][1].capitalize()} code:" for k, L in jb],
                                         [list(two[k]["opts2"]) for k, _ in jb])
                        n_pass += 1
                        for (k, L), x in zip(jb, rr):
                            r2[(k, L)] = x
                    for k, (it, r) in enumerate(zip(two, r1)):
                        g2 = r2[(k, r["pred"])]
                        v1, v2 = it["opts1"][r["pred"]], it["opts2"][g2["pred"]]
                        row = {k2: v for k2, v in it.items() if k2 != "prompt"}
                        row.update(pred1=v1, pred2=v2, correct1=v1 == it["target1"], correct2=v2 == it["target2"],
                                   correct=(v1 == it["target1"] and v2 == it["target2"]), mass1=r["mass"], mass2=g2["mass"],
                                   scores1={x: round(y, 4) for x, y in r["scores"].items()},
                                   scores2={x: round(y, 4) for x, y in g2["scores"].items()}, n_tokens=r["n_tokens"])
                        if it["forced"]:
                            row["forced2"] = {it["opts1"][L]: dict(pred=it["opts2"][r2[(k, L)]["pred"]],
                                                                   mass=r2[(k, L)]["mass"],
                                                                   scores={x: round(y, 4) for x, y in r2[(k, L)]["scores"].items()})
                                              for L in it["opts1"]}
                        rows.append(row)
                for row in rows:
                    row["model"] = a.model
                    fh.write(json.dumps(row) + "\n")
                fh.flush()
            print(f"done {cond}: {len(sub)} items, {n_pass} forward batches, {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)
