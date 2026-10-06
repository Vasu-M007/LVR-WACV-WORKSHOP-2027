"""Escape sprint adversarial check: do k solved demonstrations (same family, other grids, correct answers given as
earlier chat turns) remove the stale default? Labelled text, code mode. Practice grids only (test 0-19, demos 900-919)."""
import argparse, json, os, random, time
from gridsim.grid import COLOURS, GridSpace, make_codebook
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, families, noncancel, prompt
from gridsim.harness import Scorer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--grids", default="0-19")
ap.add_argument("--shots", type=int, nargs="+", default=[0, 3])
ap.add_argument("--fams", nargs="+", default=["minimal", "noncancel3", "noncancel5"])
ap.add_argument("--exp", default="esc_fewshot_pilot")
ap.add_argument("--bs", type=int, default=16)
a = ap.parse_args()
sc = Scorer(a.model, answer_prefix=a.prefix)
S = GridSpace(3)
cond = "L_txt_labelled"


def items_for(g, fam_filter):
    names = grid_colours(g)
    _, text = S.make_input(cond, names)
    cb, order = make_codebook(random.Random(f"code-{g}"))
    rng = random.Random(f"swap-{g}")
    out = []
    for net in rng.sample(PAIRS, 5):
        fams = families(net, rng)
        fams["noncancel5"] = (noncancel(net, 5, random.Random(f"nc5-{g}-{net}")), False)
        for f, (seq, fil) in fams.items():
            if f not in fam_filter:
                continue
            final = apply(seq)[-1]
            for q in range(9):
                if final[q] != q:
                    out.append(dict(grid=g, family=f, seq=seq, q=q, target=names[final[q]], orig=names[q],
                                    code=cb[names[final[q]]], text=prompt(cond, seq, q, False, text, False, cb, order),
                                    opts={cb[c]: c for c in COLOURS}))
    return out

demo_pool = {f: [it for g in range(900, 920) for it in items_for(g, [f])] for f in a.fams}
base_chat = sc.chat_text


def with_demos(test_text, demos):
    msgs = []
    for d in demos:
        msgs += [{"role": "user", "content": [{"type": "text", "text": d["text"]}]},
                 {"role": "assistant", "content": [{"type": "text", "text": f"{a.prefix}{'' if a.prefix.endswith('**') else ' '}{d['code']}{'**' if a.prefix.endswith('**') else ''}"}]}]
    msgs += [{"role": "user", "content": [{"type": "text", "text": test_text}]}]
    return sc.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + a.prefix

lo, hi = map(int, a.grids.split("-"))
out = f"results/{a.model}/{a.exp}.jsonl"
t0 = time.time()
tests = [it for g in range(lo, hi + 1) for it in items_for(g, a.fams)]
with open(out, "a") as fh:
    for k in a.shots:
        rows = []
        for i, it in enumerate(tests):
            rng = random.Random(f"demo-{i}-{k}")
            demos = rng.sample(demo_pool[it["family"]], k) if k else []
            rows.append((it, with_demos(it["text"], demos)))
        for i in range(0, len(rows), a.bs):
            ch = rows[i:i + a.bs]
            sc.chat_text = lambda prompt, has_image, _m={r[0]["text"]: r[1] for r in ch}: _m[prompt]
            res, _ = sc.score_pairs([(None, r[0]["text"]) for r in ch], [None] * len(ch), [r[0]["opts"] for r in ch],
                                    [r[0]["target"] for r in ch], [str(j) for j in range(len(ch))])
            for (it, _), r in zip(ch, res):
                row = {x: it[x] for x in ("grid", "family", "seq", "q", "target", "orig")}
                row.update(shots=k, pred=r["pred"], correct=r["correct"], capture=r["pred"] == it["orig"],
                           option_mass=r["option_mass"])
                fh.write(json.dumps(row) + "\n")
        print(f"done shots={k}: {len(rows)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
