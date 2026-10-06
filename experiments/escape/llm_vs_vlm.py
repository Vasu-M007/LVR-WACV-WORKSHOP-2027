"""Escape sprint pilot: the same labelled-text swap items (as in swap_confirm / P1) scored by a VLM (text-only input)
or by a text-only LLM. Practice grids only for the pilot. Also repaint items (P8 style) as a stated-change control.

Usage: python experiments/escape/llm_vs_vlm.py --model qwen2.5-7b-instruct --prefix "Answer:" --grids 0-19 --exp esc_pilot"""
import argparse
import json
import os
import random
import time

from gridsim.grid import COLOURS, GridSpace, make_codebook
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, families, hops, noncancel, prompt

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--grids", default="0-19")
ap.add_argument("--modes", nargs="+", default=["code", "colour"])
ap.add_argument("--fams", nargs="+", default=["readback", "minimal", "noncancel3", "noncancel5"])
ap.add_argument("--exp", default="esc_pilot")
ap.add_argument("--bs", type=int, default=24)
ap.add_argument("--tmpl", default="own", choices=["own", "vl25", "ivl", "q25", "q3"],
                help="override the chat template with another model's rendered template (template control)")
a = ap.parse_args()

from experiments.escape.textscorer import LLM_IDS, TextScorer
if a.model in LLM_IDS:
    sc = TextScorer(a.model, answer_prefix=a.prefix)
else:
    from gridsim.harness import Scorer
    sc = Scorer(a.model, answer_prefix=a.prefix)

TEMPLATES = {"vl25": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
             "ivl": "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
             "q25": "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
             "q3": "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"}
if a.tmpl != "own":
    sc.chat_text = lambda prompt, has_image=False: TEMPLATES[a.tmpl].format(prompt) + (a.prefix or "")
    a.exp += "_tmpl-" + a.tmpl
lo, hi = map(int, a.grids.split("-"))
S = GridSpace(3)
cond = "L_txt_labelled"
out = f"results/{a.model}/{a.exp}.jsonl"
os.makedirs(os.path.dirname(out), exist_ok=True)
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
t0 = time.time()
for mode in a.modes:
    batch = []
    for g in range(lo, hi + 1):
        names = grid_colours(g)
        _, text = S.make_input(cond, names)
        cb, order = make_codebook(random.Random(f"code-{g}")) if mode == "code" else (None, None)
        opts = {c: c for c in COLOURS} if mode == "colour" else {cb[c]: c for c in COLOURS}
        rng = random.Random(f"swap-{g}")
        specs = [("readback", None, [], False, q) for q in range(9)]
        for net in rng.sample(PAIRS, 5):
            fams = families(net, rng)
            fams["noncancel5"] = (noncancel(net, 5, random.Random(f"nc5-{g}-{net}")), False)
            for f, (seq, fil) in fams.items():
                final = apply(seq)[-1]
                specs += [(f, net, seq, fil, q) for q in range(9) if final[q] != q]
        for f, net, seq, fil, q in specs:
            if f not in a.fams:
                continue
            final = apply(seq)[-1] if seq else list(range(9))
            iid = f"{cond}|{mode}|{g}|{f}|{seq}|{q}"
            if iid in done:
                continue
            batch.append(dict(id=iid, cond=cond, mode=mode, grid=g, family=f, net=net, seq=seq, q=q, src=final[q],
                              target=names[final[q]], orig=names[q], hops=hops(seq, q) if seq else 0,
                              pair=(None, prompt(cond, seq, q, False, text, fil, cb, order)), key=None, opts=opts))
    with open(out, "a") as fh:
        for i in range(0, len(batch), a.bs):
            ch = batch[i:i + a.bs]
            res, _ = sc.score_pairs([b["pair"] for b in ch], [b["key"] for b in ch], [b["opts"] for b in ch],
                                    [b["target"] for b in ch], [b["id"] for b in ch])
            for b, r in zip(ch, res):
                row = {k: v for k, v in b.items() if k not in ("pair", "key", "opts")}
                row.update(correct=r["correct"], pred=r["pred"], capture=r["pred"] == b["orig"],
                           option_mass=r["option_mass"], top_token=r["top_token"], prefix=a.prefix, model=a.model, tmpl=a.tmpl)
                fh.write(json.dumps(row) + "\n")
    print(f"done {mode}: {len(batch)} items, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
