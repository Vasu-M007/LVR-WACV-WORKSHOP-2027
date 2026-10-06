"""Escape sprint: does an update rule learned only from TEXT states transfer to image states, longer chains, a new
operator family and real photos? LoRA on the language model only; training items: labelled text, families minimal and
chain2 (1-2 swaps) plus readback, code and colour answers, train grids 1000-1149; loss on the single answer token.
Evaluation (same items before and after training): swaps (readback / minimal / noncancel3 / noncancel5) in labelled
text and image, eval grids 1200-1219; one global operation (gridsim.transforms.OPS) in text and image, grids
1200-1209; COCO photo swaps (all 102 candidate photos). Code mode throughout.

Usage: python experiments/escape/lora_transfer.py --model internvl3.5-8b --prefix "Answer: **" --exp esc_lora_pilot"""
import argparse, json, math, os, random, time

import torch
from peft import LoraConfig, get_peft_model

from experiments.escape.coco_items import build_coco_items
from gridsim.grid import COLOURS, GridSpace, make_codebook
from gridsim.harness import Scorer
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, families, noncancel, prompt
from gridsim.transforms import OPS

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prefix", required=True)
ap.add_argument("--train_grids", default="1000-1149")
ap.add_argument("--eval_grids", default="1200-1219")
ap.add_argument("--op_grids", default="1200-1209")
ap.add_argument("--train_fams", nargs="+", default=["minimal", "chain2"])
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--exp", default="esc_lora_pilot")
ap.add_argument("--skip_pre", action="store_true")
a = ap.parse_args()

sc = Scorer(a.model, answer_prefix=a.prefix)
count = lambda s: len(sc.tok(s, add_special_tokens=False).input_ids)
S = GridSpace(3)
rng_lo = lambda s: tuple(map(int, s.split("-")))


def swap_items(grids, conds, fams, modes=("code",), readback=True):
    out = []
    for cond in conds:
        for mode in modes:
            for g in range(grids[0], grids[1] + 1):
                names = grid_colours(g)
                image, text = S.make_input(cond, names, family=sc.family, pad_to_tokens=sc.img_tokens, count_tokens=count)
                cb, order = make_codebook(random.Random(f"code-{g}")) if mode == "code" else (None, None)
                opts = {c: c for c in COLOURS} if mode == "colour" else {cb[c]: c for c in COLOURS}
                rng = random.Random(f"swap-{g}")
                specs = [("readback", [], q) for q in range(9)] if readback else []
                for net in rng.sample(PAIRS, 5):
                    fs = families(net, rng)
                    fs["noncancel5"] = (noncancel(net, 5, random.Random(f"nc5-{g}-{net}")), False)
                    for f, (seq, fil) in fs.items():
                        fin = apply(seq)[-1]
                        specs += [(f, seq, q) for q in range(9) if fin[q] != q]
                for f, seq, q in specs:
                    if f != "readback" and f not in fams:
                        continue
                    fin = apply(seq)[-1] if seq else list(range(9))
                    out.append(dict(task="swaps", cond=cond, mode=mode, grid=g, fam=f, q=q, target=names[fin[q]],
                                    orig=names[q], pair=(image, prompt(cond, seq, q, image is not None, text, False, cb, order)),
                                    key=("lora", cond, tuple(names)), opts=opts,
                                    code=(cb[names[fin[q]]] if mode == "code" else names[fin[q]])))
    return out


def op_items(grids, conds):
    out = []
    for cond in conds:
        for g in range(grids[0], grids[1] + 1):
            names = grid_colours(g)
            image, text = S.make_input(cond, names, family=sc.family, pad_to_tokens=sc.img_tokens, count_tokens=count)
            cb, order = make_codebook(random.Random(f"code-{g}"))
            opts = {cb[c]: c for c in COLOURS}
            for op in OPS:
                fin = apply([op])[-1]
                for q in range(9):
                    if fin[q] == q:
                        continue
                    out.append(dict(task="ops", cond=cond, mode="code", grid=g, fam=op, q=q, target=names[fin[q]],
                                    orig=names[q], pair=(image, prompt(cond, [op], q, image is not None, text, False, cb, order)),
                                    key=("lora", cond, tuple(names)), opts=opts))
    return out


def evaluate(items, stage, out):
    with open(out, "a") as fh:
        for i in range(0, len(items), a.bs):
            ch = items[i:i + a.bs]
            imgs = {it["pair"][0] is not None for it in ch}
            groups = [[it for it in ch if (it["pair"][0] is not None) == h] for h in imgs]
            for grp in groups:
                res, _ = sc.score_pairs([it["pair"] for it in grp], [it["key"] for it in grp], [it["opts"] for it in grp],
                                        [it["target"] for it in grp], [str(j) for j in range(len(grp))],
                                        use_vis_cache=False)
                for it, r in zip(grp, res):
                    row = {k: it.get(k) for k in ("task", "cond", "mode", "grid", "fam", "q", "target", "orig", "image_id",
                                                  "kind", "side")}
                    row.update(stage=stage, pred=r["pred"], correct=r["correct"], capture=r["pred"] == it["orig"],
                               option_mass=r["option_mass"])
                    fh.write(json.dumps(row) + "\n")


ev = (swap_items(rng_lo(a.eval_grids), ["L_txt_labelled", "A_img_grid"], ["minimal", "noncancel3", "noncancel5"])
      + op_items(rng_lo(a.op_grids), ["L_txt_labelled", "A_img_grid"]))
for it in build_coco_items(sc, 0, 101):
    it2 = dict(it)
    it2.update(task="coco", cond="photo", mode="code", fam=it["fam"], pair=(it["image"], it["prompt"]))
    ev.append(it2)
out = f"results/{a.model}/{a.exp}.jsonl"
t0 = time.time()
if not a.skip_pre:
    evaluate(ev, "pre", out)
    print(f"pre-eval: {len(ev)} items, {time.time() - t0:.0f} s", flush=True)

# ---- training ----
train = swap_items(rng_lo(a.train_grids), ["L_txt_labelled"], a.train_fams, modes=("code", "colour"))
random.Random(0).shuffle(train)
targets = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
cfg = LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.0, target_modules=targets, bias="none")
sc.model = get_peft_model(sc.model, cfg)
sc.model.print_trainable_parameters()
opt = torch.optim.AdamW([p for p in sc.model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
steps = math.ceil(len(train) / a.bs) * a.epochs
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / steps))
sc.model.train()
step, losses = 0, []
for ep in range(a.epochs):
    for i in range(0, len(train), a.bs):
        ch = train[i:i + a.bs]
        texts = [sc.chat_text(it["pair"][1], False) for it in ch]
        enc = sc.processor(text=texts, padding=True, return_tensors="pt").to(sc.device)
        tgt = torch.tensor([sc.token_ids(it["code"])[0] for it in ch], device=sc.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outp = sc.model(**enc, use_cache=False, logits_to_keep=1)
        loss = torch.nn.functional.cross_entropy(outp.logits[:, -1, :].float(), tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in sc.model.parameters() if p.requires_grad], 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        losses.append(loss.item()); step += 1
        if step % 50 == 0:
            print(f"step {step}/{steps} loss {sum(losses[-50:]) / 50:.4f}", flush=True)
sc.model.eval()
sc.model = sc.model.merge_and_unload()
print(f"trained {steps} steps on {len(train)} items, {time.time() - t0:.0f} s", flush=True)
evaluate(ev, "post", out)
print(f"post-eval done, {time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
