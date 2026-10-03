"""Diagnostic (not a paper experiment): does the model solve the task when allowed to reason in text?
Separates "does not understand the task / the operations" from "cannot do it silently in one pass"."""
import json
import random
import re
import sys

import torch

from gridsim.harness import Scorer
from gridsim.items import make_items, prompt_for

model = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-vl-7b"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
sc = Scorer(model)
items = [it for it in make_items(range(40), ["A_img_grid", "B_txt_rows"], ["colour"], ["minimal", "noncancel3"],
                                 readback=False, n=n) if not it["fixed"]]
rng = random.Random(0)
out = []
for cond in ("B_txt_rows", "A_img_grid"):
    for fam in ("minimal", "noncancel3"):
        sample = rng.sample([it for it in items if it["condition"] == cond and it["family"] == fam], 40)
        for i in range(0, len(sample), 20):
            chunk = sample[i:i + 20]
            pairs = [prompt_for(it, sc.family) for it in chunk]
            texts = [sc.chat_text(t.replace("Answer with one word.",
                                            "Think step by step, then finish with 'Answer: <color>'."),
                                  p is not None) for p, t in pairs]
            imgs = [p for p, _ in pairs] if pairs[0][0] is not None else None
            enc = sc.processor(text=texts, images=imgs, padding=True, return_tensors="pt").to("cuda")
            with torch.no_grad():
                gen = sc.model.generate(**enc, max_new_tokens=500, do_sample=False)
            for it, g in zip(chunk, gen):
                txt = sc.tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                m = re.findall(r"Answer:\s*\**\s*([A-Za-z]+)", txt)
                pred = m[-1].lower() if m else None
                out.append(dict(condition=cond, family=fam, net=it["net"], target=it["target"], pred=pred,
                                correct=pred == it["target"], text=txt))
        acc = [o["correct"] for o in out if o["condition"] == cond and o["family"] == fam]
        print(f"CoT {model} n={n} {cond} {fam}: {sum(acc)}/{len(acc)} correct", flush=True)
json.dump(out, open(f"results/{model}/diag_cot_n{n}.json", "w"), indent=1)
