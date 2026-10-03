"""Exploratory (post hoc, not registered): when a model answers with the stale (original) colour after writing out its
reasoning, does its own last written grid already show the correct value at the queried cell?

Reads results/<model>/p5b_cot_labelled.jsonl (P5'), labelled-text arm. A "written grid" is the last block of three
lines of exactly three capital code letters in the model's output; its cell q is compared with the correct code.
Writes results/cot_written_grid.txt and .json. Usage: python analysis/cot_written_grid.py"""
import random
import re

import pandas as pd

from gridsim.grid import make_codebook
from gridsim.items import grid_colours

ROW = re.compile(r"^\**\s*([A-Z])\s+([A-Z])\s+([A-Z])\s*\**$")


def last_grid(txt):
    rows = [l.strip() for l in txt.splitlines()]
    found = None
    for i in range(len(rows) - 2):
        m = [ROW.match(rows[i + k]) for k in range(3)]
        if all(m):
            found = [g for mm in m for g in mm.groups()]
    return found


lines, summary = [], {}
for m in ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit"]:
    c = pd.read_json(f"results/{m}/p5b_cot_labelled.jsonl", lines=True)
    c = c[c.cond == "L_txt_labelled"]
    rows = []
    for _, r in c.iterrows():
        cb, _ = make_codebook(random.Random(f"code-{r.grid}"))
        g = last_grid(r.text)
        rows.append(dict(family=r.family, stale=bool(r.capture), has_grid=g is not None,
                         grid_right=g is not None and g[r.q] == cb[r.target]))
    o = pd.DataFrame(rows)
    st = o[o.stale]
    summary[m] = {"items": len(o), "stale": len(st), "stale_with_correct_written_grid": int(st.grid_right.sum()),
                  "written_grid_present": round(float(o.has_grid.mean()), 3)}
    lines.append(f"{m}: labelled-text CoT items {len(o)}; written final grid present {o.has_grid.mean():.2f}; stale answers "
                 f"{len(st)}, of which the model's own written grid shows the correct value at the queried cell: "
                 f"{int(st.grid_right.sum())} ({st.grid_right.mean():.2f})")
open("results/cot_written_grid.txt", "w").write("\n".join(lines) + "\n")
import json  # noqa: E402
json.dump(summary, open("results/cot_written_grid.json", "w"), indent=1)
print("\n".join(lines))
