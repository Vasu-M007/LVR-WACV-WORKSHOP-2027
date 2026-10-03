"""Format check (PREREG.md, M1): pick a model's assistant prefill from the PILOT runs only (grids 0-19, colour mode).
Rule (fixed before any confirmatory data): of "Answer:" and "Answer: **", take the one whose MINIMUM mean option mass
over the colour conditions is higher. Prints the prefill; with --report also prints the masses and the u = 1 competence
(minimal-family accuracy, image and text) used to admit the non-Qwen model.

Usage: python experiments/swaps/choose_prefix.py qwen2.5-vl-7b [--report]"""
import os
import sys

import pandas as pd

model = sys.argv[1]
files = {"Answer:": f"results/{model}/swap_pilot.jsonl", "Answer: **": f"results/{model}/swap_pilot_boldprefix.jsonl"}
best, report = None, []
for prefix, path in files.items():
    if not os.path.exists(path):
        continue
    df = pd.read_json(path, lines=True)
    df = df[(df["mode"] == "colour") & (df.grid < 20)]
    mass = df.groupby("cond").option_mass.mean()
    mini = df[df.family == "minimal"].groupby("cond").correct.mean()
    report.append(f"{prefix!r:14s} min mass {mass.min():.3f} | " + " ".join(f"{c[:5]} {m:.3f}" for c, m in mass.items())
                  + f" | minimal acc A {mini.get('A_img_grid', float('nan')):.3f} B {mini.get('B_txt_rows', float('nan')):.3f}")
    if best is None or mass.min() > best[1]:
        best = (prefix, mass.min())
if "--report" in sys.argv:
    print("\n".join(report), file=sys.stderr)
print(best[0])
