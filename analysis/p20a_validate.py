"""P20a (amendment 31) independent validator. Exit status 1 on any error.
Prompts are rebuilt from the seeds (experiments/escape/p20_joint.build, as the run did); every target and option set is
recomputed from the prompt TEXT (operation sentences parsed and executed by analysis/provenance.py; the code line
parsed), never from the generator's labels. Checks: completeness (each grid x triple x sequence x question x condition
once), no duplicate ids, target and options per row, the row's prediction among the options, its correct flag.
Usage: PYTHONPATH=$PWD python analysis/p20a_validate.py results/<model>/p20a_<tag>.jsonl lo-hi [L A]"""
import json
import re
import sys
from collections import Counter

from analysis.provenance import GRID_CELLS, parse_ops, run
from experiments.escape.p17_split import grid
from experiments.escape.p20_joint import build

path, gr = sys.argv[1], sys.argv[2]
conds = sys.argv[3:] or ["L", "A"]
lo, hi = map(int, gr.split("-"))
R = [json.loads(l) for l in open(path)]
errors = []
err = lambda m: errors.append(m) if len(errors) < 50 else None
ids = Counter(r["id"] for r in R)
for k, n in ids.items():
    if n > 1:
        err(f"duplicate {k}")
rows = {r["id"]: r for r in R}
want = build(lo, hi, conds)
if set(rows) != {it["id"] for it in want}:
    err(f"item set differs: {len(set(rows) - {it['id'] for it in want})} extra, "
        f"{len({it['id'] for it in want} - set(rows))} missing")
for it in want:
    r = rows.get(it["id"])
    if r is None:
        continue
    p = it["prompt"]
    G = grid(it["grid"])
    init = {GRID_CELLS[k]: {"color": G["cols"][k], "shape": G["shapes"][k]} for k in range(9)}
    ops = parse_ops("\n".join(l for l in p.split("\n") if re.match(r"^\d+\. ", l)), GRID_CELLS)
    q = re.search(r"code of (the tile|the color of the tile|the shape of the tile) in the ([a-z-]+) cell\? Answer with one letter\.$", p)
    fin = run(init, ops, ("color", "shape"))[0][q[2]]
    exp = {"the tile": f"{fin['color']} {fin['shape']}", "the color of the tile": fin["color"],
           "the shape of the tile": fin["shape"]}[q[1]]
    opts = {}
    for part in re.search(r"codes: (.*)\.\n", p)[1].split(", "):
        v, x = part.rsplit(" = ", 1)
        opts[x] = v
    if r["target"] != exp:
        err(f"{it['id']}: target {r['target']} != independent {exp}")
    if r["opts"] != opts:
        err(f"{it['id']}: options differ from the parsed code line")
    if r["pred"] not in opts.values():
        err(f"{it['id']}: prediction {r['pred']} not an option")
    if r["correct"] != (r["pred"] == exp):
        err(f"{it['id']}: correct flag")
print(f"{path}: {len(R)} rows, {len(want)} expected; {len(errors)} error(s)")
for e in errors:
    print("  ERROR", e)
sys.exit(1 if errors else 0)
