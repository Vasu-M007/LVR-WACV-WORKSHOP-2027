"""P21 (CLEVR) independent validator. Exit status 1 on any error.
Items are rebuilt from the frozen scene selection (experiments/transfer/p21_clevr.items, as the run did); every target
is recomputed from the prompt TEXT and the official scene metadata: the change sentence is parsed and executed by
analysis/provenance.py on the tagged objects' attributes, the asked object and attribute are parsed from the question,
and readback targets come from the metadata of the scene whose image is shown. Checks: completeness, duplicates, targets,
prediction among the attribute's values, correct flags.
Usage: PYTHONPATH=$PWD python analysis/p21_validate.py results/<model>/p21_<tag>.jsonl <split>"""
import json
import re
import sys
from collections import Counter

from analysis.provenance import parse_ops, run
from experiments.transfer.p21_clevr import ROOT, VALUES, items

path, split = sys.argv[1], sys.argv[2]
R = [json.loads(l) for l in open(path)]
SC = {s["image_index"]: s for s in json.load(open(f"{ROOT}/p21_scenes.json"))}
errors = []
err = lambda m: errors.append(m) if len(errors) < 50 else None
for k, n in Counter(r["id"] for r in R).items():
    if n > 1:
        err(f"duplicate {k}")
rows = {r["id"]: r for r in R}
want = items(split)
if set(rows) != {x["id"] for x in want}:
    err(f"item set differs: {len(set(rows) - {x['id'] for x in want})} extra, {len({x['id'] for x in want} - set(rows))} missing")
for x in want:
    r = rows.get(x["id"])
    if r is None:
        continue
    s = SC[x["image"]]
    objs = {str(v): s["objects"][int(k)] for k, v in s["labels"].items()}   # tag -> object metadata
    init = {t: {f: o[f] for f in ("color", "shape", "material")} for t, o in objs.items()}
    p = x["prompt"]
    q = re.search(r"code of the (color|shape|material) of object (\d+)\? Answer with one letter\.$", p)
    attr, tagq = q[1], q[2]
    oplines = [l[3:] for l in p.split("\n") if l.startswith("1. ")]
    ops = parse_ops("\n".join(oplines), list(init), ("color", "shape", "material")) if oplines else []
    exp = run(init, ops, ("color", "shape", "material"))[0][tagq][attr]
    if r["target"] != exp:
        err(f"{x['id']}: target {r['target']} != independent {exp}")
    if r["pred"] not in VALUES[attr]:
        err(f"{x['id']}: prediction {r['pred']} is not a {attr}")
    if r["correct"] != (r["pred"] == exp):
        err(f"{x['id']}: correct flag")
print(f"{path}: {len(R)} rows, {len(want)} expected; {len(errors)} error(s)")
for e in errors:
    print("  ERROR", e)
sys.exit(1 if errors else 0)
