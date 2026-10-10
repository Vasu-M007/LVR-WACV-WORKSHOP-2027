"""P19 (amendment 30) independent validator. Exit status 1 on any error.

For every target group the prompts are rebuilt from the seeds (experiments/escape/p17_split.grid_item, as the run did),
but every expected answer is recomputed WITHOUT the generator's labels: the operation sentences and the question are
parsed from the prompt text (analysis/provenance.py, regular expressions written from the sentence templates) and
executed on the grid's initial values; the code line is parsed to rebuild the answer options. Checks:
  - each row's target, at_b / at_c / at_m / at_o and correct agree with the independently computed values and the
    row's prediction; m = the stated source of the asked feature (parsed from the source's split-copy sentence);
  - source rows: their targets equal the independent final value of the asked feature at q;
  - completeness: per group one unpatched row, one row per patched source type x layer, one identity row per identity
    layer and one row per source run; no duplicate ids;
  - pairs: every cluster holds exactly two grids that are each other's partners, and no grid is in two clusters;
  - identity: every self-patch reproduces the unpatched prediction (and its scores within 1e-3).
Usage: PYTHONPATH=$PWD python analysis/p19_validate.py results/<model>/p19_routes_<tag>.jsonl [--grids lo-hi] [--partial]
(--grids: the run's grid block, needed when the file covers only part of it; --partial: smoke tests, which hold only
some groups, so pair completeness is not required)"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict

from analysis.provenance import GRID_CELLS, parse_ops, run
from experiments.escape.feature_swap import OPTXT
from experiments.escape.p17_split import grid, grid_item, triples
from gridsim.swaps import NAMES

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--grids", default="")
ap.add_argument("--partial", action="store_true")
A = ap.parse_args()
path = A.path
R = [json.loads(l) for l in open(path)]
errors = []
err = lambda m: errors.append(m) if len(errors) < 50 else None

ids = Counter(r["id"] for r in R)
for k, n in ids.items():
    if n > 1:
        err(f"duplicate id {k} x{n}")

grids = sorted({r["grid"] for r in R if not r["stype"].startswith("source:")})
lo, hi = map(int, A.grids.split("-")) if A.grids else (grids[0], grids[-1])
N = hi - lo + 1
partner = lambda g: lo + ((g - lo + N // 2) % N)
clusters = defaultdict(set)
for r in R:
    if not r["stype"].startswith("source:"):
        clusters[r["pair"]].add(r["grid"])
        if r["s_grid"] != partner(r["grid"]):
            err(f"{r['id']}: source grid {r['s_grid']} is not the partner of {r['grid']}")
seen = set()
for c, gs in clusters.items():
    if not A.partial and (len(gs) != 2 or min(gs) != c or partner(min(gs)) != max(gs)):
        err(f"cluster {c}: grids {sorted(gs)}")
    if seen & gs:
        err(f"cluster {c} shares grids with another cluster")
    seen |= gs


def initial(g):
    G = grid(g)
    return {GRID_CELLS[k]: {"color": G["cols"][k], "shape": G["shapes"][k]} for k in range(9)}


def solve(prompt, g):
    """(asked feature, asked cell index, final value, options {letter: value}, ops) from the prompt text alone."""
    lines = prompt.split("\n")
    i = lines.index("Apply the following operations to the grid, in order.")
    oplines = [l for l in lines[i + 1:] if re.match(r"^\d+\. ", l)]
    ops = parse_ops("\n".join(oplines), GRID_CELLS)
    q = re.search(r"what is the code of the (color|shape) of the tile in the ([a-z-]+) cell\? Answer with one letter\.$",
                  prompt)
    feat, cell = q[1], q[2]
    code = re.search(r"(Color|Shape) codes: (.*)\.\n", prompt)
    opts = {}
    for part in code[2].split(", "):
        v, x = part.split(" = ")
        opts[x] = v
    final, _ = run(initial(g), ops, ("color", "shape"))
    return feat, GRID_CELLS.index(cell), final[cell][feat], opts, ops


def stated_sources(ops):
    """The split-copy sentence's source cell per feature."""
    for op in ops:
        if op[0] == "copy" and len(op[2]) == 2:
            return {f: GRID_CELLS.index(s) for f, s in op[2].items()}
    return None


# rebuild the groups' prompts exactly as the run did (labels are recomputed from the text above)
OTHER = {"color": "shape", "shape": "color"}

rows_by_key = defaultdict(list)
for r in R:
    rows_by_key["|".join(r["id"].split("|")[:3])].append(r)
pilot = not any(r["stype"] == "s2cs" for r in R)
stypes = ["s0", "sf"] if pilot else ["s2cs", "s2sc", "s0", "sf", "x1u"]
layers = sorted({r["layer"] for r in R if r["stype"] == "s0"})
self_layers = sorted({r["layer"] for r in R if r["stype"] == "self"})
n_groups = 0
for g in range(lo, hi + 1):
    s = partner(g)
    for t, tri in enumerate(triples(g)):
        q, b, c, d, e = tri
        rest = [k for k in range(9) if k not in (q, b, c)]
        x, y = sorted(random.Random(f"p17sf-{g}-{t}").sample(rest, 2))
        for f in ("color", "shape"):
            key = f"{g}|{t}|{f}"
            rows = rows_by_key.get(key, [])
            if not rows:
                continue
            n_groups += 1
            tgt = grid_item(grid(g), t, tri, f"W_{min(d, e)}_{max(d, e)}", f, "A")
            tf, tq, tval, topts, _ = solve(tgt["prompt"], g)
            if (tf, tq) != (f, q):
                err(f"{key}: target question parsed as {tf} of cell {tq}")
            vals = [initial(g)[GRID_CELLS[k]][f] for k in range(9)]
            src_prompts = {"s2cs": grid_item(grid(s), t, tri, "S2cs", f, "A"),
                           "s2sc": grid_item(grid(s), t, tri, "S2sc", f, "A"),
                           "s0": grid_item(grid(s), t, tri, "S0", f, "A"),
                           "sf": grid_item(grid(s), t, tri, f"W_{x}_{y}", f, "A")}
            old = f"1. {OPTXT['obj'].format(NAMES[x], NAMES[y])}"
            assert src_prompts["sf"]["prompt"].count(old) == 1
            xq, xb = sorted((q, b))
            src_prompts["x1u"] = dict(prompt=src_prompts["sf"]["prompt"].replace(
                old, f"1. {OPTXT['col' if OTHER[f] == 'color' else 'shp'].format(NAMES[xq], NAMES[xb])}"))
            m_cell = None
            if not pilot:
                _, _, _, _, ops2 = solve(src_prompts["s2cs"]["prompt"], s)
                m_cell = stated_sources(ops2)[f]
            want = Counter({("none", None): 1})
            for st in stypes:
                for L in layers:
                    want[(st, L)] += 1
            for L in self_layers:
                want[("self", L)] += 1
            for st in stypes:
                want[("source:" + st, None)] += 1
            got = Counter((r["stype"], r["layer"] if not r["stype"].startswith("source:") else None) for r in rows)
            if got != want:
                err(f"{key}: rows {dict(got)} != expected {dict(want)}")
            none = [r for r in rows if r["stype"] == "none"]
            for r in rows:
                if r["stype"].startswith("source:"):
                    st = r["stype"][7:]
                    _, _, ex, _, _ = solve(src_prompts[st]["prompt"], s)
                    if st == "x1u" and ex != initial(s)[GRID_CELLS[q]][f]:
                        err(f"{r['id']}: the exchange changed the asked feature")
                    if r["target"] != ex:
                        err(f"{r['id']}: source target {r['target']} != independent {ex}")
                    continue
                if r["target"] != tval or r["vals"] != vals:
                    err(f"{r['id']}: target/vals differ from the independent rebuild")
                p = r["pred"]
                if p not in topts.values():
                    err(f"{r['id']}: prediction {p} not among the parsed options")
                chk = dict(correct=p == tval, at_b=p == vals[b], at_c=p == vals[c])
                if m_cell is not None:
                    o_cell = c if m_cell == b else b
                    chk.update(at_m=p == vals[m_cell], at_o=p == vals[o_cell])
                    if r["m"] != m_cell:
                        err(f"{r['id']}: m {r['m']} != stated source {m_cell}")
                for k, v in chk.items():
                    if r[k] != v:
                        err(f"{r['id']}: {k}={r[k]} but independent {v}")
                if r["stype"] == "self":
                    if none and (r["pred"] != none[0]["pred"] or
                                 max(abs(r["scores"][k] - none[0]["scores"][k]) for k in none[0]["scores"]) > 1e-3):
                        err(f"{r['id']}: identity patch changed the answer or scores")

print(f"{path}: {len(R)} rows, {n_groups} target groups, {len(clusters)} pair clusters, layers {layers}, "
      f"identity layers {self_layers}; {len(errors)} error(s)")
for e in errors:
    print("  ERROR", e)
sys.exit(1 if errors else 0)
