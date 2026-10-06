"""Independent validity checks for P15 (does not use analysis/esc_c16.py or the experiment scripts' item builders).

Rebuilds, from the seeds alone, the correct answer, the original value and the partner's value of every row of the
registered result files, re-scores `correct` / `stale` / `leak` from `pred`, checks completeness (expected item counts
per grid/set), unique items, answer-option mass, readback sanity, and that the job files carry the registered prefill.

Usage: PYTHONPATH=$PWD .venv/bin/python analysis/p15_validate.py"""
import collections, json, os, random, re, sys

from gridsim.grid import PALETTE
from gridsim.items import grid_colours
from gridsim.swaps import PAIRS, apply, noncancel

SHAPES = ["circle", "square", "triangle", "star", "heart", "cross", "diamond", "moon", "arrow"]
MODELS = {"internvl3.5-8b": "Answer: **", "qwen2.5-vl-7b": "Answer:", "gemma3-27b-4bit": "Answer: **",
          "qwen2.5-vl-32b-4bit": "Answer: **"}
GRIDS, PF_GRIDS, SETS = range(580, 620), range(640, 680), range(1000, 1120)
problems = []   # structural errors (wrong answers, missing or duplicate rows, wrong prefill): exit status 1
warnings = []   # low option mass: kept and disclosed, not an error


def bad(msg):
    problems.append(msg)


def load(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else None


def grid_state(g):
    cols = grid_colours(g)
    sh = SHAPES[:]; random.Random(f"fshape-{g}").shuffle(sh)
    nets = random.Random(f"fpairs-{g}").sample(PAIRS, 3)
    return cols, sh, nets


def expect_feature(r):
    cols, sh, nets = grid_state(r["grid"])
    q = r["q"]
    if r["depth"] == "readback":
        v = (cols if r["feat"] == "color" else sh)[q]
        return v, v, None
    net = tuple(r["net"])
    assert net in [tuple(n) for n in nets], ("net not drawn for this grid", r["grid"], net)
    seq = [net] if r["depth"] == "n1" else noncancel(net, 3, random.Random(f"fnc3-{r['grid']}-{net}"))
    fin = apply(seq)[-1]
    moved = r["op"] == "obj" or (r["op"] == "col" and r["feat"] == "color") or (r["op"] == "shp" and r["feat"] == "shape")
    vals = cols if r["feat"] == "color" else sh
    return (vals[fin[q]] if moved else vals[q]), vals[q], vals[fin[q]]


def rescore(r, tgt, orig, partner, where):
    if r["target"] != tgt or r["orig"] != orig or (partner is not None and r.get("partner") != partner):
        bad(f"{where}: rebuilt answer differs: {r['target'], r['orig'], r.get('partner')} vs {tgt, orig, partner}")
    if r["correct"] != (r["pred"] == tgt):
        bad(f"{where}: correct mis-scored")
    if "stale" in r and r["stale"] != (r["pred"] == orig):
        bad(f"{where}: stale mis-scored")
    if partner is not None and r["leak"] != (r["pred"] == partner):
        bad(f"{where}: leak mis-scored")


for m, prefix in MODELS.items():
    # job file prefill
    jobs = [f for d in ("jobs/queue", "jobs/done") if os.path.isdir(d) for f in os.listdir(d) if f.startswith("107_p15") and m in f]
    for f in jobs:
        txt = open(os.path.join("jobs/queue" if os.path.exists(f"jobs/queue/{f}") else "jobs/done", f)).read()
        if f"--prefix {prefix if ' ' not in prefix else repr(prefix)}" not in txt and f"--prefix '{prefix}'" not in txt:
            bad(f"{m}: job {f} lacks the registered prefill {prefix!r}")
    fs = load(f"results/{m}/esc_feature_conf.jsonl")
    if fs is None:
        bad(f"{m}: esc_feature_conf.jsonl missing"); continue
    keys = collections.Counter((r["cond"], r["grid"], r["depth"], r["op"], r["feat"], r["q"], tuple(r["net"] or ())) for r in fs)
    if any(c > 1 for c in keys.values()):
        bad(f"{m}: duplicate feature rows")
    per_grid = collections.Counter(r["grid"] for r in fs)
    if sorted(per_grid) != list(GRIDS) or set(per_grid.values()) != {180}:
        bad(f"{m}: feature completeness {len(per_grid)} grids, counts {set(per_grid.values())} (expected 40 x 180)")
    for r in fs:
        rescore(r, *expect_feature(r), f"{m} feature")
        if r["option_mass"] < 0.5:
            warnings.append(f"{m}: low option mass {r['option_mass']:.2f}")
    rb = [r for r in fs if r["depth"] == "readback"]
    for cond in ("L", "A"):
        acc = sum(r["correct"] for r in rb if r["cond"] == cond) / max(1, sum(r["cond"] == cond for r in rb))
        print(f"{m} readback {cond}: {acc:.3f}")
    fw = load(f"results/{m}/esc_feature_word_conf.jsonl") or []
    if len(fw) != 40 * 72:
        bad(f"{m}: word-answer rows {len(fw)} (expected 2880, text only)")
    for r in fw:
        rescore(r, *expect_feature(r), f"{m} word")
    # people task
    pp = load(f"results/{m}/esc_people_conf.jsonl") or []
    if sorted({r['set'] for r in pp}) != list(SETS) or len(pp) != 120 * 32:
        bad(f"{m}: people rows {len(pp)} (expected 3840)")
    from experiments.escape.people_swap import NAMES as PN, HATS, PETS
    for r in pp:
        g = random.Random(f"people-{r['set']}")
        ppl = g.sample(PN, 4); hats = g.sample(HATS, 4); pets = g.sample(PETS, 4)
        vals = hats if r["feat"] == "hat" else pets
        if r["depth"] == "readback":
            rescore(r, vals[r["q"]], vals[r["q"]], None, f"{m} people")
            continue
        # partner = the other of the two exchanged people (net effect is the single exchange in n1 and n3)
        g.sample(CODE := list("BDFGHJKLMNPQRSTVWXZ"), 18); h2, p2 = HATS[:], PETS[:]; g.shuffle(h2); g.shuffle(p2)
        x, y = g.sample(range(4), 2)
        p = y if r["q"] == x else x
        moved = r["op"] in (r["feat"], "both")
        rescore(r, vals[p] if moved else vals[r["q"]], vals[r["q"]], vals[p], f"{m} people")
    # boxes task
    bx = load(f"results/{m}/esc_boxes_conf.jsonl") or []
    if sorted({r['set'] for r in bx}) != list(SETS) or len(bx) != 120 * 32:
        bad(f"{m}: boxes rows {len(bx)} (expected 3840)")
    from experiments.escape.boxes_swap import COLS as BC, KINDS as BK
    for r in bx:
        g = random.Random(f"boxes-{r['set']}")
        cols = g.sample(BC, 4); kinds = g.sample(BK, 4)
        vals = cols if r["feat"] == "color" else kinds
        if r["depth"] == "readback":
            rescore(r, vals[r["q"]], vals[r["q"]], None, f"{m} boxes"); continue
        g.sample(list("BDFGHJKLMNPQRSTVWXZ"), 18); c2, k2 = BC[:], BK[:]; g.shuffle(c2); g.shuffle(k2)
        x, y = g.sample(range(4), 2)
        p = y if r["q"] == x else x
        moved = r["op"] == "obj" or (r["op"] == "col" and r["feat"] == "color") or (r["op"] == "knd" and r["feat"] == "kind")
        rescore(r, vals[p] if moved else vals[r["q"]], vals[r["q"]], vals[p], f"{m} boxes")
    # photo frames
    pf = load(f"results/{m}/esc_photoframe_conf.jsonl") or []
    if sorted({r['grid'] for r in pf}) != list(PF_GRIDS):
        bad(f"{m}: photo-frame grids incomplete")
    from gridsim.objects import grid_objects
    for r in pf:
        objs, _ = grid_objects(r["grid"]); frames = grid_colours(r["grid"])
        vals = objs if r["feat"] == "object" else frames
        if r["op"] == "readback":
            rescore(r, vals[r["q"]], vals[r["q"]], None, f"{m} photoframe"); continue
        nets = [tuple(n) for n in random.Random(f"pfpairs-{r['grid']}").sample(PAIRS, 3)]
        net = tuple(r["net"])
        if net not in nets or r["q"] not in net:
            bad(f"{m} photoframe: pair not drawn for this grid"); continue
        p = net[1] if r["q"] == net[0] else net[0]
        moved = r["op"] == "obj" or (r["op"] == "frm" and r["feat"] == "frame") or (r["op"] == "pho" and r["feat"] == "object")
        rescore(r, vals[p] if moved else vals[r["q"]], vals[r["q"]], vals[p], f"{m} photoframe")
    # controls: re-score only (targets are rebuilt for the wording arm)
    for name in ("featctl", "featwording", "featnovel", "featmention", "featconj"):
        rows = load(f"results/{m}/esc_{name}_conf.jsonl") or []
        if not rows:
            bad(f"{m}: esc_{name}_conf.jsonl missing")
        for r in rows:
            if r["correct"] != (r["pred"] == r["target"]):
                bad(f"{m} {name}: correct mis-scored")
            if r["part"] == "wording" or r["part"] == "ko":
                cols, sh, nets = grid_state(r["grid"])
                vals = cols if r["feat"] == "color" else sh
                moved = (r["op"] == "col") == (r["feat"] == "color")
                tgt = vals[r["p"]] if moved else vals[r["q"]]
                if r["target"] != tgt or r["partner"] != vals[r["p"]]:
                    bad(f"{m} {name}: wording target rebuilt differently")

print(f"{len(problems)} structural errors; {len(warnings)} warnings (option mass < 0.5; rows kept, disclosed)")
for p in problems[:40]:
    print(" - ERROR", p)
for w in warnings[:40]:
    print(" - warning", w)
print("ALL CHECKS PASS" if not problems else "CHECKS FAILED")
sys.exit(1 if problems else 0)
