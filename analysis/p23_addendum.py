"""P23 addendum 34b (registered before any Gemma / 7B / 32B P23 confirmatory data): hypotheses discovered post hoc in
InternVL's arm C confirmation data (InternVL is the discovery sample there and is reported, not tested), tested
prospectively in Gemma (primary, 97.5%), the 7B and the 32B (95%). Arm G is tested in all four models (InternVL's arm G
data were being generated when this was written; nothing from them had been computed apart from an inadvertent print
of the registered arm G block on its first 2 pairs, which contains none of these measures).
Pair-cluster bootstrap, 4000 resamples, seed 0. Colour questions, L*, original overlay.
  H34i  instruction-role pointer (arm C): IR_C = P(answer = colour of the target's e | s0) - P(same | sf), on rows where
        e's colour is unique among the target scene's objects and differs from the correct answer. e is the object the
        target's own instruction copies from ("Object D takes the color and the shape of object E."). ROLE POINTER if
        lower > 0. Also reported for s2cs, s2sc and x1u.
  H34j  shape-keyed retrieval (arm C): with the sf patch, the per-object answer rate for target objects that share the
        shape of the source's queried object q minus that for objects of another shape (objects whose colour is unique in
        the scene and differs from the correct answer). SHAPE-KEYED if lower > 0.
  H34k  instruction-role pointer (arm G): IR_G = P(answer = value of the target tile carrying the target instruction's
        copied-from tag | s0) - P(same | sf), both overlays pooled. ROLE POINTER if lower > 0.
Usage: python analysis/p23_addendum.py <tag> [models...] [--dry]"""
import json
import random
import sys
from collections import defaultdict

from experiments.escape.p23_tagged_grid import groups

args = [x for x in sys.argv[1:] if not x.startswith("--")]
DRY = "--dry" in sys.argv
ONLY_C = "--arm-c-only" in sys.argv   # used to print InternVL's discovery numbers without touching arm G
TAG = args[0]
MODELS = args[1:] or ["internvl3.5-8b", "gemma3-27b-4bit", "qwen2.5-vl-7b", "qwen2.5-vl-32b-4bit"]
LEVEL = {"internvl3.5-8b": 0.975, "gemma3-27b-4bit": 0.975, "qwen2.5-vl-7b": 0.95, "qwen2.5-vl-32b-4bit": 0.95}
NB = 4000
PAIRS = {p["pair"]: p for p in json.load(open("data/clevr/p23_pairs.json"))["pairs"]}
GRID_RANGE = {"conf": (2600, 2759), "dev": (2560, 2599)}[TAG]


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


def boot(by, fn, level):
    keys = sorted(by)
    est = fn([by[k] for k in keys])
    rng = random.Random(0)
    bs = sorted(fn([by[rng.choice(keys)] for _ in keys]) for _ in range(NB))
    a = (1 - level) / 2
    return [est, bs[int(a * NB)], bs[int((1 - a) * NB) - 1]]


def f3(x):
    return f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"


def member(p, scene):
    return next(m for m in p["members"] if m["image_index"] == scene)


out, lines = {}, []
for M in MODELS:
    res, lvl = {}, LEVEL[M]
    try:
        R = [json.loads(l) for l in open(f"results/{M}/p23_routes_{TAG}.jsonl")]
    except FileNotFoundError:
        R = []
    if R:
        R = [r for r in R if r.get("overlay") == "orig" and r.get("feat") == "color" and r.get("layer") == r.get("lstar")]
        by = defaultdict(list)
        for r in R:
            p = PAIRS[r["pair"]]
            T, S = member(p, r["scene"]), member(p, r["s_scene"])
            cols = [o["color"] for o in T["objects"]]
            e_col = T["objects"][T["roles"]["e"]]["color"]
            row = dict(stype=r["stype"], e_ok=cols.count(e_col) == 1 and e_col != r["target"], at_e=r["pred"] == e_col)
            if r["stype"] == "sf":
                shp = S["objects"][S["roles"]["q"]]["shape"]
                row["objs"] = [(o["shape"] == shp, r["pred"] == o["color"]) for o in T["objects"]
                               if cols.count(o["color"]) == 1 and o["color"] != r["target"]]
            by[r["pair"]].append(row)

        def ir(st):
            return lambda G: mean(x["at_e"] for g in G for x in g if x["stype"] == st and x["e_ok"]) - \
                mean(x["at_e"] for g in G for x in g if x["stype"] == "sf" and x["e_ok"])
        res["H34i_IR_C_s0"] = boot(by, ir("s0"), lvl)
        for st in ("s2cs", "s2sc", "x1u"):
            res[f"IR_C_{st}"] = boot(by, ir(st), 0.95)
        res["H34j_SK"] = boot(by, lambda G: mean(h for g in G for x in g if x["stype"] == "sf" for s, h in x["objs"] if s) -
                              mean(h for g in G for x in g if x["stype"] == "sf" for s, h in x["objs"] if not s), lvl)
        res["n_e_ok_s0"] = sum(x["e_ok"] for g in by.values() for x in g if x["stype"] == "s0")
        disc = " (discovery sample: reported, not tested)" if M == "internvl3.5-8b" else ""
        res["H34i"] = ("ROLE POINTER" if res["H34i_IR_C_s0"][1] > 0 else "NOT SHOWN") + disc
        res["H34j"] = ("SHAPE-KEYED" if res["H34j_SK"][1] > 0 else "NOT SHOWN") + disc
        lines.append(f"== {M} arm C (level {lvl}{disc})")
        lines.append(f"  H34i IR_C (s0 - sf; {res['n_e_ok_s0']} s0 rows) {f3(res['H34i_IR_C_s0'])} -> {res['H34i']}; "
                     f"s2cs {f3(res['IR_C_s2cs'])}, s2sc {f3(res['IR_C_s2sc'])}, x1u {f3(res['IR_C_x1u'])}")
        lines.append(f"  H34j shape-keyed (sf) {f3(res['H34j_SK'])} -> {res['H34j']}")
    try:
        RG = [] if ONLY_C else [json.loads(l) for l in open(f"results/{M}/p23g_routes_{TAG}.jsonl")]
    except FileNotFoundError:
        RG = []
    if RG:
        G = {g["key"]: g for g in groups(*GRID_RANGE)}
        byg = defaultdict(list)
        for r in RG:
            if r["stype"] not in ("s0", "sf") or r["layer"] != r["lstar"]:
                continue
            g = G["|".join(r["id"].split("|")[:4])]
            prompt = g["target"][r["overlay"]]["prompt"]
            etag = int(prompt.split("of tile ")[1].split(".")[0])   # "Tile D takes the color and the shape of tile E."
            arr = g["target"][r["overlay"]]["arr"]
            epos = {v: k for k, v in arr.items()}[etag]
            byg[r["pair"]].append(dict(stype=r["stype"], at_e=r["pred"] == r["vals"][epos],
                                       e_ok=r["vals"][epos] != r["target"]))
        res["H34k_IR_G"] = boot(byg, lambda G_: mean(x["at_e"] for g in G_ for x in g if x["stype"] == "s0" and x["e_ok"]) -
                                mean(x["at_e"] for g in G_ for x in g if x["stype"] == "sf" and x["e_ok"]), lvl)
        res["H34k"] = "ROLE POINTER" if res["H34k_IR_G"][1] > 0 else "NOT SHOWN"
        lines.append(f"== {M} arm G: H34k IR_G (s0 - sf) {f3(res['H34k_IR_G'])} -> {res['H34k']}")
    out[M] = res
print("\n".join(lines))
if not DRY:
    open("results/p23_addendum_report.txt", "w").write("\n".join(lines) + "\n")
    json.dump(out, open("results/p23_addendum.json", "w"), indent=1)
