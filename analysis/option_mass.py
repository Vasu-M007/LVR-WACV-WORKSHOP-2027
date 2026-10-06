"""Answer validity: median probability mass on the answer options, per condition, in the studies reported in the paper.

A condition is (study file, model, format, answer type, task, queried feature), with interventions (knockouts, patches)
kept apart as their own conditions (one per route/key/layer/source type). Source rows of the interchange studies are
excluded (they are inputs, not outcomes). Written-reasoning runs and P3e/P3f files record no option mass.
Writes results/option_mass.json. Usage (repository root): PYTHONPATH=$PWD .venv/bin/python analysis/option_mass.py"""
import json
import os
import statistics
from collections import defaultdict

MODELS = ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit", "qwen2.5-vl-32b-4bit"]
FILES = ["p1_labelled", "p7_shapes", "p8_paint", "p9_query_first", "p9b_position", "p9c_anchor", "p10_behaviour",
         "p10_knockout", "p3c_knockout", "p3c_knockout_colour", "p11_split", "p12_address", "p13_behaviour",
         "p13_knockout", "p14_compose", "esc_feature_conf", "esc_feature_word_conf", "esc_featctl_conf",
         "esc_featmention_conf", "esc_featnovel_conf", "esc_featwording_conf", "esc_featconj_conf", "esc_boxes_conf",
         "esc_people_conf", "esc_photoframe_conf", "esc_p16_conf"]
INTERVENTION = ("stype", "route", "cell", "key", "keyset", "kind", "arm", "layer")


def patched(r):
    if r.get("part") == "ko":
        return True
    return any(r.get(k) not in (None, "none", "None", -1) for k in INTERVENTION if k != "layer") or \
        (r.get("layer") not in (None, -1) and r.get("stype") not in (None, "none"))


def answer_type(f, r):
    if f == "esc_feature_word_conf":
        return "word:" + r["feat"]          # colour words or shape words
    if r.get("mode") == "colour":
        return "word:color"
    return "code"


groups = defaultdict(list)
for m in MODELS:
    for f in FILES:
        p = f"results/{m}/{f}.jsonl"
        if not os.path.exists(p):
            continue
        for line in open(p):
            r = json.loads(line)
            if r.get("option_mass") is None or r.get("family") == "source" or str(r.get("stype", "")).startswith("source"):
                continue
            key = (f, m, str(r.get("cond")), answer_type(f, r), str(r.get("task") or r.get("part") or "-"),
                   "patched:" + "|".join(str(r.get(k)) for k in INTERVENTION) if patched(r) else "unpatched")
            groups[key].append(r["option_mass"])
rows = [dict(file=k[0], model=k[1], cond=k[2], answer=k[3], task=k[4], intervention=k[5], n=len(v),
             median=statistics.median(v)) for k, v in groups.items()]
un = [r for r in rows if r["intervention"] == "unpatched"]
pa = [r for r in rows if r["intervention"] != "unpatched"]
lo = lambda rs: min(rs, key=lambda r: r["median"]) if rs else None
code_un = [r for r in un if r["answer"] == "code"]
summary = dict(
    n_conditions=len(rows),
    unpatched_code_below_096=[r for r in code_un if r["median"] < 0.96],
    unpatched_code_min_excluding_those=min(r["median"] for r in code_un if r["median"] >= 0.96),
    unpatched_colour_words_min=lo([r for r in un if r["answer"] == "word:color"]),
    unpatched_shape_words=[r for r in un if r["answer"] == "word:shape"],
    patched_min=lo(pa),
    patched_share_below_096=sum(r["median"] < 0.96 for r in pa) / len(pa),
)
json.dump(dict(summary=summary, conditions=rows), open("results/option_mass.json", "w"), indent=1)
print(f"{len(rows)} conditions ({len(un)} without intervention)")
print("code answers, no intervention, median < 0.96:", [(r["file"], r["model"], r["cond"], r["task"], round(r["median"], 3)) for r in summary["unpatched_code_below_096"]])
c = summary["unpatched_colour_words_min"]
print(f"colour words, no intervention: lowest median {c['median']:.3f} ({c['file']}, {c['model']}, {c['cond']})")
print("shape words (P15):", [(r["model"], round(r["median"], 3)) for r in summary["unpatched_shape_words"]])
p = summary["patched_min"]
print(f"interventions: lowest median {p['median']:.3f} ({p['file']}, {p['model']}, {p['cond']}, {p['intervention']}); "
      f"share of intervention conditions below 0.96: {summary['patched_share_below_096']:.2f}")
