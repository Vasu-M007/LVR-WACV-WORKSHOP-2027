"""Registered analysis for P15 (PREREG Amendment 27): feature-blind updates. Reads the confirmatory result files
(results/<model>/esc_*_conf.jsonl), computes H27a-H27i per model with grid/set-clustered bootstrap (4000 resamples,
95% intervals), applies the measurability rule and the "general" / kill rules, and writes results/p15_report.txt and
results/p15_registered.json.  Usage: PYTHONPATH=$PWD .venv/bin/python analysis/p15_analysis.py"""
import json
import os
import tempfile, os, random
import numpy as np

MODELS = ["internvl3.5-8b", "qwen2.5-vl-7b", "gemma3-27b-4bit", "qwen2.5-vl-32b-4bit"]
B = 4000
TAG = os.environ.get("P15_TAG", "conf")   # "pilot" only to test the code on practice data
OUT = []


def log(x=""):
    print(x); OUT.append(x)


def load(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def stat(rows, cluster, terms, seed=0):
    """Bootstrap of sum_i c_i * mean(num_i | den_i) over clusters. terms: [(coef, num, den)]. Returns (obs, lo, hi)."""
    cl = sorted({cluster(r) for r in rows}); ix = {c: i for i, c in enumerate(cl)}
    if not cl:
        return None
    S = np.zeros((2 * len(terms), len(cl)))
    for r in rows:
        i = ix[cluster(r)]
        for t, (_, num, den) in enumerate(terms):
            if den(r):
                S[2 * t, i] += num(r); S[2 * t + 1, i] += 1
    if any(S[2 * t + 1].sum() == 0 for t in range(len(terms))):
        return None
    w = np.random.default_rng(seed).multinomial(len(cl), [1 / len(cl)] * len(cl), size=B)
    W = np.vstack([np.ones(len(cl)), w]) @ S.T
    v = sum(c * W[:, 2 * t] / np.maximum(W[:, 2 * t + 1], 1e-9) for t, (c, _, _) in enumerate(terms))
    lo, hi = np.percentile(v[1:], [2.5, 97.5])
    return float(v[0]), float(lo), float(hi)


def people_present(s):
    from experiments.escape.people_swap import NAMES, HATS, PETS
    g = random.Random(f"people-{s}"); g.sample(NAMES, 4)
    return {"hat": set(g.sample(HATS, 4)), "pet": set(g.sample(PETS, 4))}


def boxes_present(s):
    from experiments.escape.boxes_swap import COLS, KINDS
    g = random.Random(f"boxes-{s}")
    return {"color": set(g.sample(COLS, 4)), "kind": set(g.sample(KINDS, 4))}


def bystander(r, task):
    if task in ("grid", "photo"):
        return float(r["pred"] not in (r["orig"], r["partner"], r["target"])) / 7
    pres = (people_present if task == "people" else boxes_present)(r["set"])[r["feat"]]
    by = pres - {r["orig"], r["partner"], r["target"]}
    return float(r["pred"] in by) / max(len(by), 1)


fmt = lambda t: "n/a" if t is None else f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
rate = lambda t: "n/a" if t is None else f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
REG = {}


def leak_tests(rows, task, opa, cluster, label, model):
    """Measurability, H27a, H27b for one model x task x format (one operation)."""
    unt = lambda r: r["op"] in opa and not r["changed"]
    chg = lambda r: r["op"] in opa and r["changed"]
    rb = [r for r in rows if r.get("depth") == "readback" or r.get("op") in ("readback", "none")]
    R = [r for r in rows if r.get("depth", "n1") == "n1" and r["op"] not in ("readback", "none")]
    readback = stat(rb, cluster, [(1, lambda r: r["correct"], lambda r: True)]) if rb else None
    moved = stat(R, cluster, [(1, lambda r: r["correct"], chg)])
    leak = stat(R, cluster, [(1, lambda r: r["leak"], unt)])
    a = stat(R, cluster, [(1, lambda r: r["leak"], unt), (-1, lambda r: bystander(r, task), unt)])
    b = stat(R, cluster, [(1, lambda r: r["leak"], unt), (-0.5, lambda r: r["correct"], chg)])
    meas = (readback is None or readback[0] >= 0.80) and moved is not None and moved[0] >= 0.25
    res = dict(readback=readback, moved=moved, leak=leak, H_a=a, H_b=b, measurable=meas,
               a_pass=bool(a and a[1] > 0), b_pass=bool(b and b[1] > 0))
    log(f"  {label}: readback {rate(readback)} | moved {rate(moved)} | leak {rate(leak)} | measurable {meas}")
    log(f"      H27a leak-bystander {fmt(a)} {'PASS' if res['a_pass'] else 'fail'} | H27b leak-0.5*moved {fmt(b)} {'PASS' if res['b_pass'] else 'fail'}")
    REG.setdefault(model, {})[label] = res
    return res


for m in MODELS:
    log(f"===== {m}")
    g = lambda r: r["grid"]
    fs = load(f"results/{m}/esc_feature_{TAG}.jsonl")
    for cond in ("L", "A"):
        leak_tests([r for r in fs if r["cond"] == cond], "grid", ("col", "shp"), g, f"grid {cond}", m)
    # three operations (descriptive)
    for cond in ("L", "A"):
        R = [r for r in fs if r["cond"] == cond and r["depth"] == "n3"]
        if R:
            log(f"  grid {cond} three operations: leak {rate(stat(R, g, [(1, lambda r: r['leak'], lambda r: r['op'] in ('col', 'shp') and not r['changed'])]))}"
                f" | moved {rate(stat(R, g, [(1, lambda r: r['correct'], lambda r: r['op'] in ('col', 'shp') and r['changed'])]))}")
    fw = load(f"results/{m}/esc_feature_word_{TAG}.jsonl")
    if fw:
        leak_tests(fw, "grid", ("col", "shp"), g, "grid word answers L (secondary)", m)
    ctl = load(f"results/{m}/esc_featctl_{TAG}.jsonl")
    K = [r for r in ctl if r["part"] == "ko"]
    if K:
        c = stat(K, g, [(1, lambda r: r["leak"], lambda r: r["arm"] == "ko_control" and not r["changed"]),
                        (-1, lambda r: r["leak"], lambda r: r["arm"] == "ko_partner" and not r["changed"])])
        pc = stat(K, g, [(1, lambda r: r["correct"], lambda r: r["arm"] == "ko_control" and r["changed"]),
                         (-1, lambda r: r["correct"], lambda r: r["arm"] == "ko_partner" and r["changed"])])
        ok = bool(c and pc and c[1] > 0 and pc[1] > 0)
        log(f"  H27c leak(control) - leak(partner) {fmt(c)}; positive control {fmt(pc)} -> {'PASS' if ok else 'fail'}")
        REG[m]["H27c"] = dict(est=c, pos=pc, passed=ok)
    P = [r for r in ctl if r["part"] == "probe" and r["cond"] == "L"]
    if P:
        d = stat(P, g, [(1, lambda r: r["correct"], lambda r: not r["changed"])])
        ok = bool(d and d[1] > 0.5 and REG[m].get("grid L", {}).get("a_pass"))
        log(f"  H27d probe 'untouched changed?' -> no: {rate(d)} (with H27a in text: {REG[m].get('grid L', {}).get('a_pass')}) -> {'PASS' if ok else 'fail'}")
        REG[m]["H27d"] = dict(est=d, passed=ok)
    nov = load(f"results/{m}/esc_featnovel_{TAG}.jsonl")
    if nov:
        e = stat(nov, g, [(1, lambda r: r["correct"], lambda r: r["op"].endswith("novel") and not r["changed"]),
                          (-1, lambda r: r["correct"], lambda r: r["op"].endswith("exist") and not r["changed"])])
        ok = bool(e and e[1] > 0)
        log(f"  H27e untouched accuracy, novel - existing value {fmt(e)} -> {'PASS' if ok else 'fail'}")
        REG[m]["H27e"] = dict(est=e, passed=ok)
    cj = load(f"results/{m}/esc_featconj_{TAG}.jsonl")
    if cj:
        F = [r for r in cj if r["op"] in ("col", "shp")]
        f_ = stat(F, g, [(1, lambda r: r["pred"] in ("orig", "partner"), lambda r: True), (-1, lambda r: r["correct"], lambda r: True)])
        ctl_obj = stat([r for r in cj if r["op"] == "obj"], g, [(1, lambda r: r["pred"] == "partner", lambda r: True)])
        ok = bool(f_ and f_[1] > 0 and ctl_obj and ctl_obj[1] > 0.25)
        log(f"  H27f existing tile - correct new combination {fmt(f_)}; whole-tile control partner {rate(ctl_obj)} -> {'PASS' if ok else 'fail'}")
        REG[m]["H27f"] = dict(est=f_, control=ctl_obj, passed=ok)
    men = load(f"results/{m}/esc_featmention_{TAG}.jsonl")
    if men:
        mr = stat(men, g, [(1, lambda r: r["leak"], lambda r: True)])
        log(f"  mention-only partner rate (kill rule) {rate(mr)}")
        REG[m]["mention"] = mr
    bx = load(f"results/{m}/esc_boxes_{TAG}.jsonl")
    if bx:
        leak_tests(bx, "boxes", ("col", "knd"), lambda r: r["set"], "boxes", m)
    pp = load(f"results/{m}/esc_people_{TAG}.jsonl")
    if pp:
        R = [r for r in pp if r["depth"] == "n1"]
        unt = lambda r: r["op"] in ("hat", "pet") and not r["changed"]
        i_ = stat(R, lambda r: r["set"], [(1, lambda r: r["leak"], unt), (-1, lambda r: bystander(r, "people"), unt)])
        ok = bool(i_ and i_[2] < 0.10)
        log(f"  H27i people (possessions) leak-bystander {fmt(i_)} (upper bound < 0.10) -> {'PASS' if ok else 'fail'}")
        REG[m]["H27i"] = dict(est=i_, passed=ok)
    pf = load(f"results/{m}/esc_photoframe_{TAG}.jsonl")
    for cond in ("L", "A"):
        R = [dict(r, depth="readback" if r["op"] == "readback" else "n1") for r in pf if r["cond"] == cond]
        if R:
            leak_tests(R, "photo", ("frm", "pho"), g, f"photo {cond}", m)

log("\n===== registered rules")
def general(key, field="a_pass"):
    meas = [m for m in MODELS if REG.get(m, {}).get(key, {}).get("measurable")]
    passed = [m for m in meas if REG[m][key][field]]
    return meas, passed, len(meas) >= 3 and len(passed) == len(meas)
for key in ("grid L", "boxes", "photo L"):
    for fld, name in (("a_pass", "H27a"), ("b_pass", "H27b")):
        meas, passed, gen = general(key, fld)
        log(f"  {name} {key}: measurable {meas}; pass {passed}; general: {gen}")
for key in ("grid A", "photo A"):
    for fld, name in (("a_pass", "H27a"), ("b_pass", "H27b")):
        meas = [m for m in MODELS if REG.get(m, {}).get(key, {}).get("measurable")]
        passed = [m for m in meas if REG[m][key][fld]]
        log(f"  {name} {key} (image claim needs >= 2 measurable, all passing): measurable {meas}; pass {passed}; "
            f"holds: {len(meas) >= 2 and len(passed) == len(meas)}")
for h in ("H27c", "H27d", "H27e", "H27f", "H27i"):
    ran = [m for m in MODELS if h in REG.get(m, {})]
    passed = [m for m in ran if REG[m][h]["passed"]]
    log(f"  {h}: run in {ran}; pass {passed}; general: {len(ran) >= 3 and len(passed) == len(ran)}")
kill_mention = [m for m in MODELS if REG.get(m, {}).get("mention") and REG[m].get("grid L", {}).get("leak")
                and REG[m]["mention"][0] > 0.5 * REG[m]["grid L"]["leak"][0]]
kill_word = [m for m in MODELS if REG.get(m, {}).get("grid word answers L (secondary)") and not REG[m]["grid word answers L (secondary)"]["a_pass"]]
log(f"  kill rule, mention-only > 0.5 x leak: {kill_mention} (C16 dropped if >= 2)")
log(f"  narrow rule, no leak with word answers: {kill_word} (narrowed if >= 2)")
open("results/p15_report.txt" if TAG == "conf" else os.path.join(tempfile.gettempdir(), f"p15_report_{TAG}.txt"), "w").write("\n".join(OUT) + "\n")
json.dump(REG, open("results/p15_registered.json" if TAG == "conf" else os.path.join(tempfile.gettempdir(), f"p15_registered_{TAG}.json"), "w"), indent=1)
