"""Independent re-computation of every number cited in REVIEW3_DEEP.md / AUDIT.md / PROGRESS.md (confirmatory and
deep-check claims) directly from the raw result files. Prints PASS / FAIL per claim; writes results/verify_claims.txt.
Tolerance: 0.0015 on point estimates and CI bounds (same bootstrap seed, so values should reproduce exactly)."""
import io
import json
import random

import numpy as np
import pandas as pd

from gridsim.stats import Boot
from gridsim.items import grid_colours

TOL = 0.0015
P = ["minimal", "noncancel3"]
out, n_pass, n_fail = io.StringIO(), 0, 0


def check(name, got, want, tol=TOL):
    global n_pass, n_fail
    got, want = np.atleast_1d(np.asarray(got, float)), np.atleast_1d(np.asarray(want, float))
    ok = bool(np.all(np.abs(got - want) <= tol))
    n_pass, n_fail = n_pass + ok, n_fail + (not ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name:62s} got {np.round(got, 3).tolist()}  doc {want.tolist()}", file=out)


def est_ci(v):
    lo, hi = np.percentile(v[1:], [2.5, 97.5])
    return [v[0], lo, hi]


def load(m):
    d = pd.read_json(f"results/{m}/swap_confirm.jsonl", lines=True)
    d["correct"], d["capture"] = d.correct.astype(bool), d.capture.astype(bool)
    return d


D = {m: load(m) for m in ("qwen2.5-vl-32b-4bit", "qwen2.5-vl-7b", "internvl3.5-8b")}
B = {(m, mode): Boot(d[d["mode"] == mode]) for m, d in D.items() for mode in ("colour", "code")}
gap = lambda m, mode, f: B[(m, mode)].rate("A_img_grid", f) - B[(m, mode)].rate("B_txt_rows", f)
diff = lambda m, mode, c1, c2, f=P: B[(m, mode)].rate(c1, f) - B[(m, mode)].rate(c2, f)
caperr = lambda m, mode, c: B[(m, mode)].rate(c, P, "cap_err", "err")

print("== Confirmatory pre-registered contrasts ==", file=out)
m = "qwen2.5-vl-32b-4bit"
check("32B H1 A-B pooled", est_ci(gap(m, "colour", P)), [0.044, 0.016, 0.072])
check("32B H2a A-H", est_ci(diff(m, "colour", "A_img_grid", "H_txt_ascii")), [0.032, 0.002, 0.060])
check("32B H2b A-E", est_ci(diff(m, "colour", "A_img_grid", "E_txt_padded")), [0.043, 0.013, 0.073])
check("32B H3 G-B (estimate)", diff(m, "colour", "G_pix_rows", "B_txt_rows")[0], 0.012)
check("32B H4 cap|err B-A", est_ci(caperr(m, "colour", "B_txt_rows") - caperr(m, "colour", "A_img_grid")), [0.049, 0.005, 0.090])
check("32B H5 nc3-minimal", est_ci(gap(m, "colour", ["noncancel3"]) - gap(m, "colour", ["minimal"])), [0.045, -0.007, 0.097])
check("32B H5 nc5-minimal (estimate)", (gap(m, "colour", ["noncancel5"]) - gap(m, "colour", ["minimal"]))[0], 0.012)
check("32B H6 noop3-minimal", est_ci(gap(m, "colour", ["noop3"]) - gap(m, "colour", ["minimal"])), [0.205, 0.167, 0.245])
check("32B H9a code A-B", est_ci(gap(m, "code", P)), [0.212, 0.186, 0.238])
check("32B H9b code cap|err B-A", est_ci(caperr(m, "code", "B_txt_rows") - caperr(m, "code", "A_img_grid")), [0.103, 0.058, 0.148])
m = "qwen2.5-vl-7b"
check("7B H1", est_ci(gap(m, "colour", P)), [0.137, 0.110, 0.163])
check("7B H2a / H2b / H3 (estimates)", [diff(m, "colour", "A_img_grid", "H_txt_ascii")[0], diff(m, "colour", "A_img_grid", "E_txt_padded")[0],
                                         diff(m, "colour", "G_pix_rows", "B_txt_rows")[0]], [0.157, 0.123, 0.063])
check("7B H5 / H6 (estimates)", [(gap(m, "colour", ["noncancel3"]) - gap(m, "colour", ["minimal"]))[0],
                                 (gap(m, "colour", ["noop3"]) - gap(m, "colour", ["minimal"]))[0]], [-0.237, -0.202])
check("7B H9a code A-B (estimate)", gap(m, "code", P)[0], 0.047)
m = "internvl3.5-8b"
check("InternVL H1", est_ci(gap(m, "colour", P)), [0.006, -0.018, 0.030])
check("InternVL H4 (estimate)", (caperr(m, "colour", "B_txt_rows") - caperr(m, "colour", "A_img_grid"))[0], -0.063)
check("InternVL H5 nc3 / nc5 (estimates)", [(gap(m, "colour", ["noncancel3"]) - gap(m, "colour", ["minimal"]))[0],
                                            (gap(m, "colour", ["noncancel5"]) - gap(m, "colour", ["minimal"]))[0]], [0.045, 0.052])
check("InternVL H6 (estimate)", (gap(m, "colour", ["noop3"]) - gap(m, "colour", ["minimal"]))[0], 0.037)
check("InternVL H9a code A-B", est_ci(gap(m, "code", P)), [0.157, 0.132, 0.184])
check("InternVL H9b (estimate)", (caperr(m, "code", "B_txt_rows") - caperr(m, "code", "A_img_grid"))[0], 0.005)

print("\n== Accuracies cited in the text ==", file=out)
acc = lambda m, mode, c, f: D[m][(D[m]["mode"] == mode) & (D[m].cond == c) & (D[m].family == f)].correct.mean()
m = "qwen2.5-vl-32b-4bit"
check("32B colour minimal A / B", [acc(m, "colour", "A_img_grid", "minimal"), acc(m, "colour", "B_txt_rows", "minimal")], [0.832, 0.810])
check("32B colour noncancel3 A / B", [acc(m, "colour", "A_img_grid", "noncancel3"), acc(m, "colour", "B_txt_rows", "noncancel3")], [0.333, 0.267])
check("32B colour noncancel5 A / B", [acc(m, "colour", "A_img_grid", "noncancel5"), acc(m, "colour", "B_txt_rows", "noncancel5")], [0.217, 0.183])
check("32B code minimal A / B", [acc(m, "code", "A_img_grid", "minimal"), acc(m, "code", "B_txt_rows", "minimal")], [0.635, 0.298])
check("32B code readback A / B", [acc(m, "code", "A_img_grid", "readback"), acc(m, "code", "B_txt_rows", "readback")], [0.998, 0.935])
sf = lambda m, c: acc(m, "code", c, "readback") * acc(m, "colour", c, "minimal") - acc(m, "code", c, "minimal")
check("composition shortfall 32B text / image", [sf(m, "B_txt_rows"), sf(m, "A_img_grid")], [0.459, 0.195], 0.002)
check("composition shortfall InternVL text / image", [sf("internvl3.5-8b", "B_txt_rows"), sf("internvl3.5-8b", "A_img_grid")], [0.118, -0.076], 0.002)
check("InternVL colour minimal A / B", [acc("internvl3.5-8b", "colour", "A_img_grid", "minimal"), acc("internvl3.5-8b", "colour", "B_txt_rows", "minimal")], [0.363, 0.380])

print("\n== Codebook confound control ==", file=out)
check("32B code A-G / G-B (estimates)", [diff("qwen2.5-vl-32b-4bit", "code", "A_img_grid", "G_pix_rows")[0],
                                         diff("qwen2.5-vl-32b-4bit", "code", "G_pix_rows", "B_txt_rows")[0]], [0.156, 0.056])
check("InternVL code A-G / G-B (estimates)", [diff("internvl3.5-8b", "code", "A_img_grid", "G_pix_rows")[0],
                                              diff("internvl3.5-8b", "code", "G_pix_rows", "B_txt_rows")[0]], [0.042, 0.114])

print("\n== Deep checks ==", file=out)
dc = open("results/deep_checks.txt").read()
for s in ("image > text in 58/59 grids", "image > text in 54/56 grids", "u=3: est +0.045, 5th pct +0.002",
          "u=3: est +0.045, 5th pct +0.003", "u=5: est +0.012, 5th pct -0.028", "image OR 4.09 [3.42, 4.90]",
          "image OR 2.53 [2.16, 2.97]", "mean gap +0.057", "mean gap +0.106", "mean gap +0.239", "mean gap +0.023"):
    ok = s in dc
    n_pass, n_fail = n_pass + ok, n_fail + (not ok)
    print(f"{'PASS' if ok else 'FAIL'}  deep_checks.txt contains '{s}'", file=out)
x = D["qwen2.5-vl-32b-4bit"]
x = x[(x["mode"] == "colour") & (x.family == "noop3") & x.cond.isin(["A_img_grid", "B_txt_rows"])].copy()
x["pos"] = [next(i for i, p in enumerate(s) if isinstance(p, list)) for s in x.seq]
t = x.pivot_table(index="cond", columns="pos", values="capture", aggfunc="mean")
check("32B noop3 capture text pos0 / pos2", [t.loc["B_txt_rows", 0], t.loc["B_txt_rows", 2]], [0.564, 0.314], 0.001)
check("32B noop3 capture image pos0 / pos2", [t.loc["A_img_grid", 0], t.loc["A_img_grid", 2]], [0.307, 0.123], 0.001)
y = D["qwen2.5-vl-32b-4bit"]
y = y[(y["mode"] == "code") & y.family.isin(["minimal", "filler3"]) & (y.cond == "B_txt_rows")]
cell = y.groupby("q").correct.mean()
check("32B code text by queried cell TL / ML / BL", [cell[0], cell[3], cell[6]], [0.62, 0.42, 0.39], 0.006)
check("32B code text other cells within [0.06, 0.28]", [cell[[1, 2, 4, 5, 7, 8]].min() >= 0.055, cell[[1, 2, 4, 5, 7, 8]].max() <= 0.285], [1, 1])

print("\n== H8, H7 ==", file=out)
h = pd.read_json("results/qwen2.5-vl-7b/h8_mask.jsonl", lines=True)
b = h[h.cond == "B_txt_rows"]
cap = lambda mk, l: b[(b["mask"] == mk) & (b.layer == l)].capture.mean()
check("H8 capture control-state @14 (estimate)", cap("control", 14) - cap("state", 14), 0.262, 0.002)
check("H8 text accuracy under state mask @14", b[(b["mask"] == "state") & (b.layer == 14)].correct.mean(), 0.149, 0.001)
check("H8 capture control-state @24 (estimate)", cap("control", 24) - cap("state", 24), 0.052, 0.002)
c = pd.read_json("results/qwen2.5-vl-32b-4bit/swap_cot_confirm.jsonl", lines=True)
check("H7 CoT accuracy A / B", [c[c.cond == "A_img_grid"].correct.mean(), c[c.cond == "B_txt_rows"].correct.mean()], [0.95, 1.00])
check("H7 all 80 CoT outputs parse", c.parsed.mean(), 1.0)

print("\n== Facts ==", file=out)
cfg = json.load(open(next(__import__("glob").iglob("hf_cache/hub/models--OpenGVLab--InternVL3_5-8B-HF/snapshots/*/config.json"))))
ok = cfg["text_config"]["model_type"] == "qwen3"
n_pass, n_fail = n_pass + ok, n_fail + (not ok)
print(f"{'PASS' if ok else 'FAIL'}  InternVL3.5-8B language model is Qwen3 (config: {cfg['text_config']['model_type']})", file=out)
passes = sum(json.loads(l)["passes"] for l in open("explog.jsonl") if json.loads(l)["exp"] == "swap_confirm"
             and json.loads(l)["args"].get("modes") == ["colour", "code"])
check("confirmatory passes, 3 models (colour+code)", passes, 93240, 0)
g = pd.read_json("results/gemma3-12b/swap_pilot.jsonl", lines=True)
g = g[(g["mode"] == "colour") & (g.family == "minimal")].groupby("cond").correct.mean()
check("Gemma-12B pilot 'Answer:' minimal A / B (< 0.40 competence)", [g["A_img_grid"], g["B_txt_rows"]], [0.290, 0.250])

print(f"\nTOTAL: {n_pass} PASS, {n_fail} FAIL", file=out)
open("results/verify_claims.txt", "w").write(out.getvalue())
print(out.getvalue())
