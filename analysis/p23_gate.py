"""P23 development gate (development pairs only). Prints ONLY competence, render-validation and positive-control
numbers; it never computes a split-copy, over-update (x1u) or swapped-overlay patched outcome.
Gate (fixed before any P23 output, docs/upgrade/UPGRADE_DECISION.md):
  image readback >= 0.80 per feature (q, b, c pooled); whole copy S0 >= 0.50 per feature; valid answers (option mass
  >= 0.5) >= 0.95 of behaviour rows; swapped-overlay readback >= 0.80 per feature (tags b/c followed); identity: every
  self-patch reproduces the unpatched prediction and max |score change| <= 1e-3;
  positive control (colour, L*): b-share | s0 patched - b-share | sf patched >= 0.05.
Also prints the between-pair SD of the positive-control effect (for the sample-size projection).
Usage: python analysis/p23_gate.py <model> [<tag>]"""
import json
import random
import statistics
import sys

model = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else "dev"
B = [json.loads(l) for l in open(f"results/{model}/p23_behaviour_{tag}.jsonl")]
R = [json.loads(l) for l in open(f"results/{model}/p23_routes_{tag}.jsonl")]
R = [r for r in R if r.get("stype") != "marker"]


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


ok = True
print(f"== {model} ({tag}) ==")
for f in ("color", "shape"):
    rb = mean(r["correct"] for r in B if r["cond"] == "A" and r["seq"] in ("RB_q", "RB_b", "RB_c") and r["feat"] == f)
    rbs = mean(r["correct"] for r in B if r["cond"] == "A" and r["seq"] in ("RBs_q", "RBs_b", "RBs_c") and r["feat"] == f)
    rbn = mean(r["correct"] for r in B if r["cond"] == "N" and r["seq"] in ("RB_q", "RB_b", "RB_c") and r["feat"] == f)
    s0 = mean(r["correct"] for r in B if r["cond"] == "A" and r["seq"] == "S0" and r["feat"] == f)
    print(f"{f:6s} readback {rb:.3f}  swapped-overlay readback {rbs:.3f}  no-image readback {rbn:.3f}  S0 copy {s0:.3f}")
    ok &= rb >= 0.80 and rbs >= 0.80 and s0 >= 0.50
valid = mean(r["option_mass"] >= 0.5 for r in B if r["cond"] == "A")
print(f"valid (image behaviour rows) {valid:.3f}")
ok &= valid >= 0.95
S = [r for r in R if r["stype"] == "self"]
ident = all(r["same_as_none"] for r in S) and max(r["max_abs_score_diff"] for r in S) <= 1e-3
print(f"identity: {len(S)} self-patches, all same prediction {all(r['same_as_none'] for r in S)}, "
      f"max |score diff| {max(r['max_abs_score_diff'] for r in S):.2e}")
ok &= ident
lstar = R[0]["lstar"]
src_acc = {st: mean(r["correct"] for r in R if r["stype"] == f"source:{st}" and r["feat"] == "color") for st in ("s0", "sf")}
print(f"source runs (colour): s0 correct {src_acc['s0']:.3f}, sf correct {src_acc['sf']:.3f}")
by = {}
for r in R:
    if r.get("overlay") == "orig" and r["feat"] == "color" and r["stype"] in ("s0", "sf"):
        by.setdefault((r["layer"], r["pair"]), {}).setdefault(r["stype"], []).append(r["phys_b"])
for L in sorted({k[0] for k in by}):
    pairs = sorted(p for (l, p) in by if l == L)
    eff = [mean(by[(L, p)]["s0"]) - mean(by[(L, p)]["sf"]) for p in pairs]
    rng = random.Random(0)
    boots = sorted(mean(rng.choice(eff) for _ in eff) for _ in range(4000))
    lo, hi = boots[100], boots[3899]
    flag = " (L*)" if L == lstar else ""
    print(f"positive control, layer {L}{flag}: b-share s0 - sf = {mean(eff):+.3f} [{lo:+.3f}, {hi:+.3f}] "
          f"(95%, {len(pairs)} pairs); between-pair SD {statistics.pstdev(eff):.3f}")
    if L == lstar:
        ok &= mean(eff) >= 0.05
print("GATE", "PASS" if ok else "FAIL")
