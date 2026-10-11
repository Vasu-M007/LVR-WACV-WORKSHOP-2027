"""P23 arm G development gate (tagged grids; development grids only). Prints ONLY tag readback (both overlays), validity,
unpatched source accuracy, identity and the ALIGNED-overlay positive control; never a permuted-overlay patched outcome.
Gate (docs/upgrade/UPGRADE_DECISION.md): tag readback >= 0.80 per feature in each overlay; unpatched whole copy (s0
source) >= 0.50 per feature; valid >= 0.95; identity exact; aligned positive control (share at b, s0 - sf, L*) >= 0.05.
Usage: python analysis/p23g_gate.py <model> [<tag>]"""
import json
import random
import sys

model = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else "dev"
B = [json.loads(l) for l in open(f"results/{model}/p23g_behaviour_{tag}.jsonl")]
R = [json.loads(l) for l in open(f"results/{model}/p23g_routes_{tag}.jsonl")]
mean = lambda x: (lambda L: sum(L) / len(L) if L else float("nan"))(list(x))
ok = True
print(f"== {model} arm G ({tag})")
for f in ("color", "shape"):
    for ov in ("aligned", "permuted"):
        v = mean(r["correct"] for r in B if r["feat"] == f and r["overlay"] == ov)
        print(f"{f:6s} tag readback, {ov:8s} overlay {v:.3f}")
        ok &= v >= 0.80
valid = mean(r["option_mass"] >= 0.5 for r in B)
print(f"valid (readback rows) {valid:.3f}")
ok &= valid >= 0.95
src = {}
for r in R:
    if r["stype"] in ("s0", "sf") and r["overlay"] == "aligned" and r["layer"] == r["lstar"]:
        src.setdefault((r["stype"], r["feat"]), []).append(r["s_correct"])
for (st, f), v in sorted(src.items()):
    print(f"unpatched source {st} {f}: correct {mean(v):.3f}")
    if st == "s0":
        ok &= mean(v) >= 0.50
S = [r for r in R if r["stype"] == "self"]
ident = all(r["same_as_none"] for r in S) and max(r["max_abs_score_diff"] for r in S) <= 1e-3
print(f"identity: {len(S)} self-patches, exact {ident}")
ok &= ident
lstar = R[0]["lstar"]
for L in sorted({r["layer"] for r in R if r["stype"] == "s0" and r["overlay"] == "aligned"}):
    rows = [r for r in R if r["overlay"] == "aligned" and r["layer"] == L and r["stype"] in ("s0", "sf")]
    by = {}
    for r in rows:   # share of answers at the target's value in the b position (aligned: also the tile tagged b)
        by.setdefault(r["pair"], {}).setdefault(r["stype"], []).append(r["pred"] == r["vals"][r["roles"]["b"]])
    eff = [mean(v["s0"]) - mean(v["sf"]) for _, v in sorted(by.items())]
    rng = random.Random(0)
    bs = sorted(mean(rng.choice(eff) for _ in eff) for _ in range(4000))
    flag = " (L*)" if L == lstar else ""
    print(f"aligned positive control, layer {L}{flag}: share at b, s0 - sf = {mean(eff):+.3f} [{bs[100]:+.3f}, {bs[3899]:+.3f}] "
          f"({len(eff)} pairs)")
    if L == lstar:
        ok &= mean(eff) >= 0.05
print("GATE", "PASS" if ok else "FAIL")
