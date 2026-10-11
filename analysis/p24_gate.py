"""P24 development gate (development grids only). Prints ONLY validity and the controls RB (no operation) and M2 (two
cells named, nothing changes) of the two-field interface; never an exchange (X1c, X1s) or whole-swap outcome.
Gate: two-field RB and M2 joint >= 0.80 in labelled text; valid letters (mass >= 0.5) in >= 0.95 of rows per interface.
Usage: python analysis/p24_gate.py <model> [<exp>]"""
import json
import sys

model = sys.argv[1]
exp = sys.argv[2] if len(sys.argv) > 2 else "p24_dev"
R = [json.loads(l) for l in open(f"results/{model}/{exp}.jsonl")]
mean = lambda x: (lambda L: sum(L) / len(L) if L else float("nan"))(list(x))
print(f"== {model} ({exp}): {len(R)} rows")
for cond in ("L", "A"):
    ok = True
    for iface in ("C", "S", "J9", "TFcs", "TFsc"):
        rr = [r for r in R if r["cond"] == cond and r["iface"] == iface]
        v = mean((r["mass1"] >= 0.5 and r["mass2"] >= 0.5) if "mass1" in r else r["option_mass"] >= 0.5 for r in rr)
        ok &= v >= 0.95
        print(f"{cond} {iface:5s} valid {v:.3f}")
    for seq in ("RB", "M2"):
        j = mean(r["correct"] for r in R if r["cond"] == cond and r["iface"] in ("TFcs", "TFsc") and r["seq"] == seq)
        print(f"{cond} two-field joint, {seq}: {j:.3f}")
        ok &= j >= 0.80
    print(f"GATE {cond}: {'PASS' if ok else 'FAIL'}")
