"""P22 development gate (development grids only). Prints ONLY validity and the control conditions (RB readback and E2
explicit combination) of the two-field interface; never a split-copy, S0/S1 or forced-arm outcome.
Gate (docs/upgrade/UPGRADE_DECISION.md §3): labelled-text two-field RB joint >= 0.80 and E2 joint >= 0.80; valid letters
(mass >= 0.5) in >= 0.95 of rows for every field and interface. The image arm is tested only if it passes the same gate.
Usage: python analysis/p22_gate.py <model> [<exp>]"""
import json
import sys

model = sys.argv[1]
exp = sys.argv[2] if len(sys.argv) > 2 else "p22_dev"
R = [json.loads(l) for l in open(f"results/{model}/{exp}.jsonl")]


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


print(f"== {model} ({exp}): {len(R)} rows")
res = {}
for cond in ("L", "A"):
    ok = True
    for iface in ("C", "S", "J9", "TFcs", "TFsc", "TXcs", "TXsc"):
        rr = [r for r in R if r["cond"] == cond and r["iface"] == iface]
        if "mass1" in rr[0]:
            v = mean(r["mass1"] >= 0.5 and r["mass2"] >= 0.5 for r in rr)
        else:
            v = mean(r["option_mass"] >= 0.5 for r in rr)
        ok &= v >= 0.95
        print(f"{cond} {iface:5s} valid {v:.3f} ({len(rr)} rows)")
    for seq in ("RB", "E2"):
        j = mean(r["correct"] for r in R if r["cond"] == cond and r["iface"] in ("TFcs", "TFsc") and r["seq"] == seq)
        print(f"{cond} two-field joint, {seq}: {j:.3f}")
        ok &= j >= 0.80
    res[cond] = ok
    print(f"GATE {cond}: {'PASS' if ok else 'FAIL'}")
