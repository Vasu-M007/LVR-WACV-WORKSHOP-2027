"""P25 validator: recomputes every target, code book and source answer from the pair metadata, independently of the
generator, and checks that every target group is complete and every identity patch exact. Exit status 1 on any error.
Usage: analysis/p25_validate.py <model> <split>"""
import json
import sys
from collections import defaultdict

PAIRS = "data/clevr/p25_pairs.json"


def main():
    model, split = sys.argv[1], sys.argv[2]
    P = {p["pair"]: p for p in json.load(open(PAIRS))["pairs"] if p["split"] == split}
    err = []
    G = defaultdict(dict)
    n = 0
    for l in open(f"results/{model}/p25_routes_{split}.jsonl"):
        r = json.loads(l)
        if r.get("stype") == "marker":
            continue
        n += 1
        G[(r["pair"], r["dir"])][r["stype"]] = r
    for (pid, d), g in G.items():
        p = P[pid]
        si, ti = (0, 1) if d == "01" else (1, 0)
        S, T = p["members"][si], p["members"][ti]
        col = lambda m, role: m["objects"][m["roles"][role]]["color"]
        if set(g) != {"none", "s0", "sf", "self"}:
            err.append(f"{pid}|{d}: incomplete {sorted(g)}")
            continue
        tbook = p["colour_books"][d]["target_color"]
        sbook = p["colour_books"][d]["source_color"]
        for st, r in g.items():
            if r["target"] != col(T, "q"):
                err.append(f"{pid}|{d}|{st}: target {r['target']} != {col(T, 'q')}")
            if r["opts"] != {l: c for c, l in tbook.items()}:
                err.append(f"{pid}|{d}|{st}: target code book differs")
            if r["pred"] not in tbook:
                err.append(f"{pid}|{d}|{st}: prediction {r['pred']} not a colour")
        for st, role in (("s0", "b"), ("sf", "q")):
            r = g[st]
            if r["s_target"] != col(S, role):
                err.append(f"{pid}|{d}|{st}: source target {r['s_target']} != {col(S, role)}")
            if r["s_letter"] != sbook[r["s_pred"]]:
                err.append(f"{pid}|{d}|{st}: source letter {r['s_letter']} != {sbook[r['s_pred']]}")
            dec = {l: c for c, l in tbook.items()}.get(r["s_letter"])
            if r["letter_val"] != dec:
                err.append(f"{pid}|{d}|{st}: letter value {r['letter_val']} != {dec}")
        s = g["self"]
        if not (s["pred"] == g["none"]["pred"] and s["max_abs_score_diff"] <= 1e-3):
            err.append(f"{pid}|{d}: identity patch not exact ({s['max_abs_score_diff']})")
    want = {(pid, d) for pid in P for d in ("01", "10")}
    if set(G) != want:
        err.append(f"groups: {len(G)} present, {len(want)} expected")
    beh = [json.loads(l) for l in open(f"results/{model}/p25_behaviour_{split}.jsonl")]
    by_scene = {m["image_index"]: m for p in P.values() for m in p["members"]}
    for r in beh:
        m = by_scene[r["scene"]]
        role = {"RB_q": "q", "RB_b": "b", "RB_d": "d", "RB_e": "e", "S0": "b", "W": "q"}[r["seq"]]
        if r["target"] != m["objects"][m["roles"][role]]["color"]:
            err.append(f"behaviour {r['id']}: target wrong")
    if len(beh) != 6 * 2 * len(P):
        err.append(f"behaviour rows {len(beh)} != {12 * len(P)}")
    print(f"{model} P25 {split}: {n} route rows, {len(G)} groups, {len(beh)} behaviour rows; {len(err)} errors")
    for e in err[:20]:
        print("  ", e)
    sys.exit(1 if err else 0)


if __name__ == "__main__":
    main()
