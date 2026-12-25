"""Aid for the authors' own check of the headline numbers. It uses only the raw answers and plain counting and shares no
code with the scripts that made the paper. Read each block first: does it count what the paper claims? Then run it,
compare with the paper, and look at the printed rows by eye.
Usage (repository root): python3 paper/prl/scripts/hand_check.py [number of the check]"""
import json, random, sys

MODELS = {"InternVL": "internvl3.5-8b", "Qwen 7B": "qwen2.5-vl-7b", "Qwen 32B": "qwen2.5-vl-32b-4bit", "Gemma": "gemma3-27b-4bit"}
ONLY = sys.argv[1] if len(sys.argv) > 1 else None


def load(model, name): return [json.loads(line) for line in open(f"results/{MODELS.get(model, model)}/{name}.jsonl")]


def share(rows, condition): return sum(bool(condition(r)) for r in rows) / len(rows)


def show(rows, keys, n=5):
    for r in random.sample(rows, n): print("     ", {k: r.get(k) for k in keys})


def title(n, text): print(f"\n[{n}] {text}"); return True


def want(n): return ONLY in (None, str(n))


if want(1) and title(1, "Section 4.1: the stale share grows with the number of swaps (text). Paper: InternVL 0.43 to 0.92, Qwen 7B 0.41 to 0.87, Qwen 32B 0.21 to 0.49, Gemma 0.05 to 0.59"):
    for m in MODELS:
        rows = [r for r in load(m, "p1_labelled") if r["cond"] == "L_txt_labelled" and r["mode"] == "code"]
        print("  ", m, [round(share([r for r in rows if r["family"] == f], lambda r: r["pred"] == r["orig"]), 3) for f in ("minimal", "noncancel3", "noncancel5")], "(1, 3, 5 swaps)")
    show([r for r in rows if r["family"] == "noncancel3"], ("grid", "seq", "q", "orig", "target", "pred"))

if want(2) and title(2, "Table 1, row 1: three swaps minus three repaints (text). Paper: 0.76, 0.64, 0.50, 0.36"):
    for m in MODELS:
        rows = [r for r in load(m, "p8_paint") if r["cond"] == "L_txt_labelled"]
        swaps = share([r for r in rows if r["family"] == "noncancel3"], lambda r: r["pred"] == r["orig"])
        paint = share([r for r in rows if r["family"] == "paint3_other"], lambda r: r["pred"] == r["orig"])
        print("  ", m, round(swaps, 3), round(paint, 3), "difference", round(swaps - paint, 3))

if want(3) and title(3, "Table 2: stale share when the original entry of the queried cell is hidden (text). Paper: InternVL 0.80 to 0.02, Qwen 7B 0.82 to 0.07, Gemma 0.48 to 0.00"):
    for m in ("InternVL", "Qwen 7B", "Gemma"):
        rows = [r for r in load(m, "p3c_knockout") if r["cond"] == "L_txt_labelled" and r["family"] == "noncancel3"]
        nothing = [r for r in rows if r["cell"] == "none"]
        hidden = [r for r in rows if r["cell"] == "source" and r["route"] == "readout" and r["layer"] == 0]   # "source": the queried cell
        print("  ", m, round(share(nothing, lambda r: r["pred"] == r["orig"]), 3), "to", round(share(hidden, lambda r: r["pred"] == r["orig"]), 3))

if want(4) and title(4, "Section 4.3: address effect in text (Table 1). Paper: 0.13, 0.25, 0.64, 0.78. The paper leaves out items where two predictions coincide; this count keeps them, so expect differences of up to 0.02"):
    for m, layer in (("InternVL", 22), ("Qwen 7B", 22), ("Qwen 32B", 51), ("Gemma", 37)):
        rows = list({r["id"]: r for r in load(m, "p12_address")}.values())
        rows = [r for r in rows if r["cond"] == "L_txt_labelled" and r["mode"] == "code" and r["family"] == "minimal"]
        before = {(r["grid"], r["q"], r["src"]): r["pred"] for r in rows if r["stype"] == "none"}
        z = [r for r in rows if r["stype"] == "diff" and r["layer"] == layer]
        print("  ", m, "layer", layer, "items", len(z), "| answers with the target's own color at the source's cell, after minus before:",
              round(share(z, lambda r: r["pred"] == r["address"]) - share(z, lambda r: before[r["grid"], r["q"], r["src"]] == r["address"]), 3))
    show(z, ("grid", "q", "s_pred", "address", "content", "pred"))

if want(5) and title(5, "Section 4.4: tags moved, answers at the position / at the tag of the source. Paper: 0.46/0.05, 0.48/0.08, 0.39/0.09, Gemma 0.18/0.12"):
    for m in MODELS:
        rows = [r for r in load(m, "p23g_routes_conf") if r["overlay"] == "permuted" and r["stype"] == "s0" and r["layer"] == r["lstar"]]
        rows = [r for r in rows if r["own_pos"] not in (r["src_pos"], r["name_pos"])]
        print("  ", m, len(rows), round(share(rows, lambda r: r["pred"] == r["vals"][r["src_pos"]]), 3), round(share(rows, lambda r: r["pred"] == r["vals"][r["name_pos"]]), 3))
    show(rows, ("pair", "src_pos", "name_pos", "own_pos", "vals", "pred"), 3)

if want(6) and title(6, "Section 4.4: new layouts, answers at the tagged object, copying minus control source. Paper: -0.04, -0.01, -0.06, 0.01"):
    pairs = {p["pair"]: p for p in json.load(open("data/clevr/p25_pairs.json"))["pairs"]}
    for m in MODELS:
        rows = [r for r in load(m, "p25_routes_conf") if r.get("cond") == "incongruent"]; s = {}
        for source in ("s0", "sf"):
            hit = 0; z = [r for r in rows if r["stype"] == source]
            for r in z:
                scene = pairs[r["pair"]]["members"][1 if r["dir"] == "01" else 0]
                hit += r["pred"] == scene["objects"][scene["roles"]["b"]]["color"]
            s[source] = hit / len(z)
        print("  ", m, round(s["s0"], 3), round(s["sf"], 3), "difference", round(s["s0"] - s["sf"], 3))

if want(7) and title(7, "Section 4.5: over-updates in text, partner's value for the feature that did not move. Paper: 0.50, 0.53, 0.40, 0.58"):
    for m in MODELS:
        rows = [r for r in load(m, "esc_feature_conf") if r["cond"] == "L" and r["depth"] == "n1"]
        rows = [r for r in rows if (r["op"], r["feat"]) in (("col", "shape"), ("shp", "color"))]
        print("  ", m, len(rows), round(share(rows, lambda r: r["pred"] == r["partner"]), 3))
    show(rows, ("grid", "op", "feat", "net", "q", "orig", "partner", "pred"))

if want(8) and title(8, "Section 4.6: both features correct with one tile code / two fields / two questions (text). Paper: 0.25/0.84/0.59, 0.08/0.65/0.22, 0.07/0.87/0.89"):
    for m in ("InternVL", "Qwen 7B", "Gemma"):
        items = {}
        for r in load(m, "p22_conf"):
            if r["cond"] == "L" and r["seq"] in ("S2cs", "S2sc"): items.setdefault((r["grid"], r["t"], r["seq"]), {})[r["iface"]] = r
        items = list(items.values())
        code = share(items, lambda x: x["J9"]["pred"] == x["J9"]["target"])
        two = sum((x[k]["pred1"] == x[k]["target1"]) and (x[k]["pred2"] == x[k]["target2"]) for x in items for k in ("TFcs", "TFsc")) / (2 * len(items))
        questions = share(items, lambda x: x["C"]["pred"] == x["C"]["target"] and x["S"]["pred"] == x["S"]["target"])
        print("  ", m, len(items), round(code, 3), round(two, 3), round(questions, 3))

if want(9) and title(9, "Section 5: pilot with LVR-7B. Paper: stale 0.66 to 0.38, accuracy 0.05 to 0.09, unchanged grids 0.94 to 0.79"):
    rows = load("lvr-7b", "esc_lvr_controls_pilot")
    for arm in ("none", "own"):
        a = [r for r in rows if r["arm"] == arm]; swaps = [r for r in a if r["family"] != "readback"]; unchanged = [r for r in a if r["family"] == "readback"]
        print("  ", arm, round(share(swaps, lambda r: r["pred"] == r["orig"]), 3), round(share(swaps, lambda r: r["pred"] == r["target"]), 3), round(share(unchanged, lambda r: r["pred"] == r["target"]), 3))
