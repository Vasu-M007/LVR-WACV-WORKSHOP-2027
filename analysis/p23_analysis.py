"""P23 registered analysis (PREREG amendment 34): what does a question state carry to another image?
Arm C (CLEVR scene pairs, layouts differ) and arm G (tagged grids, same layout, tags aligned or deranged), P19's frozen
layers (L*), pair-cluster bootstrap (4000 resamples, seed 0). Primary models InternVL and Gemma (97.5%), 7B and 32B
secondary (95%). Colour questions are primary in arm C (address, content, letter, stale and other-source predictions are
five different colours by construction); arm G pools colour and shape (all nine values distinct per grid).

ARM C (results/<model>/p23_routes_<tag>.jsonl, overlay "orig" unless stated; unpatched = stype none):
  H34a address transfer (positive control): A0 = share at b | s0 - share at b | sf.  ADDRESS TRANSFERS if lower > 0
       and A0 >= 0.05; NO TRANSFER if the upper bound is < 0.10 (under a third of every model's P19 grid positive
       control, +0.31 to +0.51); else INCONCLUSIVE.
  H34b split-source address (P19's E on colour; D_c, D_l on the collision-free cohort): measured only where H34a is
       ADDRESS TRANSFERS; verdicts as P19 (FEATURE-SPECIFIC ADDRESS / MIXED / INCONCLUSIVE).
  H34c value carried: Ct = share at the source's answer | sf patch - share at the same value | unpatched target.
       CONTENT CARRIED if lower > 0.
  H34d control damage: Dmg = accuracy | unpatched - accuracy | sf patch (sf asks the same question about an unmoved
       object in another scene). A reference resolved in the target predicts Dmg = 0. DAMAGE if lower > 0.
  H34e location (secondary, 95%): LOC = share at the colour of the target object nearest the source's addressed object
       (q for sf, b for s0; CLEVR pixel coordinates) - mean share over the other colours present in the target scene,
       under the sf and s0 patches pooled, on rows where that colour differs from the target's correct value, the
       addressed role's colour, the source's answer and the letter's value. LOCATION-FOLLOWING if lower > 0.
  Reported: per-feature and per-layer profiles; x1u over-update route; swapped-tag overlay (tag-following).
ARM G (results/<model>/p23g_routes_<tag>.jsonl):
  Gate (aligned overlay): share at b | s0 - share at b | sf >= 0.05 at L* (as P19's positive control).
  H34f POSITION OR NAME (primary for arm G): deranged overlay, s0 source:
       PN = [share at the source's addressed position - share at the tile carrying the addressed tag] patched
          - [the same] unpatched.
       POSITION if lower > 0; NAME if upper < 0; else MIXED (both bounds reported).
  H34g (secondary, 95%) the control source in the deranged overlay: Dmg_G = accuracy unpatched - accuracy | sf, and
       the same PN with sf (position: answers move to the source's q position; name: nothing changes).
  Reported: the aligned overlay (P19 with tags: E for s2 sources), s2 sources' PN, per-feature splits.
BEHAVIOUR (arm C, p23_behaviour): H34h identifiable intrusion, colour asked after the shapes of q and b are swapped:
  I = [P(b's colour) - P(c's colour)] | X1u - [same] | M1 (mention only).  INTRUSION if lower > 0; NONE if inside
  [-0.05, +0.05]. Split following (P21 H32a replication): P(stated source) - P(other source), colour and shape.
Measurability per model: colour readback >= 0.80 on confirmation scenes (arm C); tag readback >= 0.80 (arm G).
Usage: python analysis/p23_analysis.py <tag> [models...] [--dry]"""
import json
import math
import random
import sys
from collections import defaultdict

args = [x for x in sys.argv[1:] if not x.startswith("--")]
DRY = "--dry" in sys.argv
TAG = args[0]
MODELS = args[1:] or ["internvl3.5-8b", "gemma3-27b-4bit", "qwen2.5-vl-7b", "qwen2.5-vl-32b-4bit"]
PRIMARY = {"internvl3.5-8b", "gemma3-27b-4bit"}
NB = 4000
PAIRS = {p["pair"]: p for p in json.load(open("data/clevr/p23_pairs.json"))["pairs"]}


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


def flat(G):
    return [r for g in G for r in g]


def nearest_colour(member, xy):
    best = min(range(len(member["objects"])), key=lambda i: math.dist(member["objects"][i]["pixel_coords"][:2], xy))
    return member["objects"][best]["color"]


out, lines = {}, []
for M in MODELS:
    lvl = 0.975 if M in PRIMARY else 0.95
    res = {"level": lvl}
    # ------------------------------------------------------------------ arm C
    try:
        R = [json.loads(l) for l in open(f"results/{M}/p23_routes_{TAG}.jsonl")]
    except FileNotFoundError:
        R = []
    if R:
        R = [r for r in R if r.get("stype") != "marker"]
        L = R[0]["lstar"]
        none = {(r["pair"], r["dir"], r["feat"], r["overlay"]): r for r in R if r["stype"] == "none"}
        by = defaultdict(list)
        for r in R:
            if r["stype"] in ("s2cs", "s2sc", "s0", "sf", "x1u") and r.get("overlay") in ("orig", "swap") and r["layer"] == L:
                r = dict(r, unp=none[(r["pair"], r["dir"], r["feat"], r["overlay"])])
                by[r["pair"]].append(r)
        col = lambda G, st, ov="orig": [r for r in flat(G) if r["feat"] == "color" and r["stype"] == st and r["overlay"] == ov]
        res["C_A0"] = boot(by, lambda G: mean(r["phys_b"] for r in col(G, "s0")) - mean(r["phys_b"] for r in col(G, "sf")), lvl)
        a0 = res["C_A0"]
        res["H34a"] = ("ADDRESS TRANSFERS" if a0[1] > 0 and a0[0] >= 0.05 else
                       "NO TRANSFER" if a0[2] < 0.10 else "INCONCLUSIVE")

        def E(G):
            s2 = [r for r in flat(G) if r["feat"] == "color" and r["stype"] in ("s2cs", "s2sc") and r["overlay"] == "orig"]
            sf = col(G, "sf")
            return (mean(r["phys_b"] for r in s2) - mean(r["phys_c"] for r in s2)) - \
                   (mean(r["phys_b"] for r in sf) - mean(r["phys_c"] for r in sf))
        res["C_E_colour"] = boot(by, E, lvl)

        def Dx(alt):
            def f(G):
                s2 = [r for r in flat(G) if r["feat"] == "color" and r["stype"] in ("s2cs", "s2sc") and r["overlay"] == "orig"
                      and r["s_pred"] not in (r["tvals"]["b"], r["tvals"]["c"])]
                sf = [r for r in col(G, "sf") if r["s_pred"] not in (r["tvals"]["b"], r["tvals"]["c"])]
                return mean(r["phys_b"] - r[alt] for r in s2) - mean(r["phys_b"] - r[alt] for r in sf)
            return f
        res["C_Dc"], res["C_Dl"] = boot(by, Dx("at_content"), lvl), boot(by, Dx("at_letter"), lvl)
        if res["H34a"] != "ADDRESS TRANSFERS":
            res["H34b"] = "NOT MEASURABLE"
        else:
            e, dc, dl = res["C_E_colour"], res["C_Dc"], res["C_Dl"]
            res["H34b"] = ("FEATURE-SPECIFIC ADDRESS" if e[1] > 0 and dc[1] > 0 and dl[1] > 0 else
                           "MIXED ROUTING" if e[1] > 0 else "INCONCLUSIVE")
        res["C_content_sf"] = boot(by, lambda G: mean(r["at_content"] for r in col(G, "sf")) -
                                   mean(r["unp"]["pred"] == r["s_pred"] for r in col(G, "sf")), lvl)
        res["H34c"] = "CONTENT CARRIED" if res["C_content_sf"][1] > 0 else "NOT SHOWN"
        res["C_damage_sf"] = boot(by, lambda G: mean(r["unp"]["correct"] for r in col(G, "sf")) -
                                  mean(r["correct"] for r in col(G, "sf")), lvl)
        res["H34d"] = "DAMAGE" if res["C_damage_sf"][1] > 0 else "NOT SHOWN"

        def loc_rows(G):
            out_ = []
            for r in col(G, "sf") + col(G, "s0"):
                p = PAIRS[r["pair"]]
                T = next(m for m in p["members"] if m["image_index"] == r["scene"])
                S = next(m for m in p["members"] if m["image_index"] == r["s_scene"])
                role = "q" if r["stype"] == "sf" else "b"
                lc = nearest_colour(T, S["objects"][S["roles"][role]]["pixel_coords"][:2])
                special = {r["target"], r["tvals"][role], r["s_pred"], r.get("letter_val")}
                if lc in special:
                    continue
                others = {o["color"] for o in T["objects"]} - special - {lc}
                if not others:
                    continue
                out_.append((r["pred"] == lc, mean(r["pred"] == c for c in others)))
            return out_
        res["C_location"] = boot(by, lambda G: mean(a - b for a, b in loc_rows(G)), 0.95)
        res["C_location_n"] = len(loc_rows(list(by.values())))
        res["H34e"] = "LOCATION-FOLLOWING" if res["C_location"][1] > 0 else "NOT SHOWN"
        res["C_x1u_colour"] = boot(by, lambda G: mean(r["phys_b"] for r in col(G, "x1u")) - mean(r["phys_b"] for r in col(G, "sf")), 0.95)
        # swapped overlay: tag-following with s0 (tag of b now on physical c)
        res["C_swap_tagfollow_s0"] = boot(by, lambda G: (mean(r["tag_b"] for r in col(G, "s0", "swap")) - mean(r["tag_c"] for r in col(G, "s0", "swap")))
                                          - (mean(r["tag_b"] for r in col(G, "sf", "swap")) - mean(r["tag_c"] for r in col(G, "sf", "swap"))), 0.95)
        for st in ("none", "sf", "s0", "s2cs", "s2sc", "x1u"):
            rr = [r for r in R if r["stype"] == st and r.get("overlay") == "orig" and r["feat"] == "color" and (st == "none" or r["layer"] == L)]
            res[f"C_profile_{st}"] = dict(correct=mean(r["correct"] for r in rr), at_b=mean(r["phys_b"] for r in rr),
                                          at_c=mean(r["phys_c"] for r in rr),
                                          content=mean(r.get("at_content", False) for r in rr),
                                          letter=mean(r.get("at_letter", False) for r in rr), n=len(rr))
        lines.append(f"== {M} arm C (CLEVR; L* {L}; {len(by)} pairs; primary level {lvl})")
        lines.append(f"  H34a address transfer A0 {f3(res['C_A0'])} -> {res['H34a']}")
        lines.append(f"  H34b split E (colour) {f3(res['C_E_colour'])}, Dc {f3(res['C_Dc'])}, Dl {f3(res['C_Dl'])} -> {res['H34b']}")
        lines.append(f"  H34c content carried (sf) {f3(res['C_content_sf'])} -> {res['H34c']}")
        lines.append(f"  H34d control damage (sf) {f3(res['C_damage_sf'])} -> {res['H34d']}")
        lines.append(f"  H34e location {f3(res['C_location'])} (n = {res['C_location_n']} rows) -> {res['H34e']}")
        lines.append(f"  x1u over-update route (colour) {f3(res['C_x1u_colour'])}; swapped overlay tag-following (s0) {f3(res['C_swap_tagfollow_s0'])}")
        for st in ("none", "sf", "s0", "s2cs", "s2sc", "x1u"):
            p_ = res[f"C_profile_{st}"]
            lines.append(f"  profile {st:5s} (colour, n {p_['n']}): correct {p_['correct']:.3f} at b {p_['at_b']:.3f} at c {p_['at_c']:.3f} "
                         f"content {p_['content']:.3f} letter {p_['letter']:.3f}")
    # ------------------------------------------------------------------ behaviour (arm C)
    try:
        B = [json.loads(l) for l in open(f"results/{M}/p23_behaviour_{TAG}.jsonl")]
    except FileNotFoundError:
        B = []
    if B:
        byb = defaultdict(list)
        for r in B:
            if r["cond"] == "A":
                byb[r["pair"]].append(r)
        sel = lambda G, seq, f: [r for r in flat(G) if r["seq"] == seq and r["feat"] == f]
        res["B_readback"] = {f: mean(r["correct"] for r in B if r["cond"] == "A" and r["seq"] in ("RB_q", "RB_b", "RB_c") and r["feat"] == f)
                             for f in ("color", "shape")}
        res["B_intrusion"] = boot(byb, lambda G: (mean(r["at_b"] for r in sel(G, "X1u", "color")) - mean(r["at_c"] for r in sel(G, "X1u", "color")))
                                  - (mean(r["at_b"] for r in sel(G, "M1", "color")) - mean(r["at_c"] for r in sel(G, "M1", "color"))), lvl)
        i_ = res["B_intrusion"]
        res["H34h"] = "INTRUSION" if i_[1] > 0 else "NONE" if -0.05 <= i_[1] and i_[2] <= 0.05 else "INCONCLUSIVE"
        res["B_split_follow"] = {f: boot(byb, lambda G, f=f: mean((r["at_b"] if f == "color" else r["at_c"]) - (r["at_c"] if f == "color" else r["at_b"])
                                                                 for r in sel(G, "S2cs", f) + sel(G, "S2sc", f)), 0.95) for f in ("color", "shape")}
        lines.append(f"== {M} behaviour (CLEVR): readback colour {res['B_readback']['color']:.3f} shape {res['B_readback']['shape']:.3f}")
        lines.append(f"  H34h intrusion (colour, X1u vs M1) {f3(res['B_intrusion'])} -> {res['H34h']}")
        lines.append(f"  split following colour {f3(res['B_split_follow']['color'])}, shape {f3(res['B_split_follow']['shape'])}")
    # ------------------------------------------------------------------ arm G
    try:
        RG = [json.loads(l) for l in open(f"results/{M}/p23g_routes_{TAG}.jsonl")]
    except FileNotFoundError:
        RG = []
    if RG:
        L = RG[0]["lstar"]
        noneG = {(r["pair"], r["dir"], r["t"], r["feat"], r["overlay"]): r for r in RG if r["stype"] == "none"}
        byg = defaultdict(list)
        for r in RG:
            if r["stype"] in ("s2cs", "s2sc", "s0", "sf") and r["layer"] == L:
                byg[r["pair"]].append(dict(r, unp=noneG[(r["pair"], r["dir"], r["t"], r["feat"], r["overlay"])]))
        g_ = lambda G, st, ov: [r for r in flat(G) if r["stype"] == st and r["overlay"] == ov]

        def pn(st):
            def f(G):
                rr = g_(G, st, "permuted")
                vs = lambda r, pos: r["pred"] == r["vals"][pos]
                return mean(r["at_src_pos"] - r["at_name_pos"] for r in rr) - \
                    mean(vs(r["unp"], r["src_pos"]) - vs(r["unp"], r["name_pos"]) for r in rr)
            return f
        res["G_gate_A0"] = boot(byg, lambda G: mean(r["pred"] == r["vals"][r["roles"]["b"]] for r in g_(G, "s0", "aligned")) -
                                mean(r["pred"] == r["vals"][r["roles"]["b"]] for r in g_(G, "sf", "aligned")), lvl)
        res["G_PN_s0"] = boot(byg, pn("s0"), lvl)
        x = res["G_PN_s0"]
        res["H34f"] = ("NOT MEASURABLE" if res["G_gate_A0"][0] < 0.05 else
                       "POSITION" if x[1] > 0 else "NAME" if x[2] < 0 else "MIXED")
        res["G_PN_sf"] = boot(byg, pn("sf"), 0.95)
        res["G_damage_sf"] = boot(byg, lambda G: mean(r["unp"]["correct"] for r in g_(G, "sf", "permuted")) -
                                  mean(r["correct"] for r in g_(G, "sf", "permuted")), 0.95)
        res["G_damage_sf_aligned"] = boot(byg, lambda G: mean(r["unp"]["correct"] for r in g_(G, "sf", "aligned")) -
                                          mean(r["correct"] for r in g_(G, "sf", "aligned")), 0.95)
        res["G_PN_s2"] = boot(byg, lambda G: (pn("s2cs")(G) + pn("s2sc")(G)) / 2, 0.95)

        def Eg(G):
            s2 = g_(G, "s2cs", "aligned") + g_(G, "s2sc", "aligned")
            sf = g_(G, "sf", "aligned")
            at = lambda r, k: r["pred"] == r["vals"][r["roles"][k]]
            return (mean(at(r, "m") - at(r, "o") for r in s2)) - (mean(at(r, "m") - at(r, "o") for r in sf))
        res["G_E_aligned"] = boot(byg, Eg, 0.95)
        lines.append(f"== {M} arm G (tagged grids; L* {L}; {len(byg)} pairs)")
        lines.append(f"  gate: aligned positive control {f3(res['G_gate_A0'])}")
        lines.append(f"  H34f position or name (s0, deranged) PN {f3(res['G_PN_s0'])} -> {res['H34f']}")
        lines.append(f"  H34g control source, deranged: PN {f3(res['G_PN_sf'])}; accuracy damage {f3(res['G_damage_sf'])} "
                     f"(aligned {f3(res['G_damage_sf_aligned'])})")
        lines.append(f"  split sources: PN (deranged) {f3(res['G_PN_s2'])}; E (aligned) {f3(res['G_E_aligned'])}")
    # measurability (amendment 34): arm C needs colour readback >= 0.80 on the confirmation scenes; arm G needs tag
    # readback >= 0.80 per feature in both overlays. A model that misses it keeps its estimates but no verdict.
    try:
        BG = [json.loads(l) for l in open(f"results/{M}/p23g_behaviour_{TAG}.jsonl")]
    except FileNotFoundError:
        BG = []
    if BG:
        rb = [mean(r["correct"] for r in BG if r["feat"] == f and r["overlay"] == ov)
              for f in ("color", "shape") for ov in ("aligned", "permuted")]
        res["G_readback"] = min(rb)
        if res["G_readback"] < 0.80:
            for h in ("H34f",):
                if h in res:
                    res[h] = "NOT MEASURABLE (tag readback)"
        lines.append(f"  arm G tag readback (minimum over feature x overlay) {res['G_readback']:.3f}")
    if "B_readback" in res and res["B_readback"]["color"] < 0.80:
        for h in ("H34a", "H34b", "H34c", "H34d", "H34e", "H34h"):
            if h in res:
                res[h] = "NOT MEASURABLE (colour readback)"
    out[M] = res
print("\n".join(lines))
if not DRY:
    open("results/p23_report.txt", "w").write("\n".join(lines) + "\n")
    json.dump(out, open("results/p23_registered.json", "w"), indent=1)
