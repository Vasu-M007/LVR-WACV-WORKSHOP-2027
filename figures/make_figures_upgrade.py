"""Figures for P19/P22/P23 (11 Oct upgrade), generated from the registered result files (no hand-entered numbers).
Writes figures/fig_transfer.{pdf,png} (what the question state carries: P19 grids, P23 tagged grids, P23 scenes) and
figures/fig_joint.{pdf,png} (where the joint answer fails: P22).
Usage: python figures/make_figures_upgrade.py [transfer] [joint]"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
COL1, COL2 = 3.25, 6.875
MODELS = [("internvl3.5-8b", "InternVL3.5-8B"), ("gemma3-27b-4bit", "Gemma-3-27B"), ("qwen2.5-vl-7b", "Qwen2.5-VL-7B"),
          ("qwen2.5-vl-32b-4bit", "Qwen2.5-VL-32B")]
MARK = {"internvl3.5-8b": "o", "gemma3-27b-4bit": "s", "qwen2.5-vl-7b": "^", "qwen2.5-vl-32b-4bit": "D"}
COLS = {"internvl3.5-8b": "#2a78d6", "gemma3-27b-4bit": "#eb6834", "qwen2.5-vl-7b": "#1b7f5a", "qwen2.5-vl-32b-4bit": "#7b3fbf"}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"figures/{name}.{ext}")
    plt.close(fig)
    print("wrote", name)


def point(ax, y, ci, m, label=None):
    ax.errorbar(ci[0], y, xerr=[[ci[0] - ci[1]], [ci[2] - ci[0]]], fmt=MARK[m], color=COLS[m], ms=3.6, lw=0.9,
                capsize=1.6, label=label)


def fig_transfer():
    """Rows: contrasts; points per model with intervals (registered levels; see the captions in the paper)."""
    R = json.load(open("results/p23_registered.json"))
    P19 = {}
    for line in open("results/post_review_sensitivity.txt"):
        pass
    rows = [("grid, tags aligned: address (s0 − sf)", "G_gate_A0"),
            ("grid, tags deranged: position − name (s0)", "G_PN_s0"),
            ("grid, tags deranged: position − name (sf)", "G_PN_sf"),
            ("scenes: address (s0 − sf)", "C_A0"),
            ("scenes: source's value carried (sf)", "C_content_sf"),
            ("scenes: accuracy lost to a control patch", "C_damage_sf")]
    fig, ax = plt.subplots(figsize=(COL1, 2.25))
    for i, (lab, key) in enumerate(rows):
        for j, (m, name) in enumerate(MODELS):
            if m in R and key in R[m]:
                point(ax, i + (j - 1.5) * 0.15, R[m][key], m, name if i == 0 else None)
    ax.axvline(0, color="#999999", lw=0.6)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=6.4)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlabel("effect (share of answers; interval: 97.5% primary, 95% secondary)", fontsize=6.4)
    ax.legend(loc="lower right", frameon=False, fontsize=5.8, handletextpad=0.2, borderaxespad=0.1)
    save(fig, "fig_transfer")


def fig_joint():
    """Figure 6 (P22): both features right under three answer interfaces (left: dot-and-line per model, shapes = models;
    the bracket marks the registered joint-code gap) and the registered contrasts (right: forest plot)."""
    import figures.style as ST
    ST.apply()
    E = ST.SEM
    R = json.load(open("results/p22_registered.json"))
    short = {"internvl3.5-8b": "InternVL", "gemma3-27b-4bit": "Gemma", "qwen2.5-vl-7b": "Qwen 7B", "qwen2.5-vl-32b-4bit": "Qwen 32B"}
    have = [m for m, _ in ST.MODELS if f"{m}|L" in R]   # models with a registered P22 confirmation
    fig, axs = plt.subplots(1, 2, figsize=(ST.TEXTW, 1.9), gridspec_kw=dict(width_ratios=[1.25, 1.0], wspace=0.62))
    ax = axs[0]
    keys = [("B_sep", "two separate\nquestions"), ("J2f", "one answer,\ntwo fields"), ("JX", "two fields,\nexplicit"),
            ("J9", "one tile code\n(of nine)")]
    ax.axvspan(0.6, 2.4, color=E["correct"], alpha=0.08, lw=0, zorder=-2)
    ax.axvspan(2.6, 3.4, color=E["value"], alpha=0.07, lw=0, zorder=-2)
    for j, m in enumerate(have):
        r = R[f"{m}|L"]
        vals = [(r[f"S2cs:{k}"] + r[f"S2sc:{k}"]) / 2 for k, _ in keys]
        dx = (j - (len(have) - 1) / 2) * 0.09
        xs = [i + dx for i in range(len(keys))]
        ax.plot(xs, vals, color=ST.GREY[m] if m != "qwen2.5-vl-32b-4bit" else "#999999", lw=0.9, zorder=1)
        ax.plot(xs, vals, ls="none", marker=ST.MARK[m], ms=4.2, mfc=E["ink"], mec="white", mew=0.5, zorder=2,
                label=short[m])
    g = R[f"{have[0]}|L"]                                 # bracket: the joint-code gap, two fields vs tile code
    lo = min((R[f"{m}|L"]["S2cs:J9"] + R[f"{m}|L"]["S2sc:J9"]) / 2 for m in have)
    hi = max((R[f"{m}|L"]["S2cs:J2f"] + R[f"{m}|L"]["S2sc:J2f"]) / 2 for m in have)
    ax.annotate("", xy=(3.42, lo), xytext=(3.42, hi), arrowprops=dict(arrowstyle="<->", color=E["value"], lw=1.0,
                                                                         shrinkA=0, shrinkB=0))
    ax.text(3.33, 0.6, "joint-code\ncost $\\Delta_1$", va="center", ha="right", fontsize=6.6, color=E["ink"])
    ax.set_xticks(range(len(keys)), [k[1] for k in keys], fontsize=6.6)
    ax.set_xlim(-0.35, 3.55)
    ax.set_ylabel("both features right")
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1], ["0", ".5", "1"])
    ax.grid(axis="y", color=E["band"], lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(ncol=len(have), loc="lower center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.0)
    ax = axs[1]
    rows = [("$\\Delta_1$: two fields $-$ tile code", "Delta1"), ("$\\Delta_2$: separate $-$ two fields", "Delta2"),
            ("carry-over $K$ (forced first field)", "K_split")]
    for i, (lab, key) in enumerate(rows):
        for j, m in enumerate(have):
            ci_ = R[f"{m}|L"][key]
            y = i + (j - (len(have) - 1) / 2) * 0.2
            ax.errorbar(ci_[0], y, xerr=[[ci_[0] - ci_[1]], [ci_[2] - ci_[0]]], fmt=ST.MARK[m], color=E["ink"], ms=4.6,
                        mfc=E["ink"], mec="white", mew=0.4, lw=0.9, capsize=1.6)
    ax.axvspan(-0.05, 0.05, color=E["band"], lw=0, zorder=-2)
    ax.axvline(0, color=E["muted"], lw=0.6)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=6.8)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(-0.6, 1.0)
    ax.set_xticks([-0.5, 0, 0.5, 1], ["$-$.5", "0", "+.5", "+1"])
    ax.set_xlabel("registered contrast (interval; band: $\\pm$0.05)")
    save(fig, "fig_joint")


import figures.style as ST  # noqa: E402

WHERE_CATS = [("named", "the named tile / object", ST.SEM["correct"]), ("pos", "the source's position", ST.SEM["address"]),
              ("role", "target instruction's source", ST.SEM["role"]), ("content", "the source's value", ST.SEM["value"]),
              ("own", "target's own value", ST.SEM["other"])]


def _where_plot(data, G, P):
    """Figure 5: real stimuli (top) with the answer locations outlined in the bar colours, and the shares (bottom).
    Outlines: blue = the source's position (grid) / the target object nearest the source object's location (CLEVR);
    aqua dashed = the tile / object that carries the named tag; yellow = what the target's own instruction copies from."""
    import math
    from matplotlib import patches
    from matplotlib.gridspec import GridSpec
    from experiments.escape.p17_split import grid
    from experiments.escape.p23_tagged_grid import render as grender
    from experiments.transfer.p23_scene_routes import render as srender
    ST.apply()
    E = ST.SEM
    fig = plt.figure(figsize=(ST.TEXTW, 2.95))
    gtop = GridSpec(1, 4, figure=fig, width_ratios=[1, 1, 1.72, 1.72], wspace=0.06, left=0.07, right=0.995,
                    top=0.94, bottom=0.535)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[0.001, 1.0], hspace=0.0, wspace=0.10, left=0.085, right=0.995,
                  top=0.47, bottom=0.175)
    ex = G["2600|01|0|color"]                      # the teaser's example group (first confirmation pair)
    T = grid(ex["T"])
    b = ex["roles"]["b"]
    btag = ex["src"]["s0"]["arr"][b]

    def box(ax, k, col, ls="-", inset=6):
        r, c = divmod(k, 3)
        ax.add_patch(patches.Rectangle((c * 168 + inset, r * 168 + inset), 168 - 2 * inset, 168 - 2 * inset, fill=False,
                                       ec=col, lw=2.0, ls=ls))

    def bare(ax):
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    # grid images sit at a fixed width inside their column so the two grids and the scene pair line up
    for col_i, ov, title in ((0, "aligned", "target grid, tags as in the source"), (1, "permuted", "same target, tags moved")):
        ax = fig.add_subplot(gtop[0, col_i])
        arr = ex["target"][ov]["arr"]
        ax.imshow(grender(T, arr, "internvl"))
        etag = int(ex["target"][ov]["prompt"].split("of tile ")[1].split(".")[0])
        epos = {v: k for k, v in arr.items()}[etag]
        named = {v: k for k, v in arr.items()}[btag]
        box(ax, epos, E["role"])
        box(ax, b, E["address"])
        box(ax, named, E["correct"], ls=(0, (2.5, 1.5)), inset=16 if named == b else 6)
        ax.set_title(title, fontsize=7.4, loc="center")
        bare(ax)
    pick = None                                     # a confirmation pair where the three marked objects differ
    for pp in sorted(P.values(), key=lambda q: q["pair"]):
        if pp["split"] != "conf":
            continue
        S_, T_ = pp["members"][0], pp["members"][1]
        xy = S_["objects"][S_["roles"]["b"]]["pixel_coords"][:2]
        jn = min(range(len(T_["objects"])), key=lambda i: math.dist(T_["objects"][i]["pixel_coords"][:2], xy))
        if len({T_["roles"]["b"], jn, T_["roles"]["e"]}) == 3:
            pick = (S_, T_, jn)
            break
    S_, T_, jn = pick
    xs_ = [2 * o["pixel_coords"][0] for mm in (S_, T_) for o in mm["objects"]]
    ys_ = [2 * o["pixel_coords"][1] for mm in (S_, T_) for o in mm["objects"]]
    x0, x1 = max(0, min(xs_) - 90), min(960, max(xs_) + 90)            # crop both scenes to the objects (same box)
    y0, y1 = max(0, min(ys_) - 110), min(640, max(ys_) + 80)
    for k, (mm, title) in enumerate(((S_, "source scene"), (T_, "target scene (other layout)"))):
        ax = fig.add_subplot(gtop[0, 2 + k])
        ax.imshow(srender(mm))
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        bare(ax)
        ax.set_title(title, fontsize=7.4, loc="center")

        def ring(i, col, ls="-", rad=48):
            x, y = mm["objects"][i]["pixel_coords"][:2]
            ax.add_patch(patches.Circle((2 * x, 2 * y), rad, fill=False, ec=col, lw=2.0, ls=ls))
        if k == 0:
            ring(mm["roles"]["b"], E["address"])
        else:
            ring(mm["roles"]["e"], E["role"])
            ring(jn, E["address"])
            ring(mm["roles"]["b"], E["correct"], ls=(0, (2.5, 1.5)))
    settings = [("aligned", "grid, tags as in the source"), ("permuted", "grid, tags moved"), ("scene", "CLEVR, other layout")]
    short = {"internvl3.5-8b": "InternVL", "gemma3-27b-4bit": "Gemma", "qwen2.5-vl-7b": "Qwen 7B", "qwen2.5-vl-32b-4bit": "Qwen 32B"}
    for c, (st, title) in enumerate(settings):
        ax = fig.add_subplot(gs[1, c])
        ms = [m for m, _ in ST.MODELS if (m, st) in data]
        for i, m in enumerate(ms):
            left = 0
            for k, lab, colr in WHERE_CATS:
                w = data[(m, st)][k]
                ax.barh(i, w, left=left, color=colr, height=0.7, edgecolor="white", linewidth=0.8,
                        label=lab if (c == 0 and i == 0) else None)
                left += w
        ax.set_yticks(range(len(ms)), [short[m] for m in ms] if c == 0 else [], fontsize=7.4)
        ax.set_title(title, fontsize=7.2, loc="center", color=E["muted"], pad=2)
        ax.set_ylim(len(ms) - 0.5, -0.55)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", ".5", "1"], fontsize=7.2)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.text(0.54, 0.075, "share of patched answers (whole-copy source, frozen layer)", ha="center", fontsize=7.4)
    fig.legend(loc="lower center", ncol=5, bbox_to_anchor=(0.54, -0.035), handlelength=1.2, handleheight=0.9,
               columnspacing=1.1, fontsize=7.3)
    save(fig, "fig_where")


def fig_where():
    """Where a transplanted question state (s0 source: whole copy from b) sends the target's answer, at P19's L*.
    Stacked shares per model; three settings: tagged grid with aligned tags, tagged grid with moved tags, CLEVR scenes.
    Categories are exclusive in the order listed (an answer counted once)."""
    import math
    from experiments.escape.p23_tagged_grid import groups
    G = {g["key"]: g for g in groups(2600, 2759)}
    P = {p["pair"]: p for p in json.load(open("data/clevr/p23_pairs.json"))["pairs"]}
    cats = WHERE_CATS
    data = {}
    REG = json.load(open("results/p23_registered.json"))   # only models whose P23 confirmation was analysed
    for m, name in [(m, n) for m, n in MODELS if m in REG]:
        try:
            RG = [json.loads(l) for l in open(f"results/{m}/p23g_routes_conf.jsonl")]
            RC = [json.loads(l) for l in open(f"results/{m}/p23_routes_conf.jsonl")]
        except FileNotFoundError:
            continue
        for ov in ("aligned", "permuted"):
            rows = [r for r in RG if r["stype"] == "s0" and r["overlay"] == ov and r["layer"] == r["lstar"]]
            cnt = {c[0]: 0 for c in cats}
            for r in rows:
                g = G["|".join(r["id"].split("|")[:4])]
                x = g["target"][ov]
                etag = int(x["prompt"].split("of tile ")[1].split(".")[0])
                epos = {v: k for k, v in x["arr"].items()}[etag]
                v = r["pred"]
                for k, hit in (("named", r["at_name_pos"]), ("pos", r["at_src_pos"]), ("role", v == r["vals"][epos]),
                               ("content", r["at_content"]), ("own", r["correct"])):
                    if hit:
                        cnt[k] += 1
                        break
            data[(m, ov)] = {k: c / len(rows) for k, c in cnt.items()}
        rows = [r for r in RC if r.get("overlay") == "orig" and r.get("feat") == "color" and r["stype"] == "s0" and r["layer"] == r["lstar"]]
        cnt = {c[0]: 0 for c in cats}
        for r in rows:
            p = P[r["pair"]]
            T = next(mm for mm in p["members"] if mm["image_index"] == r["scene"])
            S = next(mm for mm in p["members"] if mm["image_index"] == r["s_scene"])
            xy = S["objects"][S["roles"]["b"]]["pixel_coords"][:2]
            j = min(range(len(T["objects"])), key=lambda i: math.dist(T["objects"][i]["pixel_coords"][:2], xy))
            v = r["pred"]
            for k, hit in (("named", r["phys_b"]), ("pos", v == T["objects"][j]["color"]), ("role", r["phys_e"]),
                           ("content", r["at_content"]), ("own", r["correct"])):
                if hit:
                    cnt[k] += 1
                    break
        data[(m, "scene")] = {k: c / len(rows) for k, c in cnt.items()}
    _where_plot(data, G, P)
    json.dump({f"{m}|{st}": v for (m, st), v in data.items()}, open("results/p23_where.json", "w"), indent=1)


if __name__ == "__main__":
    want = sys.argv[1:] or ["transfer", "joint"]
    if "transfer" in want:
        fig_transfer()
    if "joint" in want:
        fig_joint()
    if "where" in want:
        fig_where()
