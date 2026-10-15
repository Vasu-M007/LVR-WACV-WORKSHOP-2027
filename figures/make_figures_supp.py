"""Supplement figures, generated from the committed result files and the stimulus renderers (no hand-entered numbers).
Writes figures/figS_*.pdf/.png. Usage: python figures/make_figures_supp.py [gallery knockmap p16 p23obj p24]"""
import json
import math
import sys
from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patches  # noqa: E402

import figures.style as ST  # noqa: E402

E = ST.SEM
SHORT = {"internvl3.5-8b": "InternVL", "gemma3-27b-4bit": "Gemma", "qwen2.5-vl-7b": "Qwen 7B", "qwen2.5-vl-32b-4bit": "Qwen 32B"}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"figures/{name}.{ext}")
    plt.close(fig)
    print("wrote", name)


def _bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


# ------------------------------------------------------------------------------------------------ S1: stimulus gallery
def fig_gallery():
    """Every stimulus family used in the paper, rendered by the experiment code (one example each)."""
    from PIL import Image
    from experiments.escape.feature_swap import render as frender
    from experiments.escape.p17_split import grid as fgrid
    from experiments.escape.photoframe_swap import render as prender
    from experiments.transfer.p23_scene_routes import render as srender
    from gridsim.items import grid_colours
    from gridsim.objects import grid_objects
    ST.apply()
    G = fgrid(2400)
    objs, paths = grid_objects(640)
    P = json.load(open("data/clevr/p23_pairs.json"))["pairs"]
    scene = next(p for p in P if p["split"] == "conf")["members"][1]
    panels = [
        ("img", Image.open("paper/figs/assets/grid280_step0.png"), "(a) colour grid", "P1--P14, P16"),
        ("txt", "top-left: brown\ntop-middle: green\ntop-right: purple\n... (nine lines)\n\nRow 1: brown, green,\n       purple\nRow 2: red, blue,\n       orange\nRow 3: pink, black,\n       yellow",
         "(b) the same grid as text", "labelled lines / row list"),
        ("img", Image.open("paper/figs/assets/photo400.png"), "(c) photographs", "P10 (Imagenette)"),
        ("img", frender(G["cols"], G["shapes"], "internvl"), "(d) colour $\\times$ shape grid", "P15--P17, P19, P20, P22, P24"),
        ("img", prender(paths, grid_colours(640), "internvl"), "(e) framed photographs", "P15"),
        ("txt", "Box A contains a red\n  ball.\nBox B contains a blue\n  cup.\n... (four boxes)\n\nSwap the colors of the\nobjects in boxes A and\nC; each object stays\nin its box.",
         "(f) boxes (text only)", "P15, P17"),
        ("img", Image.open("paper/figs/assets/tag_aligned.png"), "(g) number-tagged grid", "P23"),
        ("img", srender(scene), "(h) CLEVR scene, tagged", "P21, P23 (CLEVR v1.0)"),
    ]
    fig, axs = plt.subplots(2, 4, figsize=(ST.TEXTW, 3.35), gridspec_kw=dict(wspace=0.08, hspace=0.42))
    for ax, (kind, x, title, study) in zip(axs.ravel(), panels):
        if kind == "img":
            ax.imshow(x)
            _bare(ax)
        else:
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.add_patch(patches.FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.0,rounding_size=0.03",
                                                fc="#f6f6f6", ec=E["rule"], lw=0.8))
            ax.text(0.07, 0.92, x, va="top", ha="left", fontsize=5.4, family="DejaVu Sans Mono", color=E["ink"],
                    linespacing=1.35)
            _bare(ax)
            ax.set_aspect("equal")
        ax.set_title(title, fontsize=7.4, loc="center", pad=3)
        ax.text(0.5, -0.06, study, transform=ax.transAxes, ha="center", va="top", fontsize=6.6, color=E["muted"])
    save(fig, "figS_gallery")


# ------------------------------------------------------------------------------------------------ S2: knockout map
ARMS = [("internvl3.5-8b", "L_txt_labelled", "InternVL, text"), ("internvl3.5-8b", "A_img_grid", "InternVL, image"),
        ("qwen2.5-vl-7b", "L_txt_labelled", "Qwen 7B, text"), ("gemma3-27b-4bit", "L_txt_labelled", "Gemma, text"),
        ("gemma3-27b-4bit", "A_img_grid", "Gemma, image")]


def knockmap_values():
    """Stale share / accuracy per knockout, 3-swap items, knockouts from layer 0 (P3c routes; P11a read-out parts)."""
    import pandas as pd
    out = {}
    for m, cond, lab in ARMS:
        d = pd.read_json(f"results/{m}/p3c_knockout.jsonl", lines=True)
        d = d[(d.cond == cond) & (d.family == "noncancel3")]
        d["route"] = d.route.fillna("none")
        d["layer"] = d.layer.fillna(-1).astype(int)
        g = lambda cell, route, col: float(d[(d.cell == cell) & (d.route == route) & (d.layer == (0 if route != "none" else -1))][col].astype(bool).mean())
        s = pd.read_json(f"results/{m}/p11_split.jsonl", lines=True)
        s = s[s.cond == cond]
        s["layer"] = s.layer.fillna(-1).astype(int)
        h = lambda key, route, col: float(s[(s.key == key) & (s.route == route) & (s.layer == 0)][col].astype(bool).mean())
        out[lab] = [g("none", "none", "correct"), g("none", "none", "capture"),
                    g("source", "readout", "capture"), h("q", "codelist", "capture"), h("q", "question", "capture"),
                    g("source", "steps", "capture"),
                    g("target", "readout", "correct"), h("src", "codelist", "correct"), h("src", "question", "correct"),
                    h("steps", "question", "capture"), h("steps", "codelist", "capture"),
                    g("control", "readout", "capture")]
    return out


def fig_knockmap():
    ST.apply()
    V = knockmap_values()
    cols = [("acc", "accuracy"), ("stale", "stale"),
            ("stale", "read-out"), ("stale", "code list"), ("stale", "question"), ("stale", "swap steps"),
            ("acc", "read-out"), ("acc", "code list"), ("acc", "question"),
            ("stale", "question"), ("stale", "code list"), ("stale", "read-out")]
    groups = [(0, 2, "no knockout"), (2, 6, "queried cell's entry hidden from"),
              (6, 9, "correct entry hidden from"), (9, 11, "steps hidden from"),
              (11, 12, "control")]
    from matplotlib.colors import LinearSegmentedColormap
    cm = {"stale": LinearSegmentedColormap.from_list("st", ["#ffffff", E["stale"]]),
          "acc": LinearSegmentedColormap.from_list("ac", ["#ffffff", E["correct"]])}
    fig, ax = plt.subplots(figsize=(ST.TEXTW, 2.05))
    rows = [lab for _, _, lab in ARMS]
    gap = lambda j: j + 0.25 * sum(j >= g0 for g0, _, _ in groups[1:])   # small gaps between groups
    for i, lab in enumerate(rows):
        for j, (kind, _) in enumerate(cols):
            v = V[lab][j]
            x = gap(j)
            ax.add_patch(patches.Rectangle((x, i), 0.94, 0.9, fc=cm[kind](0.12 + 0.88 * v), ec="white", lw=0.6))
            ax.text(x + 0.47, i + 0.45, f"{v:.2f}".lstrip("0") if v < 0.995 else "1.0", ha="center", va="center",
                    fontsize=6.6, color="white" if v > 0.55 else E["ink"])
    for g0, g1, t in groups:
        x0, x1 = gap(g0), gap(g1 - 1) + 0.94
        ax.text((x0 + x1) / 2, -0.55, t, ha="center", va="bottom", fontsize=6.8, color=E["ink"], linespacing=1.05)
        ax.plot([x0 + 0.05, x1 - 0.05], [-0.2, -0.2], color=E["muted"], lw=0.6)
    for j, (_, t) in enumerate(cols):
        ax.text(gap(j) + 0.47, len(rows) + 0.15, t, ha="center", va="top", fontsize=6.4, rotation=0, color=E["ink"])
    ax.set_xlim(-0.05, gap(len(cols) - 1) + 1.0)
    ax.set_ylim(len(rows) + 0.75, -1.45)
    ax.set_yticks([i + 0.45 for i in range(len(rows))], rows, fontsize=7.0)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, "figS_knockmap")
    return V


# ------------------------------------------------------------------------------------------------ S4: P16 depth profile
NL = {"internvl3.5-8b": 36, "qwen2.5-vl-7b": 28, "gemma3-27b-4bit": 62, "qwen2.5-vl-32b-4bit": 64}


def fig_p16():
    ST.apply()
    R = json.load(open("results/p16_registered.json"))
    fig, ax = plt.subplots(figsize=(ST.COLW, 1.55))
    ax.axvspan(0.5, 0.9, color=E["band"], lw=0, zorder=-2)
    ax.axhline(0, color=E["rule"], lw=0.6, zorder=-1)
    for m, _ in ST.MODELS:
        bl = R[m]["by_layer"]
        L = sorted(bl, key=int)
        xs = [int(l) / NL[m] for l in L]
        ys = [bl[l]["H28a_lk_minus_sf"][0] for l in L]
        ax.plot(xs, ys, color=E["address"], lw=1.1, alpha=0.85)
        ax.plot(xs, ys, ls="none", marker=ST.MARK[m], ms=3.8, mfc=E["ink"], mec="white", mew=0.4, label=SHORT[m])
    ax.set_xlim(0.45, 0.95)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9], [".5", ".6", ".7", ".8", ".9"])
    ax.set_xlabel("depth of the patched layer")
    ax.set_ylabel("answers moved to\nthe partner's cell")
    ax.set_ylim(-0.05, 0.55)
    ax.set_yticks([0, 0.25, 0.5], ["0", ".25", ".5"])
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.45, 1.0), handletextpad=0.2, columnspacing=0.8, fontsize=6.6)
    save(fig, "figS_p16")


# ------------------------------------------------------------------------------------------------ S3: P23 per object
def p23_objects():
    """Post hoc (as analysis/p23_posthoc.py): whole-copy source, colour questions, P19's layer; per-object answer rate
    for target objects whose colour is unique and not the correct answer, split by shape and role."""
    P = {p["pair"]: p for p in json.load(open("data/clevr/p23_pairs.json"))["pairs"]}
    out = {}
    for m, _ in ST.MODELS:
        R = [json.loads(l) for l in open(f"results/{m}/p23_routes_conf.jsonl")]
        R = [r for r in R if r.get("overlay") == "orig" and r.get("feat") == "color" and r.get("layer") == r.get("lstar")
             and r["stype"] == "s0"]
        agg = defaultdict(list)
        for r in R:
            p = P[r["pair"]]
            T = next(x for x in p["members"] if x["image_index"] == r["scene"])
            S = next(x for x in p["members"] if x["image_index"] == r["s_scene"])
            so = S["objects"][S["roles"]["b"]]
            role_of = {v: k for k, v in T["roles"].items()}
            cols = [o["color"] for o in T["objects"]]
            for i, o in enumerate(T["objects"]):
                if cols.count(o["color"]) != 1 or o["color"] == r["target"]:
                    continue
                key = ("b" if role_of.get(i) == "b" else ("same" if o["shape"] == so["shape"] else "other"))
                agg[key].append(r["pred"] == o["color"])
        out[m] = {k: float(np.mean(v)) for k, v in agg.items()}
    return out


def fig_p23obj():
    ST.apply()
    V = p23_objects()
    fig, ax = plt.subplots(figsize=(ST.COLW, 1.65))
    kinds = [("b", "tagged object $b$", E["correct"], "o"), ("same", "same shape as $b$", E["address"], "s"),
             ("other", "another shape", E["other"], "D")]
    for i, (m, _) in enumerate(ST.MODELS):
        vals = [V[m][k] for k, *_ in kinds]
        ax.plot([min(vals), max(vals)], [i, i], color=E["rule"], lw=1.0, zorder=1)
        for (k, lab, colr, mk), v, dy in zip(kinds, vals, (-0.17, 0.0, 0.17)):
            ax.plot(v, i + dy, ls="none", marker=mk, ms=5.0, mfc=colr, mec="white", mew=0.5, zorder=2,
                    label=lab if i == 0 else None)
    ax.set_yticks(range(len(ST.MODELS)), [SHORT[m] for m, _ in ST.MODELS])
    ax.set_ylim(len(ST.MODELS) - 0.5, -0.6)
    ax.set_xlim(0.0, 0.4)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4], ["0", ".1", ".2", ".3", ".4"])
    ax.set_xlabel("share of patched answers giving that object's colour")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=E["band"], lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=6.6, handletextpad=0.2, columnspacing=0.9)
    save(fig, "figS_p23obj")
    return V


# ------------------------------------------------------------------------------------------------ S4: P24 dumbbell
def fig_p24():
    ST.apply()
    R = json.load(open("results/p24_registered.json"))
    models = [m for m, _ in ST.MODELS]
    fig, axs = plt.subplots(1, 2, figsize=(ST.COLW, 1.55), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, (cond, title) in zip(axs, (("L", "labelled text"), ("A", "image"))):
        for i, m in enumerate(models):
            r = R.get(f"{m}|{cond}")
            if r is None:
                ax.text(0.02, i, "not confirmed (gate failed)", va="center", fontsize=6.0, color=E["muted"])
                continue
            a, b = r["OU_single"], r["OU_field"]
            ax.annotate("", xy=(b, i), xytext=(a, i), arrowprops=dict(arrowstyle="-|>", color=E["stale"], lw=1.1,
                                                                       shrinkA=2.5, shrinkB=2.5, mutation_scale=7))
            ax.plot(a, i, "o", ms=4.6, mfc="white", mec=E["stale"], mew=1.1)
            ax.plot(b, i, "o", ms=4.6, mfc=E["stale"], mec="white", mew=0.5)
            ax.plot([r["M2_OU_single"], r["M2_OU_field"]], [i + 0.28] * 2, "|", color=E["muted"], ms=4, mew=0.8)
            if cond == "A" and m == "internvl3.5-8b":
                ax.text(max(a, b) + 0.03, i, "described", va="center", fontsize=5.8, color=E["muted"])
        ax.set_title(title, fontsize=7.0, loc="center")
        ax.set_xlim(0, 0.5)
        ax.set_xticks([0, 0.25, 0.5], ["0", ".25", ".5"])
        ax.grid(axis="x", color=E["band"], lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axs[0].set_yticks(range(len(models)), [SHORT[m] for m in models])
    axs[0].set_ylim(len(models) - 0.45, -0.6)
    fig.text(0.56, -0.10, "over-update: the partner's value for the untouched feature", ha="center", fontsize=6.8)
    h = [plt.Line2D([], [], ls="none", marker="o", mfc="white", mec=E["stale"], mew=1.1, ms=4.6, label="asked alone"),
         plt.Line2D([], [], ls="none", marker="o", mfc=E["stale"], mec="white", ms=4.6, label="as a field of a two-field answer"),
         plt.Line2D([], [], ls="none", marker="|", color=E["muted"], ms=5, label="mention-only control")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.97), fontsize=6.2, handletextpad=0.2,
               columnspacing=0.8)
    save(fig, "figS_p24")


FIGS = {"gallery": fig_gallery, "knockmap": fig_knockmap, "p16": fig_p16, "p23obj": fig_p23obj, "p24": fig_p24}
if __name__ == "__main__":
    for n in (sys.argv[1:] or FIGS):
        FIGS[n]()
