"""Paper figures, generated from the result files (no hand-entered numbers). Writes figures/*.pdf (vector) and *.png.

Usage: python figures/make_figures.py [names...]   (default: all available)
Figures: mechanism, signflip, operations, knockout, timing, heads, written."""
import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from gridsim.stats import Boot  # noqa: E402

OUT = "figures"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})
COL1, COL2 = 3.25, 6.875                       # WACV column and page widths (inches)
C = {"A_img_grid": "#2a78d6", "B_txt_rows": "#8a8a8a", "L_txt_labelled": "#eb6834",
     "correct": "#1b7f5a", "stale": "#d1495b", "muted": "#9a9a9a", "ink": "#222222"}
FMT = {"A_img_grid": "image", "B_txt_rows": "row-list text", "L_txt_labelled": "labelled text"}
MODELS = [("qwen2.5-vl-32b-4bit", "Qwen2.5-VL-32B"), ("internvl3.5-8b", "InternVL3.5-8B"),
          ("qwen2.5-vl-7b", "Qwen2.5-VL-7B"), ("gemma3-27b-4bit", "Gemma-3-27B")]
CHANCE = 1 / 9


def load(path):
    d = pd.read_json(path, lines=True)
    for c in ("correct", "capture"):
        if c in d:
            d[c] = d[c].astype(bool)
    return d


def ci(v):
    return v[0], np.percentile(v[1:], 2.5), np.percentile(v[1:], 97.5)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}")
    plt.close(fig)
    print("wrote", name)


def fig_signflip():
    """Image minus text accuracy, against row-list text and against labelled text (P1, fresh grids)."""
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 1.75), sharey=True)
    P = ["minimal", "noncancel3"]
    for ax, mode in zip(axes, ("code", "colour")):
        for i, (m, name) in enumerate(MODELS):
            d = load(f"results/{m}/p1_labelled.jsonl")
            B = Boot(d[d["mode"] == mode])
            for j, (other, off) in enumerate((("B_txt_rows", -0.14), ("L_txt_labelled", 0.14))):
                e, lo, hi = ci(B.rate("A_img_grid", P) - B.rate(other, P))
                y = i + off
                ax.plot([lo, hi], [y, y], color=C[other], lw=1.4, solid_capstyle="round")
                ax.plot(e, y, "o", ms=4.2, color=C[other], mec="white", mew=0.6, zorder=3)
        ax.axvline(0, color=C["ink"], lw=0.7, ls=(0, (3, 2)))
        ax.set_xlim(-0.34, 0.27)
        ax.set_title(f"{mode} mode", loc="left")
        ax.set_xlabel("accuracy, image − text")
        ax.grid(axis="x", color="#e6e6e6", lw=0.5)
        ax.text(-0.33, 3.62, "text better", color=C["muted"], fontsize=6.5, va="center")
        ax.text(0.26, 3.62, "image better", color=C["muted"], fontsize=6.5, va="center", ha="right")
    axes[0].set_yticks(range(len(MODELS)), [n for _, n in MODELS])
    axes[0].set_ylim(3.8, -0.6)
    h = [plt.Line2D([], [], color=C[k], marker="o", lw=1.4, ms=4, label=f"vs {FMT[k]}") for k in ("B_txt_rows", "L_txt_labelled")]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, handlelength=1.6, bbox_to_anchor=(0.55, 1.08))
    save(fig, "fig_signflip")


def fig_operations():
    """Accuracy and stale share against the number of swaps (endpoint fixed), per model and state format.
    Drawn at its printed width (0.78 text width). Colour = outcome (accuracy aqua, stale orange); format = line style."""
    import figures.style as ST
    ST.apply()
    fams, xs = ["minimal", "noncancel3", "noncancel5"], [1, 3, 5]
    fmt = {"A_img_grid": ("image", "-", "o"), "L_txt_labelled": ("labelled text", (0, (4, 1.6)), "s"),
           "B_txt_rows": ("row-list text", (0, (1, 1.4)), "^")}
    order = [m for m, _ in ST.MODELS]
    names = dict(ST.MODELS)
    fig, axes = plt.subplots(2, 4, figsize=(0.78 * ST.TEXTW, 2.25), sharex=True, sharey="row",
                             gridspec_kw=dict(wspace=0.12, hspace=0.22))
    for j, m in enumerate(order):
        d = load(f"results/{m}/p1_labelled.jsonl")
        d = d[d["mode"] == "code"]
        B = Boot(d)
        for r, (col, colr) in enumerate((("correct", ST.SEM["correct"]), ("capture", ST.SEM["stale"]))):
            ax = axes[r, j]
            for cond in ("A_img_grid", "L_txt_labelled", "B_txt_rows"):
                lab, ls, mk = fmt[cond]
                vals = [ci(B.rate(cond, [f], col)) for f in fams]
                ax.fill_between(xs, [v[1] for v in vals], [v[2] for v in vals], color=colr, alpha=0.10, lw=0)
                ax.plot(xs, [v[0] for v in vals], color=colr, ls=ls, lw=1.3, marker=mk, ms=3.2, mfc="white",
                        mew=0.9, label=lab)
            if r == 0:
                ax.axhline(CHANCE, color=ST.SEM["muted"], lw=0.6, ls=(0, (2, 2)))
                ax.set_title(names[m], fontsize=7.3)
            ax.set_ylim(0, 1)
            ax.set_xticks(xs)
            ax.set_yticks([0, 0.5, 1], ["0", ".5", "1"])
            ax.grid(axis="y", color=ST.SEM["band"], lw=0.6)
            ax.set_axisbelow(True)
    fig.supxlabel("swaps in the sequence (same net change)", fontsize=7.2, y=0.0)
    axes[0, 0].set_ylabel("accuracy", color=ST.SEM["ink"])
    axes[1, 0].set_ylabel("stale answers", color=ST.SEM["ink"])
    h = [plt.Line2D([], [], color="#555555", ls=fmt[c][1], marker=fmt[c][2], ms=3.2, mfc="white", lw=1.2, label=fmt[c][0])
         for c in ("A_img_grid", "L_txt_labelled", "B_txt_rows")]
    h.append(plt.Line2D([], [], color=ST.SEM["muted"], lw=0.6, ls=(0, (2, 2)), label="chance (1/9)"))
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.96))
    save(fig, "fig_operations")


def fig_paint():
    """P8: stale answers after 3 swaps vs 3 repaints (one of the queried cell), same number of operations, fresh grids."""
    fig, ax = plt.subplots(figsize=(COL1, 1.95))
    for i, (m, name) in enumerate(MODELS):
        B = Boot(load(f"results/{m}/p8_paint.jsonl"))
        for cond, off in (("L_txt_labelled", -0.17), ("A_img_grid", 0.17)):
            y = i + off
            for fam, mfc in (("paint3_other", "white"), ("noncancel3", C[cond])):
                e, lo, hi = ci(B.rate(cond, [fam], "capture"))
                ax.plot([lo, hi], [y, y], color=C[cond], lw=1.2, solid_capstyle="round", alpha=0.45)
                ax.plot(e, y, "o", ms=4.2, color=C[cond], mfc=mfc, mew=0.9, zorder=3)
            a, b = B.rate(cond, ["paint3_other"], "capture")[0], B.rate(cond, ["noncancel3"], "capture")[0]
            ax.annotate("", xy=(b - 0.025, y), xytext=(a + 0.025, y),
                        arrowprops=dict(arrowstyle="-|>", color=C[cond], lw=0.7, mutation_scale=6, shrinkA=0, shrinkB=0))
    ax.axvline(CHANCE, color=C["muted"], lw=0.6, ls=(0, (2, 2)))
    ax.text(CHANCE + 0.01, -0.62, "chance", color=C["muted"], fontsize=6, va="bottom")
    ax.set_yticks(range(len(MODELS)), [n for _, n in MODELS])
    ax.set_ylim(3.6, -0.7)
    ax.set_xlim(-0.02, 1.0)
    ax.set_xlabel("stale answers (original colour of the queried cell)")
    ax.grid(axis="x", color="#eeeeee", lw=0.5)
    h = [plt.Line2D([], [], color=C["ink"], marker="o", ls="", ms=4, mfc="white", label="3 repaints"),
         plt.Line2D([], [], color=C["ink"], marker="o", ls="", ms=4, label="3 swaps"),
         plt.Line2D([], [], color=C["L_txt_labelled"], lw=1.4, label="labelled-text targets"),
         plt.Line2D([], [], color=C["A_img_grid"], lw=1.4, label="image targets")]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=6.3, handlelength=1.2,
               columnspacing=0.9, bbox_to_anchor=(0.55, 1.07))
    save(fig, "fig_paint")


def fig_order():
    """P9 + P9b: change in stale answers from naming the queried cell early, before vs after the state, per model."""
    pos9 = {"L_txt_labelled": "before", "A_img_grid": "after"}
    fig, axes = plt.subplots(1, 2, figsize=(COL2 * 0.62, 1.85), sharey=True, sharex=True)
    for ax, cond in zip(axes, ("L_txt_labelled", "A_img_grid")):
        for i, (m, name) in enumerate(MODELS):
            if not (os.path.exists(f"results/{m}/p9_query_first.jsonl") and os.path.exists(f"results/{m}/p9b_position.jsonl")):
                continue
            d9, d9b = load(f"results/{m}/p9_query_first.jsonl"), load(f"results/{m}/p9b_position.jsonl")
            x = pd.concat([d9.assign(position=d9.cond.map(pos9)), d9b], ignore_index=True)
            x = x.assign(cond=x.cond + "|" + x.position + "|" + x.variant)
            B = Boot(x)
            for j, (pos, mfc) in enumerate((("before", C[cond]), ("after", "white"))):
                v = B.rate(f"{cond}|{pos}|neutral", ["noncancel3"], "capture") - B.rate(f"{cond}|{pos}|query_first", ["noncancel3"], "capture")
                e, lo, hi = ci(v)
                y = i + (j - 0.5) * 0.32
                ax.plot([lo, hi], [y, y], color=C[cond], lw=1.2, alpha=0.5, solid_capstyle="round")
                ax.plot(e, y, "o", ms=4, color=C[cond], mfc=mfc, mew=0.9, zorder=3)
        ax.axvline(0, color=C["ink"], lw=0.6, ls=(0, (3, 2)))
        ax.set_title(f"{FMT[cond]}, 3 swaps", loc="left")
        ax.grid(axis="x", color="#eeeeee", lw=0.5)
    fig.supxlabel("stale answers removed by naming the queried cell early (neutral − named)", fontsize=7.5, y=-0.04)
    axes[0].set_yticks(range(len(MODELS)), [n for _, n in MODELS])
    axes[0].set_ylim(len(MODELS) - 0.4, -0.6)
    h = [plt.Line2D([], [], color=C["ink"], marker="o", ls="", ms=4, label="named before the state"),
         plt.Line2D([], [], color=C["ink"], marker="o", ls="", ms=4, mfc="white", label="named after the state")]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.6, 1.08))
    save(fig, "fig_order")


def fig_photo(tag=""):
    """P10: (a) an example photo grid; (b) stale answers with colour tiles vs photo tiles (image arm, 3 swaps);
    (c, d) photo grids, 3 swaps: stale share and accuracy when the queried tile, the correct tile or the swap steps are
    hidden from the read-out (from layer 0). Solid = registered (32B); dashed = exploratory (pilot rule)."""
    from gridsim.objects import grid_objects, render as render_objects
    fig = plt.figure(figsize=(COL2, 1.78))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 0.3, 1.0, 0.85, 0.85], wspace=0.5)
    ax = fig.add_subplot(gs[0])
    names, paths = grid_objects(400)
    ax.imshow(render_objects(paths, "qwen2.5-vl"))
    ax.set_axis_off()
    ax.set_title("(a) photo tiles", loc="left")
    ax = fig.add_subplot(gs[2])
    rows = []
    for m, name in MODELS:
        f = f"results/{m}/p10_behaviour{tag}.jsonl"
        if not os.path.exists(f):
            continue
        i = len(rows)
        col = load(f"results/{m}/p1_labelled.jsonl")
        col = col[(col["mode"] == "code") & (col.cond == "A_img_grid")]
        ph = load(f)
        ph = ph[ph.cond == "A_img_grid"]
        if (ph.family == "noncancel3").sum() < 600:
            continue   # still running
        for j, (d, mfc, lab) in enumerate(((col, C["A_img_grid"], "colour"), (ph, "white", "photo"))):
            e, lo, hi = ci(Boot(d).rate("A_img_grid", ["noncancel3"], "capture"))
            y = i + (j - 0.5) * 0.3
            ax.plot([lo, hi], [y, y], color=C["A_img_grid"], lw=1.2, alpha=0.5)
            ax.plot(e, y, "o", ms=4, color=C["A_img_grid"], mfc=mfc, mew=0.9, label=lab if i == 0 else None, zorder=3)
        rows.append(name.replace("Qwen2.5-VL-", "Qwen-").replace("InternVL3.5-", "InternVL-").replace("Gemma-3-", "Gemma-"))
    ax.axvline(CHANCE, color=C["muted"], lw=0.6, ls=(0, (2, 2)))
    ax.set_yticks(range(len(rows)), rows, fontsize=6.5)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(0, 1)
    ax.set_xlabel("stale (image, 3 swaps)")
    ax.set_title("(b) colour vs photo", loc="left")
    ax.legend(loc="upper right", frameon=False, fontsize=6, handletextpad=0.1, borderaxespad=0.1)
    ax.grid(axis="x", color="#eeeeee", lw=0.5)
    kms = [(m, n) for m, n in MODELS if os.path.exists(f"results/{m}/p10_knockout{tag}.jsonl")
           and load(f"results/{m}/p10_knockout{tag}.jsonl").pipe(lambda k: (k.cond == "A_img_grid").sum() >= 9600)]
    runs = [("none|-1", "none"), ("source|0", "queried"), ("target|0", "correct"), ("steps|0", "steps")]
    marks = {"qwen2.5-vl-32b-4bit": "o", "gemma3-27b-4bit": "s", "internvl3.5-8b": "^"}
    for p_, (key, title) in enumerate((("capture", "(c) stale"), ("correct", "(d) accuracy"))):
        ax = fig.add_subplot(gs[3 + p_])
        for m, name in kms:
            k = load(f"results/{m}/p10_knockout{tag}.jsonl")
            k = k[(k.cond == "A_img_grid") & (k.family == "noncancel3")]
            k["layer"] = k.layer.fillna(-1).astype(int)
            k = k.assign(run=k.cell + "|" + k.layer.astype(str))
            v = [k[k.run == r][key].mean() for r, _ in runs]
            reg = m == "qwen2.5-vl-32b-4bit"
            ax.plot(range(len(runs)), v, ls="-" if reg else (0, (3, 2)), marker=marks.get(m, "o"), ms=3.4, lw=1.0,
                    color=C["stale"] if key == "capture" else C["correct"], mfc="white" if not reg else None,
                    label=name.split("-")[0].replace("Qwen2.5", "Qwen-32B (reg.)").replace("InternVL3.5", "InternVL"))
        ax.set_xticks(range(len(runs)), [r[1] for r in runs], fontsize=6, rotation=35, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(title, loc="left")
        ax.set_xlabel("hidden from read-out", fontsize=6, labelpad=1)
        ax.grid(axis="y", color="#eeeeee", lw=0.5)
        if p_ == 0:
            ax.set_ylabel("share (photo, 3 swaps)", fontsize=7)
        else:
            ax.legend(loc="upper right", frameon=False, fontsize=5.6, handlelength=1.6)
    save(fig, "fig_photo" + tag)

P3C = [("internvl3.5-8b", "p3c_knockout", "L_txt_labelled", "InternVL · labelled"),
       ("internvl3.5-8b", "p3c_knockout_colour", "L_txt_labelled", "InternVL · labelled · colour"),
       ("qwen2.5-vl-7b", "p3c_knockout", "L_txt_labelled", "Qwen-7B · labelled"),
       ("qwen2.5-vl-7b", "p3c_knockout_colour", "L_txt_labelled", "Qwen-7B · labelled · colour"),
       ("gemma3-27b-4bit", "p3c_knockout", "L_txt_labelled", "Gemma · labelled"),
       ("internvl3.5-8b", "p3c_knockout", "A_img_grid", "InternVL · image"),
       ("gemma3-27b-4bit", "p3c_knockout", "A_img_grid", "Gemma · image")]


def p3c(m, f):
    d = load(f"results/{m}/{f}.jsonl")
    d["layer"] = d.layer.fillna(-1).astype(int)
    d["route"] = d.route.fillna("none")
    return d


def fig_knockout():
    """Hiding one entry of the given state from one route of later tokens (3 swaps, from layer 0)."""
    conds = [("none", "none", -1, "no knockout", "o", "white"),
             ("source", "steps", 0, "queried entry hidden from swap steps", "s", C["muted"]),
             ("source", "readout", 0, "queried entry hidden from read-out", "o", None),
             ("target", "readout", 0, "correct entry hidden from read-out", "X", C["ink"])]
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.2), sharey=True)
    for i, (m, f, cond, label) in enumerate(P3C):
        d = p3c(m, f)
        x = d[(d.cond == cond) & (d.family == "noncancel3")]
        t = x.groupby(["cell", "route", "layer"])[["correct", "capture"]].mean()
        for ax, col, colour in ((axes[0], "correct", C["correct"]), (axes[1], "capture", C["stale"])):
            v = {c[3]: t.loc[(c[0], c[1], c[2]), col] for c in conds}
            ax.plot([v["no knockout"], v["queried entry hidden from read-out"]], [i, i], color=colour, lw=1.2, alpha=0.6)
            for c in conds:
                fc = c[5] if c[5] is not None else colour
                ax.plot(v[c[3]], i, c[4], ms=4.6 if c[4] != "X" else 4.2, mfc=fc, mec=colour if c[4] != "X" else C["ink"],
                        mew=0.8, zorder=3)
    axes[0].axvline(CHANCE, color=C["muted"], lw=0.6, ls=(0, (2, 2)))
    axes[0].set_xlabel("accuracy")
    axes[1].set_xlabel("stale answers (original colour)")
    axes[0].set_xlim(-0.02, 0.6)
    axes[1].set_xlim(-0.03, 1.0)
    for ax in axes:
        ax.grid(axis="x", color="#eeeeee", lw=0.5)
    axes[0].set_yticks(range(len(P3C)), [p[3] for p in P3C])
    axes[0].set_ylim(len(P3C) - 0.4, -0.6)
    h = [plt.Line2D([], [], marker=c[4], ls="", mfc=(c[5] if c[5] is not None else C["ink"]), mec=C["ink"], ms=4.5,
                    label=c[3]) for c in conds]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.55, 1.07), columnspacing=1.2)
    save(fig, "fig_knockout")


def fig_timing():
    """From which layer does hiding an entry or the steps from the read-out stop mattering? Code answers (P3c/P3f) and
    colour-word answers (P3c colour mode, P11b), same items."""
    rows = [("internvl3.5-8b", "", "L_txt_labelled", "InternVL · text", 36),
            ("internvl3.5-8b", "", "A_img_grid", "InternVL · image", 36),
            ("qwen2.5-vl-7b", "", "L_txt_labelled", "Qwen-7B · text", 28),
            ("gemma3-27b-4bit", "", "L_txt_labelled", "Gemma · text", 62),
            ("gemma3-27b-4bit", "", "A_img_grid", "Gemma · image", 62),
            ("internvl3.5-8b", "_colour", "L_txt_labelled", "InternVL · text", 36),
            ("qwen2.5-vl-7b", "_colour", "L_txt_labelled", "Qwen-7B · text", 28)]
    fig, axes = plt.subplots(1, len(rows), figsize=(COL2, 1.52), sharey=True,
                             gridspec_kw={"wspace": 0.18, "width_ratios": [1] * 5 + [1] * 2})
    for ax, (m, mode, cond, label, nl) in zip(axes, rows):
        d = p3c(m, f"p3c_knockout{mode}")
        x = d[(d.cond == cond) & d.route.isin(["readout", "none"])]
        t = x.groupby(["cell", "layer"])[["correct", "capture"]].mean()
        L = sorted(x.layer[x.layer >= 0].unique())
        ticks = set(L)
        acc = [t.loc[("target", l), "correct"] / t.loc[("none", -1), "correct"] for l in L]
        st = [t.loc[("source", l), "capture"] / t.loc[("none", -1), "capture"] for l in L]
        ax.plot(L, acc, "-o", color=C["correct"], lw=1.2, ms=3)
        ax.plot(L, st, "--o", color=C["stale"], lw=1.2, ms=3, mfc="white")
        pf = f"results/{m}/p3f_pointer{mode}.jsonl"
        if os.path.exists(pf):   # P3f / P11b: the swap steps hidden from the read-out
            q = load(pf)
            q = q[q.cond == cond]
            q["layer"] = q.layer.fillna(-1).astype(int)
            tq = q.groupby(["keyset", "layer"]).correct.mean()
            Lq = sorted(q.layer[q.layer >= 0].unique())
            if len(Lq) and ("none", -1) in tq.index:
                ax.plot(Lq, [tq[("steps", l)] / tq[("none", -1)] for l in Lq], "-s", color=C["ink"], lw=1.2, ms=2.8)
                ticks |= set(Lq)
        ax.set_title(label, loc="left", fontsize=7)
        ax.set_xticks(sorted(ticks))
        ax.tick_params(axis="x", labelsize=6)
        ax.set_xlim(-nl * 0.05, nl * 0.8)
        ax.set_xlabel(f"from layer (of {nl})", fontsize=6.6)
        ax.set_ylim(-0.04, 1.15)
        ax.grid(axis="y", color="#eeeeee", lw=0.5)
        if mode:
            ax.set_facecolor("#f6f6f6")
    axes[0].set_ylabel("rate kept\n(vs no knockout)")
    fig.text(0.075, 1.0, "code answers", fontsize=7, fontweight="bold", va="bottom")
    fig.text(0.735, 1.0, "colour-word answers", fontsize=7, fontweight="bold", va="bottom")
    h = [plt.Line2D([], [], color=C["correct"], marker="o", ms=3, lw=1.2, label="accuracy, correct entry hidden"),
         plt.Line2D([], [], color=C["stale"], marker="o", ms=3, mfc="white", ls="--", lw=1.2,
                    label="stale answers, queried entry hidden"),
         plt.Line2D([], [], color=C["ink"], marker="s", ms=2.8, lw=1.2, label="accuracy, swap steps hidden (all from the read-out)")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.2), fontsize=6.3)
    save(fig, "fig_timing")


def fig_written():
    """Silent vs written reasoning on the same 3-swap items: stale share and accuracy per model and format."""
    models = [("internvl3.5-8b", "InternVL3.5-8B"), ("qwen2.5-vl-7b", "Qwen2.5-VL-7B"), ("gemma3-27b-4bit", "Gemma-3-27B")]
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 1.8), sharey=True)
    for ax, (m, name) in zip(axes, models):
        c = load(f"results/{m}/p5b_cot_labelled.jsonl")
        s = load(f"results/{m}/p1_labelled.jsonl")
        s = s[s["mode"] == "code"]
        key = lambda z: z.grid.astype(str) + "|" + z.q.astype(str) + "|" + z.seq.astype(str) + "|" + z.cond
        c["k"], s["k"] = key(c), key(s)
        mm = c.merge(s[["k", "correct", "capture"]], on="k", suffixes=("_cot", "_silent"))
        mm = mm[mm.family == "noncancel3"]
        for cond, off in (("L_txt_labelled", 0), ("A_img_grid", 1)):
            z = mm[mm.cond == cond]
            for col, colour, mk in (("capture", C["stale"], "o"), ("correct", C["correct"], "s")):
                a, b = z[f"{col}_silent"].mean(), z[f"{col}_cot"].mean()
                xs = [off * 2.4, off * 2.4 + 1]
                ax.plot(xs, [a, b], "-", color=colour, lw=1.1, marker=mk, ms=3.2, mfc=colour if cond == "L_txt_labelled" else "white")
        ax.set_xticks([0, 1, 2.4, 3.4], ["silent", "written", "silent", "written"])
        ax.text(0.5, 1.03, "labelled text", ha="center", fontsize=6.5, color=C["L_txt_labelled"])
        ax.text(2.9, 1.03, "image", ha="center", fontsize=6.5, color=C["A_img_grid"])
        ax.set_title(name, loc="left", pad=10)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", color="#eeeeee", lw=0.5)
    axes[0].set_ylabel("share of answers, 3 swaps")
    g = json.load(open("results/cot_written_grid.json"))["gemma3-27b-4bit"]
    axes[2].text(3.45, 0.93, f"{g['stale_with_correct_written_grid']} of {g['stale']} stale written answers\n"
                 "follow a correct written grid", fontsize=5.8, ha="right", va="top", color=C["ink"])
    h = [plt.Line2D([], [], color=C["stale"], marker="o", lw=1.1, ms=3.2, label="stale answers"),
         plt.Line2D([], [], color=C["correct"], marker="s", lw=1.1, ms=3.2, label="accuracy")]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.1))
    save(fig, "fig_written")


def _grid_boot(df_base, df_ko, col="capture", seed=1, n=4000):
    """Paired grid bootstrap of rate(base) - rate(knockout) over the base grids."""
    gr = np.array(sorted(df_base.grid.unique()))
    W = np.vstack([np.ones(len(gr)), np.random.default_rng(seed).multinomial(len(gr), [1 / len(gr)] * len(gr), n)])
    rate = lambda df: (W @ df.groupby("grid")[col].sum().reindex(gr, fill_value=0).to_numpy()) / (
        W @ df.groupby("grid").size().reindex(gr, fill_value=0).to_numpy())
    return rate(df_base) - rate(df_ko)


def fig_heads(model="internvl3.5-8b", title="InternVL3.5-8B"):
    """Lookup heads: the same heads read text lines and image patches, and knocking them out works across modalities."""
    hs = json.load(open(f"results/{model}/p3e_head_scores.json"))
    T, I = np.array(hs["L_txt_labelled"]["lookup"]), np.array(hs["A_img_grid"]["lookup"])
    nl, nh = T.shape
    tt, ti = set(np.argsort(-T, axis=None)[:16]), set(np.argsort(-I, axis=None)[:16])
    shared = tt & ti
    fig = plt.figure(figsize=(COL2, 2.15))
    gs = fig.add_gridspec(1, 7, width_ratios=[0.85, 0.85, 0.05, 0.3, 1.0, 0.22, 1.15], wspace=0.55)
    vmax = max(T.max(), I.max())
    for j, (M, name) in enumerate(((T, "labelled text"), (I, "image"))):
        ax = fig.add_subplot(gs[j])
        im = ax.imshow(M, aspect="auto", cmap="Blues", vmin=0, vmax=vmax, origin="upper", interpolation="nearest")
        for x in shared:
            l, h = divmod(int(x), nh)
            ax.plot(h, l, "o", ms=3.4, mfc="none", mec=C["stale"], mew=0.8)
        ax.set_title(f"({'ab'[j]}) {name}", loc="left")
        ax.set_xlabel("head")
        if j == 0:
            ax.set_ylabel("layer")
        ax.set_xticks([0, nh // 2, nh - 1])
        ax.set_yticks([0, nl // 2, nl - 1])
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[2]))
    cb.set_label("attention", fontsize=6.2, labelpad=1)
    cb.ax.tick_params(labelsize=6)
    ax = fig.add_subplot(gs[4])
    ax.scatter(T.ravel(), I.ravel(), s=3, color=C["muted"], alpha=0.5, lw=0)
    sh = np.array(sorted(shared))
    ax.scatter(T.ravel()[sh], I.ravel()[sh], s=9, color=C["stale"], lw=0, label="top-16 in both")
    from scipy.stats import spearmanr
    rho = spearmanr(T.ravel(), I.ravel()).correlation
    ax.set_xscale("log")
    ax.set_yscale("log")
    for a in (ax.xaxis, ax.yaxis):   # one label per decade, whatever the range
        a.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=12))
        a.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.tick_params(labelsize=6)
    ax.set_xlabel("head score, labelled text")
    ax.set_ylabel("head score, image")
    ax.set_title(f"(c) ρ = {rho:.2f}", loc="left")
    ax.legend(labels=[f"top-16 in both ({len(shared)}/16)"], handles=[ax.collections[1]], loc="lower right",
              frameon=False, handletextpad=0.2, fontsize=5.8)
    # (d) dose-response of the head-specific knockout
    meta = pd.read_json(f"results/{model}/p3e_items.jsonl", lines=True)
    ko = load(f"results/{model}/p3e_knockout.jsonl")
    tr = load(f"results/{model}/p3e_transfer.jsonl")
    ax = fig.add_subplot(gs[6])
    for cond, mk in (("L_txt_labelled", "o"), ("A_img_grid", "s")):
        base = meta[(meta.cond == cond) & (meta.split == "eval") & (meta.family == "noncancel3")]
        k_ = ko[(ko.cond == cond) & (ko.family == "noncancel3")]
        t_ = tr[(tr.cond == cond) & (tr.family == "noncancel3")]
        ks = sorted(k_.k.dropna().unique())
        allv = _grid_boot(base, k_[k_.kind == "all"])[0]
        ax.axhline(allv, color=C[cond], lw=0.6, ls=(0, (3, 2)))
        for kind, df, colour, ls in (("top", k_, C[cond], "-"), ("rand", k_, C["muted"], ":"), ("transfer", t_, C[cond], "--")):
            kk = sorted(df[df.kind == kind].k.unique()) if kind == "transfer" else ks
            v = [_grid_boot(base, df[(df.kind == kind) & (df.k == k)]) for k in kk]
            e = [x[0] for x in v]
            lo = [np.percentile(x[1:], 2.5) for x in v]
            hi = [np.percentile(x[1:], 97.5) for x in v]
            ax.errorbar(kk, e, yerr=[np.subtract(e, lo), np.subtract(hi, e)], color=colour, ls=ls, marker=mk, ms=3,
                        lw=1.0, capsize=1.5, elinewidth=0.6, mfc=colour if kind != "transfer" else "white")
    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 16, 64], ["4", "16", "64"])
    ax.set_xlabel("heads knocked out (k)")
    ax.set_ylabel("stale answers removed", labelpad=1)
    ax.set_title("(d) head knockout", loc="left")
    ax.grid(axis="y", color="#eeeeee", lw=0.5)
    h = [plt.Line2D([], [], color=C["ink"], ls="-", lw=1, label="own top heads"),
         plt.Line2D([], [], color=C["ink"], ls="--", lw=1, marker="o", mfc="white", ms=3, label="other modality's heads"),
         plt.Line2D([], [], color=C["muted"], ls=":", lw=1, label="random heads"),
         plt.Line2D([], [], color=C["ink"], ls=(0, (3, 2)), lw=0.6, label="all heads"),
         plt.Line2D([], [], color=C["L_txt_labelled"], marker="o", ls="", ms=3, label="labelled-text targets"),
         plt.Line2D([], [], color=C["A_img_grid"], marker="s", ls="", ms=3, label="image targets")]
    fig.legend(handles=h, loc="upper center", ncol=6, frameon=False, fontsize=6, handlelength=1.8,
               bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(title, x=0.02, ha="left", fontsize=8.5, y=1.04)
    save(fig, f"fig_heads_{model.split('-')[0].replace('.', '')}")


def fig_mechanism():
    """Overview: the given state is read at question time; the swap steps only choose which original entry to read."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
    d = p3c("internvl3.5-8b", "p3c_knockout")
    x = d[(d.cond == "L_txt_labelled") & (d.family == "noncancel3")]
    t = x.groupby(["cell", "route", "layer"])[["correct", "capture"]].mean()
    none, qko, tko = t.loc[("none", "none", -1)], t.loc[("source", "readout", 0)], t.loc[("target", "readout", 0)]
    f = load("results/internvl3.5-8b/p3f_pointer.jsonl")
    f = f[(f.cond == "L_txt_labelled") & (f.family == "noncancel3")]
    f["layer"] = f.layer.fillna(-1).astype(int)
    sko = f[(f.keyset == "steps") & (f.layer == 0)][["correct", "capture"]].mean()
    hs = json.load(open("results/internvl3.5-8b/p3e_head_scores.json"))
    from scipy.stats import spearmanr
    rho = spearmanr(np.ravel(hs["L_txt_labelled"]["lookup"]), np.ravel(hs["A_img_grid"]["lookup"])).correlation

    fig = plt.figure(figsize=(COL2, 2.0))
    gsm = fig.add_gridspec(1, 2, width_ratios=[2.6, 1.0], wspace=0.2)
    ax = fig.add_subplot(gsm[0])
    ax.set_xlim(0, 78)
    ax.set_ylim(0, 40)
    ax.axis("off")
    names = ["red", "yellow", "blue", "black", "pink", "brown", "purple", "green", "orange"]
    cols = {"red": "#d7263d", "yellow": "#f2c80f", "blue": "#2f6fdb", "black": "#1d1d1f", "pink": "#f28ab2",
            "brown": "#8b5a2b", "purple": "#7b3fbf", "green": "#2e9e44", "orange": "#f08a24"}
    y0, w = 27, 2.9
    for i_, n in enumerate(names):
        ax.add_patch(Rectangle((1 + i_ * w, y0), w - 0.4, 4.0, color=cols[n], ec="white", lw=0.5))
    for k_, colour in ((1, C["stale"]), (7, C["correct"])):
        ax.add_patch(Rectangle((1 + k_ * w - 0.35, y0 - 0.35), w + 0.3, 4.7, fill=False, ec=colour, lw=1.2))
    ax.text(14, y0 + 8.2, "given state (text lines or image patches)", ha="center", fontsize=6.4)
    ax.text(1 + 1 * w + 1.2, y0 + 4.9, "queried", ha="center", fontsize=5.4, color=C["stale"])
    ax.text(1 + 7 * w + 1.2, y0 + 4.9, "source", ha="center", fontsize=5.4, color=C["correct"])
    ax.add_patch(FancyBboxPatch((31, y0), 19, 4.0, boxstyle="round,pad=0.3", fc="#f2f2f2", ec="#bdbdbd", lw=0.6))
    ax.text(40.5, y0 + 2.0, "TL⇄TM, TM⇄BM, TL⇄BM", ha="center", va="center", fontsize=6.0)
    ax.text(40.5, y0 + 8.2, "swap steps", ha="center", fontsize=6.4)
    ax.add_patch(FancyBboxPatch((56, y0), 19, 4.0, boxstyle="round,pad=0.3", fc="#f2f2f2", ec="#bdbdbd", lw=0.6))
    ax.text(65.5, y0 + 2.0, "colour now at top-middle?", ha="center", va="center", fontsize=6.0)
    ax.text(65.5, y0 + 8.2, "question", ha="center", fontsize=6.4)

    def arc(x1, x2, colour, rad, lw=1.3, ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y0 - 0.5), (x2, y0 - 0.5), connectionstyle=f"arc3,rad={rad}",
                                     arrowstyle="-|>", mutation_scale=7, color=colour, lw=lw, ls=ls))
    arc(1 + 1 * w + 1.2, 61, C["stale"], 0.22)
    arc(1 + 7 * w + 1.2, 64, C["correct"], 0.25)
    arc(40.5, 69, C["ink"], 0.55, lw=1.0, ls="--")
    ax.text(1, 10.5, f"stage 1 (layers ~¼–½, solid): the question fetches entries of the ORIGINAL state through lookup\n"
            f"heads shared by text and image (ρ = {rho:.2f}; the other modality's heads work as well as the own)",
            fontsize=5.7, ha="left", va="center", color=C["ink"])
    ax.text(1, 3.4, "stage 2 (layers ~½–¾, dashed): the swap steps decide which entry wins; without them the\n"
            "queried cell's own entry wins: a stale answer", fontsize=5.7, ha="left", va="center", color=C["ink"])
    bx = fig.add_subplot(gsm[1])
    rows = [("nothing", none), ("queried entry", qko), ("correct entry", tko), ("swap steps", sko)]
    for i_, (lab, v) in enumerate(rows):
        bx.barh(i_ - 0.18, v["correct"], height=0.34, color=C["correct"])
        bx.barh(i_ + 0.18, v["capture"], height=0.34, color=C["stale"])
        bx.text(v["correct"] + 0.02, i_ - 0.18, f"{v['correct']:.2f}", va="center", fontsize=5.4)
        bx.text(v["capture"] + 0.02, i_ + 0.18, f"{v['capture']:.2f}", va="center", fontsize=5.4)
    bx.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=5.8)
    bx.set_ylim(len(rows) - 0.45, -0.55)
    bx.set_xlim(0, 1.18)
    bx.set_xticks([0, 0.5, 1])
    bx.tick_params(axis="x", labelsize=6)
    bx.set_title("hidden from the question:", loc="left", fontsize=6.2)
    bx.set_xlabel("InternVL · labelled text · 3 swaps", fontsize=5.8)
    bx.legend(handles=[Rectangle((0, 0), 1, 1, color=C["correct"]), Rectangle((0, 0), 1, 1, color=C["stale"])],
              labels=["correct", "stale"], loc="center right", frameon=False, fontsize=5.6, handlelength=0.8,
              bbox_to_anchor=(1.03, 0.64))
    save(fig, "fig_mechanism")


def _p12_effects(m):
    """Per-row effects of the P12 patches (as analysis section p12): hit of each prediction minus the no-patch hit."""
    import random as _r
    from gridsim.grid import make_codebook
    path = f"results/{m}/p12_address.jsonl"
    if not os.path.exists(path):
        return None
    d = pd.read_json(path, lines=True).drop_duplicates("id", keep="last")
    d = d[d.family != "source"]
    key = ["mode", "cond", "family", "grid", "q", "src"]
    base = d[d.stype == "none"].set_index(key)[["pred", "top"]].rename(columns={"pred": "b_pred", "top": "b_top"})
    x = d[d.stype != "none"].join(base, on=key)
    x["layer"] = x.layer.astype(int)
    cbs = {g: make_codebook(_r.Random(f"code-{g}"))[0] for g in x.grid.unique()}
    x["letter_key"] = [None if not isinstance(l, str) else {v: c for c, v in cbs[g].items()}.get(l, "x:" + l)
                       for l, g in zip(x.letter, x.grid)]
    for p, k in (("address", "address"), ("content", "content"), ("index", "index"), ("letter", "letter_key")):
        kv = x[k].where(x[k].notna(), None)
        isx = kv.astype(str).str.startswith("x:")
        h = kv.notna() & np.where(isx, x.top == kv, x.pred == kv)
        b = kv.notna() & np.where(isx, x.b_top == kv, x.b_pred == kv)
        x[f"e_{p}"] = h.astype(float) - b.astype(float)
    x["e_acc"] = x.correct.astype(float) - (x.b_pred == x.target).astype(float)
    x["e_stale"] = x.stale.astype(float) - (x.b_pred == x.orig).astype(float)
    ks = lambda r: [r["address"], r["content"]] + ([r["index"], r["letter_key"]] if r["mode"] == "code" else [])
    x["dset"] = [len(set(ks(r))) == len(ks(r)) for _, r in x.iterrows()]
    return x


def _band(z, col, n=1000, seed=0):
    grids = np.array(sorted(z.grid.unique()))
    gi = z.grid.map({g: i for i, g in enumerate(grids)}).to_numpy()
    s = np.bincount(gi, weights=z[col].to_numpy(float), minlength=len(grids))
    c = np.bincount(gi, minlength=len(grids)).astype(float)
    w = np.random.default_rng(seed).multinomial(len(grids), [1 / len(grids)] * len(grids), size=n)
    v = (w @ s) / np.maximum(w @ c, 1e-9)
    return s.sum() / c.sum(), np.percentile(v, 2.5), np.percentile(v, 97.5)


def fig_p12(mode="code"):
    """P12: what the question carries. Effects of patching the question positions from another item, by depth.
    mode="code": main figure, columns (a) another cell, code answers (address vs letter); (b) another cell, colour words
    (address vs colour); (c) own cell unmoved (stale); (d) correct cell into 3-swap items (accuracy, stale).
    mode="colour": supplement, the four source types with colour words. Drawn at the printed width (full text width);
    colour = outcome (address blue, source's colour plum, source's letter grey, stale orange, accuracy aqua),
    line style = target format."""
    import figures.style as ST
    ST.apply()
    rows = [("internvl3.5-8b", "InternVL3.5-8B"), ("gemma3-27b-4bit", "Gemma-3-27B"), ("qwen2.5-vl-7b", "Qwen2.5-VL-7B"),
            ("qwen2.5-vl-32b-4bit", "Qwen2.5-VL-32B")]
    data = [(m, lab, _p12_effects(m)) for m, lab in rows]
    data = [(m, lab, x) for m, lab, x in data if x is not None and (x["mode"] == "code").any()]
    if mode == "code":
        cols = [("code", "diff", "minimal", "(a) another cell, code answers"), ("colour", "diff", "minimal", "(b) another cell, colour words"),
                ("code", "self", "minimal", "(c) source's cell unmoved"), ("code", "same", "noncancel3", "(d) correct cell into 3 swaps")]
    else:
        cols = [("colour", "diff", "minimal", "(a) another cell"), ("colour", "xdiff", "minimal", "(b) same, source in other format"),
                ("colour", "self", "minimal", "(c) source's cell unmoved"), ("colour", "same", "noncancel3", "(d) correct cell, into 3 swaps")]
        data = [(m, lab, x) for m, lab, x in data if (x["mode"] == "colour").any()]
    E = ST.SEM
    fig, axes = plt.subplots(len(data), len(cols), figsize=(ST.TEXTW, (0.56 if len(data) > 2 else 0.72) * len(data) + 0.42), sharex=True, sharey=True,
                             squeeze=False, gridspec_kw={"wspace": 0.06, "hspace": 0.14})
    short = {"internvl3.5-8b": "InternVL", "gemma3-27b-4bit": "Gemma", "qwen2.5-vl-7b": "Qwen 7B", "qwen2.5-vl-32b-4bit": "Qwen 32B"}
    LS = {"L_txt_labelled": "-", "A_img_grid": (0, (3, 1.5))}
    for r, (m, lab, x) in enumerate(data):
        for c, (md, st, fam, title) in enumerate(cols):
            ax = axes[r][c]
            ax.axvspan(0.5, 0.9, color=E["band"], zorder=-2, lw=0)
            ax.axhline(0, color=E["rule"], lw=0.6, zorder=-1)
            z0 = x[(x["mode"] == md) & (x.stype == st) & (x.family == fam)]
            if z0.empty:
                ax.text(0.5, 0.0, "not run", ha="center", va="center", fontsize=6.5, color=E["muted"])
            for cond in ("L_txt_labelled", "A_img_grid"):
                z = z0[z0.cond == cond]
                if z.empty:
                    continue
                L = sorted(z.layer.unique())
                nl = int(z.n_layers.iloc[0])
                xs = [l / nl for l in L]
                if st in ("diff", "xdiff"):
                    lines = [("e_address", E["address"]), ("e_content", E["value"])] + ([("e_letter", E["letter"])] if md == "code" else [])
                    zz = z[z.dset]
                elif st == "self":
                    lines, zz = [("e_stale", E["stale"])], z
                else:
                    lines, zz = [("e_acc", E["correct"]), ("e_stale", E["stale"])], z
                for col, colr in lines:
                    est = [_band(zz[zz.layer == l], col) for l in L]
                    lw = 1.5 if col in ("e_address", "e_stale", "e_acc") else 1.0
                    ax.plot(xs, [e[0] for e in est], ls=LS[cond], color=colr, lw=lw, solid_capstyle="round")
                    if cond == "L_txt_labelled":
                        ax.fill_between(xs, [e[1] for e in est], [e[2] for e in est], color=colr, alpha=0.14, lw=0)
            if r == 0:
                ax.set_title(title, fontsize=7.2)
            if c == 0:
                ax.set_ylabel(short[m], fontsize=7.2, labelpad=1)
            ax.set_ylim(-1.05, 1.05)
            ax.set_yticks([-1, 0, 1], ["$-$1", "0", "+1"], fontsize=6.4)
            ax.set_xticks([0, 0.5, 1.0], ["0", ".5", "1"])
    H = fig.get_figheight()
    fig.supxlabel("depth of the patched layer (fraction of layers; shaded: registered window)", fontsize=7.2, y=0.02 / H)
    fig.text(0.012, 0.5, "change in share of answers", rotation=90, va="center", ha="left", fontsize=7.2)
    h = [plt.Line2D([], [], color=E["address"], lw=1.5, label="address: target's own colour in the source's answer cell"),
         plt.Line2D([], [], color=E["value"], lw=1.0, label="source's colour"),
         plt.Line2D([], [], color=E["letter"], lw=1.0, label="source's code letter"),
         plt.Line2D([], [], color=E["stale"], lw=1.5, label="stale answers"),
         plt.Line2D([], [], color=E["correct"], lw=1.5, label="accuracy"),
         plt.Line2D([], [], color="#555555", lw=1.0, ls="-", label="labelled-text targets"),
         plt.Line2D([], [], color="#555555", lw=1.0, ls=(0, (3, 1.5)), label="image targets")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.93), handlelength=1.8, columnspacing=1.0)
    fig.subplots_adjust(top=1 - 0.45 / H, bottom=0.34 / H)
    save(fig, f"fig_p12_{mode}")

FIGS = {"p12": fig_p12, "p12colour": lambda: fig_p12("colour"), "signflip": fig_signflip, "operations": fig_operations, "knockout": fig_knockout, "timing": fig_timing,
        "written": fig_written, "heads": fig_heads, "heads_gemma": lambda: fig_heads("gemma3-27b-4bit", "Gemma-3-27B"),
        "paint": fig_paint, "order": fig_order, "photo": fig_photo, "mechanism": fig_mechanism}
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for n in (sys.argv[1:] or FIGS):
        FIGS[n]()
