"""Paper figures, generated from the result files (no hand-entered numbers). Writes figures/*.pdf (vector) and *.png.

Usage: python figures/make_figures.py [names...]   (default: all available)
Figures: signflip, operations, knockout, timing, written (and heads once P3e exists)."""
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
    """Accuracy and stale share against the number of swaps (endpoint fixed), per model and state format."""
    fams, xs = ["minimal", "noncancel3", "noncancel5"], [1, 3, 5]
    fig, axes = plt.subplots(2, 4, figsize=(COL2, 2.75), sharex=True, sharey="row")
    for j, (m, name) in enumerate(MODELS):
        d = load(f"results/{m}/p1_labelled.jsonl")
        d = d[d["mode"] == "code"]
        B = Boot(d)
        for cond in ("A_img_grid", "B_txt_rows", "L_txt_labelled"):
            for r, col in enumerate(("correct", "capture")):
                vals = [ci(B.rate(cond, [f], col)) for f in fams]
                e = [v[0] for v in vals]
                axes[r, j].fill_between(xs, [v[1] for v in vals], [v[2] for v in vals], color=C[cond], alpha=0.15, lw=0)
                axes[r, j].plot(xs, e, "-o", color=C[cond], ms=2.8, lw=1.2, label=FMT[cond])
        axes[0, j].axhline(CHANCE, color=C["muted"], lw=0.6, ls=(0, (2, 2)))
        axes[0, j].set_title(name, loc="left")
        axes[1, j].set_xlabel("swaps (same net change)")
        for r in range(2):
            axes[r, j].set_ylim(0, 1)
            axes[r, j].set_xticks(xs)
            axes[r, j].grid(axis="y", color="#eeeeee", lw=0.5)
    axes[0, 0].set_ylabel("accuracy")
    axes[1, 0].set_ylabel("stale answers\n(original colour)")
    hs, ls_ = axes[0, 3].get_legend_handles_labels()
    hs.append(plt.Line2D([], [], color=C["muted"], lw=0.6, ls=(0, (2, 2))))
    ls_.append("chance (1/9)")
    axes[0, 3].legend(hs, ls_, loc="upper right", frameon=False, handlelength=1.4)
    save(fig, "fig_operations")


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
             ("source", "readout", 0, "queried entry hidden from question", "o", None),
             ("target", "readout", 0, "correct entry hidden from question", "X", C["ink"])]
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.2), sharey=True)
    for i, (m, f, cond, label) in enumerate(P3C):
        d = p3c(m, f)
        x = d[(d.cond == cond) & (d.family == "noncancel3")]
        t = x.groupby(["cell", "route", "layer"])[["correct", "capture"]].mean()
        for ax, col, colour in ((axes[0], "correct", C["correct"]), (axes[1], "capture", C["stale"])):
            v = {c[3]: t.loc[(c[0], c[1], c[2]), col] for c in conds}
            ax.plot([v["no knockout"], v["queried entry hidden from question"]], [i, i], color=colour, lw=1.2, alpha=0.6)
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
    """From which layer does hiding an entry from the question stop mattering? Correct and stale are fetched together."""
    rows = [("internvl3.5-8b", "p3c_knockout", "L_txt_labelled", "InternVL · labelled", 36),
            ("internvl3.5-8b", "p3c_knockout", "A_img_grid", "InternVL · image", 36),
            ("qwen2.5-vl-7b", "p3c_knockout", "L_txt_labelled", "Qwen-7B · labelled", 28),
            ("gemma3-27b-4bit", "p3c_knockout", "L_txt_labelled", "Gemma · labelled", 62),
            ("gemma3-27b-4bit", "p3c_knockout", "A_img_grid", "Gemma · image", 62)]
    fig, axes = plt.subplots(1, len(rows), figsize=(COL2, 1.55), sharey=True)
    for ax, (m, f, cond, label, nl) in zip(axes, rows):
        d = p3c(m, f)
        x = d[(d.cond == cond) & d.route.isin(["readout", "none"])]
        t = x.groupby(["cell", "layer"])[["correct", "capture"]].mean()
        L = sorted(x.layer[x.layer >= 0].unique())
        acc = [t.loc[("target", l), "correct"] / t.loc[("none", -1), "correct"] for l in L]
        st = [t.loc[("source", l), "capture"] / t.loc[("none", -1), "capture"] for l in L]
        ax.plot(L, acc, "-o", color=C["correct"], lw=1.2, ms=3)
        ax.plot(L, st, "--o", color=C["stale"], lw=1.2, ms=3, mfc="white")
        ax.set_title(label, loc="left", fontsize=7.5)
        ax.set_xticks(L)
        ax.set_xlim(-nl * 0.05, nl * 0.8)
        ax.set_xlabel(f"from layer (of {nl})")
        ax.set_ylim(-0.04, 1.15)
        ax.grid(axis="y", color="#eeeeee", lw=0.5)
    axes[0].set_ylabel("rate kept\n(vs no knockout)")
    h = [plt.Line2D([], [], color=C["correct"], marker="o", ms=3, lw=1.2, label="accuracy, correct entry hidden from question"),
         plt.Line2D([], [], color=C["stale"], marker="o", ms=3, mfc="white", ls="--", lw=1.2,
                    label="stale answers, queried entry hidden from question")]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.12))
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


FIGS = {"signflip": fig_signflip, "operations": fig_operations, "knockout": fig_knockout, "timing": fig_timing,
        "written": fig_written}
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for n in (sys.argv[1:] or FIGS):
        FIGS[n]()
