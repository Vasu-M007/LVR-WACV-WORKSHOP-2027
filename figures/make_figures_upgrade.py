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
    R = json.load(open("results/p22_registered.json"))
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 1.75), gridspec_kw=dict(width_ratios=[1.6, 1.0], wspace=0.35))
    ax = axs[0]
    keys = [("B_sep", "two separate\nquestions"), ("J2f", "one response,\ntwo fields"), ("JX", "two fields,\nexplicit"),
            ("J9", "one tile\ncode")]
    w = 0.19
    for j, (m, name) in enumerate(MODELS):
        r = R.get(f"{m}|L")
        if not r:
            continue
        vals = [(r[f"S2cs:{k}"] + r[f"S2sc:{k}"]) / 2 for k, _ in keys]
        ax.bar([i + (j - 1.5) * w for i in range(len(keys))], vals, width=w, color=COLS[m], label=name)
    ax.set_xticks(range(len(keys)), [k[1] for k in keys], fontsize=6.4)
    ax.set_ylabel("both features right\n(split copies, labelled text)", fontsize=6.4)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=5.8, ncol=2, loc="upper right")
    ax = axs[1]
    rows = [("Δ2: separate − two fields", "Delta2"), ("Δ1: two fields − tile code", "Delta1"),
            ("object carry-over K", "K_split")]
    for i, (lab, key) in enumerate(rows):
        for j, (m, name) in enumerate(MODELS):
            r = R.get(f"{m}|L")
            if r:
                point(ax, i + (j - 1.5) * 0.15, r[key], m)
    ax.axvline(0, color="#999999", lw=0.6)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=6.4)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlabel("contrast (interval: registered level)", fontsize=6.4)
    save(fig, "fig_joint")


if __name__ == "__main__":
    want = sys.argv[1:] or ["transfer", "joint"]
    if "transfer" in want:
        fig_transfer()
    if "joint" in want:
        fig_joint()
