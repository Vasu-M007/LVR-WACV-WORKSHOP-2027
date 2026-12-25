"""Figs. 2 to 5 of the PRL paper, from prl_numbers.json and the experiment renderers.
Usage (repository root): PYTHONPATH=$PWD .venv/bin/python paper/prl/scripts/make_figs.py [stale|patch|where|over]"""
import json, sys, types
sys.path.insert(0, "paper/prl/scripts")
from style import *
N = json.load(open("paper/prl/scripts/prl_numbers.json")); OUT = "paper/prl/figs/"


def stale():
    fig, axes = plt.subplots(1, 4, figsize=(COL, 1.42), sharey=True)
    S = [("text", INK, "-", "o"), ("image", STALE, (0, (3.5, 1.4)), "s")]
    for ax, (m, name) in zip(axes, MODELS):
        ax.axhline(1 / 9, color=GREY, lw=0.6, ls=(0, (1, 1.6)), zorder=0)
        for f, c, ls, mk in S:
            v = [N[f"P1|{m}|{f}|stale|{k}"] for k in (1, 3, 5)]
            ax.errorbar([1, 3, 5], [a[0] for a in v], yerr=[[a[0] - a[1] for a in v], [a[2] - a[0] for a in v]], color=c, ls=ls, marker=mk, ms=3, lw=1.1, elinewidth=0.7, mew=0)
            r = N[f"P8|{m}|{f}|repaints"]
            if r: ax.plot([2.75 if f == "text" else 3.25], [r[0] if isinstance(r, list) else r], marker=mk, ms=3.6, mfc="white", mec=c, mew=0.8, ls="none")
        ax.set_title(name, pad=3); ax.set_xticks([1, 3, 5]); ax.set_xlim(0.3, 5.7); ax.set_ylim(-0.03, 1); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    axes[0].set_ylabel("Share of stale answers", labelpad=2)
    h = [plt.Line2D([], [], color=c, ls=ls, marker=mk, ms=3, lw=1.1, mew=0, label=f"swaps, {f}") for f, c, ls, mk in S]
    h += [plt.Line2D([], [], color=c, ls="none", marker=mk, ms=3.6, mfc="white", mec=c, mew=0.8, label=f"repaints, {f}") for f, c, ls, mk in S]
    fig.subplots_adjust(left=0.125, right=0.995, top=0.74, bottom=0.215, wspace=0.14)
    fig.text(0.56, 0.01, "Number of operations", ha="center", va="bottom")
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.505, 1.03), handlelength=1.45, columnspacing=0.75, handletextpad=0.3, borderpad=0, fontsize=7.5)
    fig.savefig(OUT + "fig2.pdf"); plt.close(fig)


def patch():
    L3 = [("addr", ADDR, "-", "o", "address"), ("cont", VALUE, (0, (4, 1.3)), "s", "source's color"), ("code", "#555555", (0, (1, 1.1)), "^", "source's letter")]
    fig, A = plt.subplots(2, 4, figsize=(COL, 2.35), sharex=True, sharey=True)
    for r, fmt in enumerate(("text", "image")):
        for ax, (m, name) in zip(A[r], MODELS):
            ax.axvspan(0.5, 0.9, color=BAND, lw=0, zorder=-3); ax.axhline(0, color="#AAAAAA", lw=0.5, zorder=-2)
            ls_ = sorted(int(k.rsplit("|", 1)[1]) for k in N if k.startswith(f"P12|{m}|{fmt}|addr|"))
            if not ls_: ax.text(0.5, 0.45, "not run", ha="center", va="center", color=GREY)
            for e, c, ls, mk, _ in L3:
                v = [N[f"P12|{m}|{fmt}|{e}|{l}"] for l in ls_]; x = [l / N[f"P12|{m}|layers"] for l in ls_]
                if v:
                    ax.fill_between(x, [a[1] for a in v], [a[2] for a in v], color=c, alpha=0.16, lw=0); ax.plot(x, [a[0] for a in v], color=c, ls=ls, lw=1.1, marker=mk, ms=2.1, mew=0)
            ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.32, 1.04); ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
            if r == 0: ax.set_title(name, pad=3)
        A[r, 0].set_ylabel(("Text" if fmt == "text" else "Images") + r" ($\Delta$ share)", labelpad=2)
    fig.subplots_adjust(left=0.125, right=0.995, top=0.845, bottom=0.13, wspace=0.12, hspace=0.13)
    fig.text(0.56, 0.005, "Relative depth of the patched layer", ha="center", va="bottom")
    fig.legend(handles=[plt.Line2D([], [], color=c, ls=ls, lw=1.1, marker=mk, ms=2.6, mew=0, label=t) for _, c, ls, mk, t in L3], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.56, 1.02), handlelength=2.0, columnspacing=1.6, handletextpad=0.5, borderpad=0)
    fig.savefig(OUT + "fig3.pdf"); plt.close(fig)


def where():
    for n in ("gridsim.harness", "torch", "gridsim.interventions"): sys.modules[n] = types.ModuleType(n)
    sys.modules["gridsim.harness"].Scorer = None
    from matplotlib import patches
    from experiments.escape import p23_tagged_grid as tg
    from experiments.transfer.p25_factorial import render as srender
    D = (0, (2.2, 1.2)); g = {x["key"]: x for x in tg.groups(2600, 2759)}["2600|01|0|color"]; b = g["roles"]["b"]; src = g["src"]["s0"]; tag = src["arr"][b]
    T = g["target"]["permuted"]["arr"]; named = {v: k for k, v in T.items()}[tag]
    H = 2.02; fig = plt.figure(figsize=(FULL, H))
    def axis(x, y, w, h): return fig.add_axes([x / FULL, y / H, w / FULL, h / H])
    def bare(ax): ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    def leg(items, x, col, sp): fig.legend(handles=[plt.Line2D([], [], color=c, ls="none", marker=mk, ms=3, mew=0, label=t) for t, c, mk in items], loc="lower center", ncol=col, frameon=False,
                                       bbox_to_anchor=(x / FULL, 1.70 / H), handletextpad=0, columnspacing=sp, borderpad=0, fontsize=7.5, labelspacing=0.15)
    s = 1.06; y0 = 0.40; hp = 1.27
    for i, (grid, arr, title) in enumerate(((g["src"]["s0"]["grid"], src["arr"], "Source"), (g["T"], T, "Target, tags moved"))):
        ax = axis(0.01 + i * (s + 0.08), y0 + 0.10, s, s); im = tg.render(tg.grid(grid), arr, "internvl"); ax.imshow(im, interpolation="none"); bare(ax); u = im.size[0] / 3
        def box(k, c, ls="-", d=8): ax.add_patch(patches.Rectangle((k % 3 * u + d, k // 3 * u + d), u - 2 * d, u - 2 * d, fill=False, ec=c, lw=1.7, ls=ls))
        box(b, ADDR)
        if i: box(named, OK, D)
        ax.set_title(title, pad=2.5)
    ax = axis(2.83, y0, 1.12, hp); K = [("pos", ADDR, "o", "position"), ("name", OK, "s", "tag"), ("at_content", VALUE, "^", "source's color")]
    for j, (m, name) in enumerate(MODELS):
        for q, (k, c, mk, lab) in enumerate(K):
            v = N[f"TAG|{m}|{k}"]; ax.errorbar(v[0], j + (q - 1) * 0.24, xerr=[[v[0] - v[1]], [v[2] - v[0]]], color=c, marker=mk, ms=3, mew=0, elinewidth=0.8)
    ax.set_yticks(range(4), [n for _, n in MODELS]); ax.set_ylim(3.6, -0.6); ax.set_xlim(0, 0.6); ax.set_xticks([0, 0.25, 0.5], ["0", "0.25", "0.5"]); ax.tick_params(axis="y", length=0); ax.set_xlabel("Share of patched answers", labelpad=1.5)
    leg([(t, c, mk) for _, c, mk, t in K], 3.30, 3, 0.5)
    P = sorted((p for p in json.load(open("data/clevr/p25_pairs.json"))["pairs"] if p["split"] == "conf" and p["cond"] == "incongruent"), key=lambda p: p["pair"])
    S_, T_ = P[0]["members"]; xs = [2 * o["pixel_coords"][0] for mm in (S_, T_) for o in mm["objects"]]; ys = [2 * o["pixel_coords"][1] for mm in (S_, T_) for o in mm["objects"]]
    x0, x1 = max(0, min(xs) - 95), min(960, max(xs) + 95); y1, y2 = max(0, min(ys) - 105), min(640, max(ys) + 85); h = 0.70; w = h * (x1 - x0) / (y2 - y1)
    for i, (mm, title) in enumerate(((S_, "Source"), (T_, "Target, new layout"))):
        ax = axis(4.20, 1.07 - i * 0.87 + 0.02, w, h); ax.imshow(srender(mm), interpolation="none"); ax.set_xlim(x0, x1); ax.set_ylim(y2, y1); bare(ax); ax.set_title(title, pad=2)
        def ring(k, c, ls="-"): x, y = mm["objects"][k]["pixel_coords"][:2]; ax.add_patch(patches.Circle((2 * x, 2 * y), 52, fill=False, ec=c, lw=1.7, ls=ls))
        if i == 0: ring(mm["roles"]["b"], ADDR)
        else: ring(mm["pos_as_target"], ADDR); ring(mm["roles"]["b"], OK, D); ring(mm["roles"]["e"], ROLE, (0, (0.9, 0.9)))
    X = 5.94; ax = axis(X, y0, FULL - X - 0.05, hp); C = {"IVL": "o", "7B": "s", "32B": "D", "GEM": "^"}; G = {"IVL": INK, "7B": "#7A7A7A", "32B": "#ABABAB", "GEM": STALE}
    R = (("name", "tag"), ("pos", "place"), ("shape", "shape"), ("role", "role"))
    for q, (k, lab) in enumerate(R):
        for j, (m, name) in enumerate(MODELS):
            v = N[f"SC|{m}|reg_{k}"]; ax.errorbar(v[0], q + (j - 1.5) * 0.19, xerr=[[v[0] - v[1]], [v[2] - v[0]]], color=G[m], marker=C[m], ms=2.8, mew=0, elinewidth=0.8)
    ax.axvline(0, color=GREY, lw=0.5, zorder=0); ax.set_yticks(range(4), [l for _, l in R]); ax.tick_params(axis="y", length=0); ax.set_ylim(3.6, -0.6); ax.set_xlim(-0.62, 0.62); ax.set_xticks([-0.5, 0, 0.5], ["$-$0.5", "0", "0.5"]); ax.set_xlabel("Effect on naming an object", labelpad=1.5)
    leg([(n, G[m], C[m]) for m, n in MODELS], (X + FULL - 0.05) / 2 - 0.12, 2, 0.6)
    for x, t in ((1.10, "(a)"), (3.39, "(b)"), (4.20 + w / 2, "(c)"), ((X + FULL - 0.05) / 2, "(d)")): fig.text(x / FULL, 0.0, t, ha="center", va="bottom")
    fig.savefig(OUT + "fig4.pdf", dpi=450); plt.close(fig)


def over():
    H = 1.62; fig = plt.figure(figsize=(COL, H)); G = {"IVL": (INK, "o"), "7B": ("#7A7A7A", "s"), "GEM": (STALE, "^")}
    ax = fig.add_axes([0.118, 0.225, 0.415, 0.53]); K = [("text|partner", VALUE, "o", "partner's value"), ("partner_hidden", ADDR, "s", "partner's entry hidden"), ("text|other", GREY, "^", "any other value")]
    for j, (m, name) in enumerate(MODELS):
        for q, (k, c, mk, _) in enumerate(K):
            v = N[f"OU|{m}|{k}"]; v = v if isinstance(v, list) else [v] * 3; ax.errorbar(j + (q - 1) * 0.2, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color=c, marker=mk, ms=3.2, mew=0, elinewidth=0.8)
    ax.set_xticks(range(4), ["Intern-\nVL", "Qwen\n7B", "Qwen\n32B", "Gemma\n"]); ax.tick_params(axis="x", length=0); ax.set_ylim(-0.03, 0.72); ax.set_yticks([0, 0.25, 0.5], ["0", "0.25", "0.5"]); ax.set_ylabel("Share of answers", labelpad=2)
    fig.legend(handles=[plt.Line2D([], [], color=c, ls="none", marker=mk, ms=3.2, mew=0, label=t) for _, c, mk, t in K], loc="lower left", ncol=1, frameon=False, bbox_to_anchor=(0.10, 0.745), handletextpad=0, borderpad=0, fontsize=7.5, labelspacing=0.12)
    ax = fig.add_axes([0.645, 0.225, 0.325, 0.53])
    for m, (c, mk) in G.items():
        v = [N[f"J|{m}|text|{k}"] for k in ("tile", "two", "sep")]
        ax.errorbar(range(3), [a[0] for a in v], yerr=[[a[0] - a[1] for a in v], [a[2] - a[0] for a in v]], color=c, marker=mk, ms=3.2, mew=0, lw=0.9, elinewidth=0.8)
    ax.set_xticks(range(3), ["one tile\ncode", "two\nfields", "two ques-\ntions"]); ax.tick_params(axis="x", length=0); ax.set_xlim(-0.3, 2.3); ax.set_ylim(0, 1); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_ylabel("Both features correct", labelpad=2)
    fig.legend(handles=[plt.Line2D([], [], color=c, marker=mk, ms=3.2, mew=0, lw=0.9, label=dict(MODELS)[m]) for m, (c, mk) in G.items()], loc="lower left", ncol=1, frameon=False, bbox_to_anchor=(0.66, 0.745), handletextpad=0.4, handlelength=1.4, borderpad=0, fontsize=7.5, labelspacing=0.12)
    fig.text(0.325, 0.0, "(a)", ha="center", va="bottom"); fig.text(0.807, 0.0, "(b)", ha="center", va="bottom")
    fig.savefig(OUT + "fig5.pdf"); plt.close(fig)


for w in sys.argv[1:] or ("stale", "patch", "where", "over"): globals()[w]()
