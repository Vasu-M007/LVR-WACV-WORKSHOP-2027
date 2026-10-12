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
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 1.75), gridspec_kw=dict(width_ratios=[1.35, 1.0], wspace=0.75))
    ax = axs[0]
    keys = [("B_sep", "two separate\nquestions"), ("J2f", "one response,\ntwo fields"), ("JX", "two fields,\nexplicit"),
            ("J9", "one tile\ncode")]
    have = [(m, name) for m, name in MODELS if f"{m}|L" in R]   # models with a registered P22 confirmation
    w = 0.76 / len(have)
    for j, (m, name) in enumerate(have):
        r = R[f"{m}|L"]
        vals = [(r[f"S2cs:{k}"] + r[f"S2sc:{k}"]) / 2 for k, _ in keys]
        ax.bar([i + (j - (len(have) - 1) / 2) * w for i in range(len(keys))], vals, width=w, color=COLS[m], label=name)
    ax.set_xticks(range(len(keys)), [k[1] for k in keys], fontsize=6.4)
    ax.set_ylabel("both features right\n(split copies, labelled text)", fontsize=6.4)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=5.8, ncol=len(have), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax = axs[1]
    rows = [("Δ2: separate − two fields", "Delta2"), ("Δ1: two fields − tile code", "Delta1"),
            ("object carry-over K", "K_split")]
    for i, (lab, key) in enumerate(rows):
        for j, (m, name) in enumerate(have):
            point(ax, i + (j - (len(have) - 1) / 2) * 0.2, R[f"{m}|L"][key], m)
    ax.axvline(0, color="#999999", lw=0.6)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=6.4)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlabel("contrast (interval: registered level)", fontsize=6.4)
    save(fig, "fig_joint")


def fig_where():
    """Where a transplanted question state (s0 source: whole copy from b) sends the target's answer, at P19's L*.
    Stacked shares per model; three settings: tagged grid with aligned tags, tagged grid with moved tags, CLEVR scenes.
    Categories are exclusive in the order listed (an answer counted once)."""
    import math
    from experiments.escape.p23_tagged_grid import groups
    G = {g["key"]: g for g in groups(2600, 2759)}
    P = {p["pair"]: p for p in json.load(open("data/clevr/p23_pairs.json"))["pairs"]}
    cats = [("named", "addressed tile (named)", "#1b7f5a"), ("pos", "source's position", "#2a78d6"),
            ("role", "target instruction's source", "#eb6834"), ("content", "source's value", "#7b3fbf"),
            ("own", "target's own value", "#9a9a9a")]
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
    settings = [("aligned", "grid, tags as in source"), ("permuted", "grid, tags moved"), ("scene", "CLEVR, other layout")]
    nm = max(1, len({m for (m, _) in data}))
    fig, axs = plt.subplots(1, 3, figsize=(COL2, 0.55 + 0.26 * nm), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, (st, title) in zip(axs, settings):
        ms = [(m, n) for m, n in MODELS if (m, st) in data]
        for i, (m, n) in enumerate(ms):
            left = 0
            for k, lab, col in cats:
                w = data[(m, st)][k]
                ax.barh(i, w, left=left, color=col, height=0.62, label=lab if (st == "aligned" and i == 0) else None)
                left += w
        ax.set_yticks(range(len(ms)), [n for _, n in ms], fontsize=6.4)
        ax.set_xlim(0, 1)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=7)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "", "0.5", "", "1"], fontsize=6.2)
    axs[1].set_xlabel("share of patched answers (whole-copy source)", fontsize=6.2)
    fig.legend(loc="upper center", ncol=5, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.2))
    save(fig, "fig_where")
    json.dump({f"{m}|{st}": v for (m, st), v in data.items()}, open("results/p23_where.json", "w"), indent=1)


if __name__ == "__main__":
    want = sys.argv[1:] or ["transfer", "joint"]
    if "transfer" in want:
        fig_transfer()
    if "joint" in want:
        fig_joint()
    if "where" in want:
        fig_where()
