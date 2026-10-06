"""C16 (update granularity) analysis: feature-blind updates. Grid-clustered bootstrap (sets for the people task).
Per model, arm and task: leak = P(partner's value | the operation leaves the queried feature in place);
acc_changed = P(correct | the queried feature is the one the operation moves); selectivity = acc_changed - leak
(feature-blind -> 0; feature-specific -> about acc_changed). One operation only (depth n1) unless stated.

Usage: python analysis/esc_c16.py <model> [<model> ...] [--tag pilot|conf]"""
import json, os, sys
import numpy as np

B = 4000
rng = np.random.default_rng(0)


def load(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def boot(rows, cluster, num, den):
    """ratio of sums num(row)/den(row) over rows, clustered bootstrap over `cluster`; returns (obs, lo, hi, n)."""
    rows = [r for r in rows if den(r)]
    if not rows:
        return None
    cl = sorted({cluster(r) for r in rows}); ix = {c: i for i, c in enumerate(cl)}
    N = np.zeros(len(cl)); D = np.zeros(len(cl))
    for r in rows:
        N[ix[cluster(r)]] += num(r); D[ix[cluster(r)]] += 1
    w = rng.multinomial(len(cl), [1 / len(cl)] * len(cl), size=B)
    v = (w @ N) / np.maximum(w @ D, 1e-9)
    return N.sum() / D.sum(), *np.percentile(v, [2.5, 97.5]), int(D.sum())


def boot_diff(rows, cluster, a_num, a_den, b_num, b_den):
    cl = sorted({cluster(r) for r in rows}); ix = {c: i for i, c in enumerate(cl)}
    S = np.zeros((4, len(cl)))
    for r in rows:
        i = ix[cluster(r)]
        if a_den(r): S[0, i] += a_num(r); S[1, i] += 1
        if b_den(r): S[2, i] += b_num(r); S[3, i] += 1
    w = rng.multinomial(len(cl), [1 / len(cl)] * len(cl), size=B)
    W = w @ S.T
    v = W[:, 0] / np.maximum(W[:, 1], 1e-9) - W[:, 2] / np.maximum(W[:, 3], 1e-9)
    obs = S[0].sum() / max(S[1].sum(), 1e-9) - S[2].sum() / max(S[3].sum(), 1e-9)
    return obs, *np.percentile(v, [2.5, 97.5])


f3 = lambda t: "n/a" if t is None else f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}] (n={t[3]})"
fd = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]" + ("  *" if t[1] > 0 or t[2] < 0 else "")


def grid_task(rows, label, opa=("col", "shp"), cluster=lambda r: r["grid"], depth="n1"):
    rows = [r for r in rows if r.get("depth", "n1") == depth and r["op"] in opa + ("obj", "both")]
    for cond in sorted({r["cond"] for r in rows}):
        R = [r for r in rows if r["cond"] == cond]
        unt = lambda r: r["op"] in opa and not r["changed"]
        chg = lambda r: r["op"] in opa and r["changed"]
        leak = boot(R, cluster, lambda r: r["leak"], unt)
        accc = boot(R, cluster, lambda r: r["correct"], chg)
        acco = boot(R, cluster, lambda r: r["correct"], lambda r: r["op"] in ("obj", "both"))
        sel = boot_diff(R, cluster, lambda r: r["correct"], chg, lambda r: r["leak"], unt)
        lch = boot_diff(R, cluster, lambda r: r["leak"], unt, lambda r: 1 / 9, unt)
        print(f"  {label} {cond}: leak {f3(leak)} | acc changed {f3(accc)} | acc whole-object {f3(acco)}")
        print(f"      selectivity (acc changed - leak) {fd(sel)} | leak - 1/9 {fd(lch)}")


for model in [m for m in sys.argv[1:] if not m.startswith("--")]:
    tag = "conf" if "--conf" in sys.argv else "pilot"
    print(f"===== {model} ({tag})")
    fs = load(f"results/{model}/esc_feature_{tag}.jsonl")
    if fs:
        grid_task(fs, "grid colour x shape, 1 op")
        grid_task(fs, "grid colour x shape, 3 ops", depth="n3")
        rb = [r for r in fs if r["depth"] == "readback"]
        for cond in sorted({r["cond"] for r in rb}):
            print(f"  readback {cond}: {f3(boot([r for r in rb if r['cond'] == cond], lambda r: r['grid'], lambda r: r['correct'], lambda r: True))}")
    fw = load(f"results/{model}/esc_feature_word_{tag}.jsonl")
    if fw:
        grid_task(fw, "grid, WORD answers, 1 op")
    ctl = load(f"results/{model}/esc_featctl_{tag}.jsonl")
    for wv in ("w1", "w2", "w3", "explicit"):
        R = [r for r in ctl if r["part"] == "wording" and r["wording"] == wv]
        if R:
            grid_task([dict(r, depth="n1") for r in R], f"wording {wv}")
    K = [r for r in ctl if r["part"] == "ko"]
    if K:
        unt = lambda r: not r["changed"]
        for arm in ("ko_partner", "ko_control"):
            R = [r for r in K if r["arm"] == arm]
            print(f"  {arm}: leak {f3(boot(R, lambda r: r['grid'], lambda r: r['leak'], unt))} | acc changed "
                  f"{f3(boot(R, lambda r: r['grid'], lambda r: r['correct'], lambda r: r['changed']))}")
        print(f"  leak(ko_control) - leak(ko_partner): {fd(boot_diff(K, lambda r: r['grid'], lambda r: r['leak'], lambda r: unt(r) and r['arm'] == 'ko_control', lambda r: r['leak'], lambda r: unt(r) and r['arm'] == 'ko_partner'))}")
    P = [r for r in ctl if r["part"] == "probe"]
    for cond in sorted({r["cond"] for r in P}):
        R = [r for r in P if r["cond"] == cond]
        print(f"  probe {cond}: 'untouched feature changed?' correct (no) {f3(boot(R, lambda r: r['grid'], lambda r: r['correct'], lambda r: not r['changed']))}"
              f" | touched (yes) {f3(boot(R, lambda r: r['grid'], lambda r: r['correct'], lambda r: r['changed']))}")
    nov = load(f"results/{model}/esc_featnovel_{tag}.jsonl")
    for cond in sorted({r["cond"] for r in nov}):
        R = [r for r in nov if r["cond"] == cond]
        for ch in ("col", "shp"):
            ex = lambda r, ch=ch: r["op"] == f"{ch}_exist" and not r["changed"]
            nv = lambda r, ch=ch: r["op"] == f"{ch}_novel" and not r["changed"]
            print(f"  one-sided {ch} {cond}: untouched acc existing-value {f3(boot(R, lambda r: r['grid'], lambda r: r['correct'], ex))}"
                  f" vs novel-value {f3(boot(R, lambda r: r['grid'], lambda r: r['correct'], nv))}; leak(existing) "
                  f"{f3(boot(R, lambda r: r['grid'], lambda r: r['leak'], ex))}")
    men = load(f"results/{model}/esc_featmention_{tag}.jsonl")
    for cond in sorted({r["cond"] for r in men}):
        R = [r for r in men if r["cond"] == cond]
        print(f"  mention-only {cond}: partner {f3(boot(R, lambda r: r['grid'], lambda r: r['leak'], lambda r: True))} | "
              f"correct {f3(boot(R, lambda r: r['grid'], lambda r: r['correct'], lambda r: True))}")
    pp = load(f"results/{model}/esc_people_{tag}.jsonl")
    if pp:
        pp = [dict(r, cond="text", grid=r["set"]) for r in pp]
        grid_task(pp, "people hat x pet, 1 op", opa=("hat", "pet"), cluster=lambda r: r["set"])
        grid_task(pp, "people hat x pet, 3 ops", opa=("hat", "pet"), cluster=lambda r: r["set"], depth="n3")
    pf = load(f"results/{model}/esc_photoframe_{tag}.jsonl")
    if pf:
        grid_task([dict(r, depth="n1") for r in pf if r["op"] != "readback"], "photo x frame, 1 op", opa=("frm", "pho"))
        for cond in sorted({r["cond"] for r in pf}):
            print(f"  photo-frame readback {cond}: {f3(boot([r for r in pf if r['op'] == 'readback' and r['cond'] == cond], lambda r: r['grid'], lambda r: r['correct'], lambda r: True))}")
