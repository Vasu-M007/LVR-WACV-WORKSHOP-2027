"""Recompute, from the raw per-item rows, every number used in the letter and its supplement.
Writes paper/spl/scripts/letter_numbers.json (key -> number, or [estimate, lower, upper]).
Usage (repository root): PYTHONPATH=$PWD .venv/bin/python paper/spl/scripts/letter_numbers.py   (about 20 s; one process per model)"""
import json, random, subprocess, sys
import numpy as np, pandas as pd
from gridsim.grid import make_codebook

R = "results"
MOD = {"IVL": "internvl3.5-8b", "7B": "qwen2.5-vl-7b", "32B": "qwen2.5-vl-32b-4bit", "GEM": "gemma3-27b-4bit"}
T, A = "L_txt_labelled", "A_img_grid"
OUT = "paper/spl/scripts/letter_numbers.json"
if len(sys.argv) < 2:   # parent: one child per model, results merged in a fixed order
    ps = [subprocess.Popen([sys.executable, __file__, m], stdout=subprocess.PIPE, text=True) for m in MOD]
    res = [p.communicate()[0] for p in ps]
    assert all(p.returncode == 0 for p in ps), "a model failed"
    merged = {k: v for r in res for k, v in json.loads(r).items()}
    json.dump(merged, open(OUT, "w"), indent=0); print(len(merged), "values written"); sys.exit()
SEL = [sys.argv[1]]
out = {}


def load(m, f):
    d = pd.read_json(f"{R}/{MOD[m]}/{f}.jsonl", lines=True)
    if "layer" in d:
        d["layer"] = d.layer.fillna(-1).astype(int)
    return d


def boot(d, col, by="grid", n=4000, seed=0, lv=95):
    """Mean of a column with a percentile interval from a cluster bootstrap over grids."""
    g = np.array(sorted(d[by].unique())); gi = d[by].map({x: i for i, x in enumerate(g)}).to_numpy()
    s = np.bincount(gi, weights=d[col].astype(float).to_numpy(), minlength=len(g)); c = np.bincount(gi, minlength=len(g)).astype(float)
    w = np.random.default_rng(seed).multinomial(len(g), [1 / len(g)] * len(g), size=n)
    v = (w @ s) / np.maximum(w @ c, 1e-9); a = (100 - lv) / 2
    return [float(s.sum() / c.sum()), float(np.percentile(v, a)), float(np.percentile(v, 100 - a))]


def boot2(x, y, col, by="grid", n=4000, seed=0, lv=95, cx=1.0, cy=1.0):
    """cx * mean(x) - cy * mean(y), both resampled with the same grids."""
    g = np.array(sorted(set(x[by]) | set(y[by]))); ix = {k: i for i, k in enumerate(g)}
    f = lambda d: (np.bincount(d[by].map(ix), weights=d[col].astype(float), minlength=len(g)), np.bincount(d[by].map(ix), minlength=len(g)).astype(float))
    (sx, nx), (sy, ny) = f(x), f(y)
    w = np.random.default_rng(seed).multinomial(len(g), [1 / len(g)] * len(g), size=n)
    v = cx * (w @ sx) / np.maximum(w @ nx, 1e-9) - cy * (w @ sy) / np.maximum(w @ ny, 1e-9); a = (100 - lv) / 2
    return [float(cx * sx.sum() / nx.sum() - cy * sy.sum() / ny.sum()), float(np.percentile(v, a)), float(np.percentile(v, 100 - a))]


# ---- A. behaviour: swaps (P1), repaints (P8)
for m in SEL:
    d = load(m, "p1_labelled"); d = d[d["mode"] == "code"]
    for c, cn in ((T, "text"), (A, "image")):
        x = d[d.cond == c]
        for f, n in (("minimal", 1), ("noncancel3", 3), ("noncancel5", 5)):
            z = x[x.family == f]
            out[f"P1|{m}|{cn}|stale|{n}"] = boot(z, "capture"); out[f"P1|{m}|{cn}|acc|{n}"] = boot(z, "correct"); out[f"P1|{m}|{cn}|n"] = len(z)
        out[f"P1|{m}|{cn}|growth"] = boot2(x[x.family == "noncancel5"], x[x.family == "minimal"], "capture")
        rb = x[x.family == "readback"]
        if len(rb): out[f"P1|{m}|{cn}|readback"] = float(rb.correct.mean())
        out[f"P1|{m}|{cn}|grids"] = int(x.grid.nunique())
    p = load(m, "p8_paint")
    for c, cn in ((T, "text"), (A, "image")):
        x = p[p.cond == c]; s, r = x[x.family == "noncancel3"], x[x.family == "paint3_other"]
        out[f"P8|{m}|{cn}|swaps"] = boot(s, "capture"); out[f"P8|{m}|{cn}|repaints"] = boot(r, "capture")
        out[f"P8|{m}|{cn}|swap_acc"] = boot(s, "correct"); out[f"P8|{m}|{cn}|repaint_acc"] = boot(r, "correct")
        out[f"P8|{m}|{cn}|diff"] = boot2(s, r, "capture"); out[f"P8|{m}|{cn}|n"] = len(s); out[f"P8|{m}|{cn}|n_repaint"] = len(r)
        out[f"P8|{m}|{cn}|grids"] = int(x.grid.nunique())

# ---- B. knockouts from layer 0, 3 swaps (P3c, P3f; P11a: parts of the read-out; P10: photographs or object names, 32B)
for m in [k for k in SEL if k != "32B"]:
    d = load(m, "p3c_knockout"); f = load(m, "p3f_pointer"); s = load(m, "p11_split")
    for c, cn in ((T, "text"), (A, "image")):
        x = d[(d.cond == c) & (d.family == "noncancel3")]
        if x.empty: continue
        no = x[x.cell.isna() | (x.cell == "none")]
        k = lambda cell, route: x[(x.cell == cell) & (x.route == route) & (x.layer == 0)]
        for tag, z in (("none", no), ("queried_hidden", k("source", "readout")), ("queried_hidden_from_steps", k("source", "steps")),
                       ("control_hidden", k("control", "readout")), ("correct_hidden", k("target", "readout")),
                       ("queried_hidden_from_all", k("source", "all")), ("control_hidden_from_all", k("control", "all"))):
            out[f"KO|{m}|{cn}|{tag}|stale"] = boot(z, "capture"); out[f"KO|{m}|{cn}|{tag}|acc"] = boot(z, "correct"); out[f"KO|{m}|{cn}|{tag}|n"] = len(z)
        out[f"KO|{m}|{cn}|reg_p3c_acc"] = boot2(k("source", "all"), k("control", "all"), "correct")
        u = k("source", "all"); u = u[~u.capture]; out[f"KO|{m}|{cn}|reg_p3c_U"] = boot(u, "correct")
        out[f"KO|{m}|{cn}|stale_removed"] = boot2(k("control", "readout"), k("source", "readout"), "capture")
        y = f[(f.cond == c) & (f.layer == 0)]
        for ks, tag in (("steps", "swaps_hidden"), ("instruction", "instruction_hidden")):
            z = y[(y.keyset == ks) & (y.family == "noncancel3")]
            out[f"KO|{m}|{cn}|{tag}|stale"] = boot(z, "capture"); out[f"KO|{m}|{cn}|{tag}|acc"] = boot(z, "correct"); out[f"KO|{m}|{cn}|{tag}|n"] = len(z)
        out[f"KO|{m}|{cn}|reg_p3f"] = boot2(y[y.keyset == "instruction"], y[y.keyset == "steps"], "correct")
        z = s[(s.cond == c) & (s.family == "noncancel3") & (s.layer == 0)]
        for part in ("codelist", "question"):
            q, ct, st = (z[(z.route == part) & (z.key == kk)] for kk in ("q", "ctl", "steps"))
            out[f"KO|{m}|{cn}|{part}|queried_hidden|stale"] = boot(q, "capture"); out[f"KO|{m}|{cn}|{part}|control_hidden|stale"] = boot(ct, "capture")
            out[f"KO|{m}|{cn}|{part}|swaps_hidden|stale"] = boot(st, "capture"); out[f"KO|{m}|{cn}|reg_p11a_{part}"] = boot2(ct, q, "capture")
            for nm, zz in (("queried_hidden", q), ("control_hidden", ct), ("swaps_hidden", st)): out[f"KO|{m}|{cn}|{part}|{nm}|acc"] = boot(zz, "correct")
if SEL == ["32B"]:
    d = load("32B", "p10_knockout")
    for c, cn in ((T, "text"), (A, "image")):
        x = d[(d.cond == c)]; no = x[x.cell == "none"]; x0 = x[x.layer == 0]; f3 = lambda z: z[z.family == "noncancel3"]
        for tag, cell in (("queried_hidden", "source"), ("control_hidden", "control"), ("correct_hidden", "target"), ("swaps_hidden", "steps"), ("instruction_hidden", "instruction")):
            z = f3(x0[x0.cell == cell])
            out[f"KO|32B|{cn}|{tag}|stale"] = boot(z, "capture"); out[f"KO|32B|{cn}|{tag}|acc"] = boot(z, "correct"); out[f"KO|32B|{cn}|{tag}|n"] = len(z)
        out[f"KO|32B|{cn}|none|stale"] = boot(f3(no), "capture"); out[f"KO|32B|{cn}|none|acc"] = boot(f3(no), "correct"); out[f"KO|32B|{cn}|none|n"] = len(f3(no))
        out[f"KO|32B|{cn}|stale_removed"] = boot2(f3(x0[x0.cell == "control"]), f3(x0[x0.cell == "source"]), "capture")
        out[f"KO|32B|{cn}|reg_p10b_stale"] = boot2(f3(no), f3(x0[x0.cell == "source"]), "capture"); out[f"KO|32B|{cn}|reg_p10b_acc"] = boot2(f3(no), f3(x0[x0.cell == "target"]), "correct")
        out[f"KO|32B|{cn}|reg_p10c"] = boot2(x0[x0.cell == "steps"], x0[x0.cell == "instruction"], "capture")
    b = load("32B", "p10_behaviour")
    for c, cn in ((T, "text"), (A, "image")): out[f"KO|32B|{cn}|reg_p10a"] = boot(b[(b.cond == c) & (b.family == "noncancel3")], "capture")
    b = b[b.family == "readback"]
    for c, cn in ((T, "text"), (A, "image")): out[f"KO|32B|{cn}|readback"] = float(b[b.cond == c].correct.mean())

# ---- C. interchange (P12), letter codes (primary) and color words (secondary; InternVL, 7B)
FR = (0.5, 0.6, 0.7, 0.8, 0.9)
for m in SEL:
    dd = load(m, "p12_address").drop_duplicates("id", keep="last"); NL = int(dd.n_layers.dropna().iloc[0]); out[f"P12|{m}|layers"] = NL; out[f"P12|{m}|window"] = [round(f * NL) for f in FR]
    for md, tg in (("code", "P12"), ("colour", "P12W")):
        d = dd[(dd.family != "source") & (dd["mode"] == md)]
        if d.empty: continue
        key = ["cond", "family", "grid", "q", "src"]
        b = d[d.stype == "none"].set_index(key)[["pred", "top"]].rename(columns={"pred": "bp", "top": "bt"})
        x = d[d.stype != "none"].join(b, on=key); x["top"] = x.top.where(x.top.notna(), x.pred); x["bt"] = x.bt.where(x.bt.notna(), x.bp)
        inv = {g: {v: k for k, v in make_codebook(random.Random(f"code-{g}"))[0].items()} for g in x.grid.unique()}
        x["lk"] = [None if not isinstance(l, str) else inv[g].get(l, "x:" + l) for l, g in zip(x.letter, x.grid)] if md == "code" else None
        preds = (("addr", "address"), ("cont", "content")) + ((("index", "index"), ("code", "lk")) if md == "code" else ())
        for p, k in preds:
            kv = x[k].where(x[k].notna(), None); ot = kv.astype(str).str.startswith("x:")
            x["e_" + p] = (kv.notna() & np.where(ot, x.top == kv, x.pred == kv)).astype(float) - (kv.notna() & np.where(ot, x.bt == kv, x.bp == kv)).astype(float)
        x["e_acc"] = x.correct.astype(float) - (x.bp == x.target).astype(float); x["e_stale"] = x.stale.astype(float) - (x.bp == x.orig).astype(float)
        cols = [x[k] for _, k in preds]; x["dist"] = [len(set(t)) == len(preds) for t in zip(*cols)]
        for c, cn in ((T, "text"), (A, "image")):
            y = x[x.cond == c]
            if y.empty: continue
            for l in sorted(y.layer.unique()):
                z = y[(y.layer == l) & (y.family == "minimal") & (y.stype == "diff") & y.dist]
                for e, _ in preds: out[f"{tg}|{m}|{cn}|{e}|{l}"] = boot(z, "e_" + e, lv=99)
                out[f"{tg}|{m}|{cn}|ndist"] = len(z)
                z = y[(y.layer == l) & (y.family == "minimal") & (y.stype == "self")]; out[f"{tg}|{m}|{cn}|self_stale|{l}"] = boot(z, "e_stale", lv=99)
                z = y[(y.layer == l) & (y.family == "noncancel3") & (y.stype == "same")]; out[f"{tg}|{m}|{cn}|rescue|{l}"] = boot(z, "e_acc", lv=99)
                out[f"{tg}|{m}|{cn}|n"] = len(z)
            out[f"{tg}|{m}|{cn}|layer0_unchanged"] = float((y[y.layer == 0].pred == y[y.layer == 0].bp).mean())

# ---- D. over-updates (P15): behaviour, partner knockout, direct question; interchange (P16)
rows = lambda m, f: [json.loads(l) for l in open(f"{R}/{MOD[m]}/{f}.jsonl")]
for m in SEL:
    rs = pd.DataFrame(rows(m, "esc_feature_conf"))
    for c, cn in (("L", "text"), ("A", "image")):
        x = rs[(rs.cond == c) & (rs.depth == "n1") & rs.op.isin(["col", "shp"])]; ch = x.changed.astype(bool)
        u, g = x[~ch].copy(), x[ch]
        u["other"] = [p not in (o, q, t) for p, o, q, t in zip(u.pred, u.orig, u.partner, u.target)]; u["bys"] = u.other / 7; u["ex"] = u.leak.astype(float) - u.bys
        out[f"OU|{m}|{cn}|partner"] = boot(u, "leak"); out[f"OU|{m}|{cn}|moved"] = boot(g, "correct"); out[f"OU|{m}|{cn}|unmoved_correct"] = boot(u, "correct")
        out[f"OU|{m}|{cn}|other"] = float(u.bys.mean()); out[f"OU|{m}|{cn}|reg_h27a"] = boot(u, "ex"); out[f"OU|{m}|{cn}|n"] = len(u); out[f"OU|{m}|{cn}|n_moved"] = len(g)
        out[f"OU|{m}|{cn}|readback"] = float(rs[(rs.cond == c) & (rs.depth == "readback")].correct.mean()); out[f"OU|{m}|{cn}|grids"] = int(x.grid.nunique())
    ct = pd.DataFrame(rows(m, "esc_featctl_conf")); k = ct[(ct.part == "ko") & ~ct.changed.astype(bool)]
    for t, arm in (("control_hidden", "ko_control"), ("partner_hidden", "ko_partner")):
        out[f"OU|{m}|{t}"] = boot(k[k.arm == arm], "leak"); out[f"OU|{m}|{t}|n"] = int((k.arm == arm).sum())
    out[f"OU|{m}|reg_h27c"] = boot2(k[k.arm == "ko_control"], k[k.arm == "ko_partner"], "leak")
    pr = ct[(ct.part == "probe") & ~ct.changed.astype(bool)]; out[f"OU|{m}|probe_no"] = boot(pr, "correct"); out[f"OU|{m}|probe_no|n"] = len(pr)
    pr = ct[(ct.part == "probe") & ct.changed.astype(bool)]; out[f"OU|{m}|probe_yes"] = boot(pr, "correct")
    p16 = pd.DataFrame(rows(m, "esc_p16_conf")); p16 = p16[~p16.stype.str.startswith("source")]; key = ["grid", "q", "p", "feat"]
    b = p16[p16.stype == "none"].set_index(key)[["partner", "pred"]].rename(columns={"partner": "bl", "pred": "bp"}); x = p16[p16.stype != "none"].join(b, on=key); x["e"] = x.partner.astype(float) - x.bl.astype(float); x["layer"] = x.layer.astype(int)
    x["e_ac"] = (x.pred == x.address).astype(float) - (x.bp == x.address).astype(float) - (x.pred == x.content).astype(float) + (x.bp == x.content).astype(float)
    out[f"P16|{m}|n"] = int((p16.stype == "none").sum()); out[f"P16|{m}|grids"] = int(p16.grid.nunique())
    for l in sorted(x.layer.unique()):
        z = x[x.layer == l]
        for s in ("lk", "sf", "ob", "mv"): out[f"P16|{m}|{s}|{l}"] = boot(z[z.stype == s], "e", lv=99)
        out[f"P16|{m}|reg_h28a|{l}"] = boot2(z[z.stype == "lk"], z[z.stype == "sf"], "e", lv=99)
        w = z[(z.stype == "lk") & (z.s_leak == True)]; w = w[(w.address != w.content) & (w.address != w.target) & (w.content != w.target)]
        out[f"P16|{m}|reg_h28b|{l}"] = boot(w, "e_ac", lv=99); out[f"P16|{m}|nleak"] = len(w)
# ---- E. beyond color grids and swaps: one global operation (P13), photographs (P10), boxes, framed photographs and
#         possessions (P15), rendered CLEVR scenes (P23); written reasoning before the answer (P5')
for m in SEL:
    d = load(m, "p13_behaviour"); d = d[d["mode"] == "code"]
    for c, cn in ((T, "text"), (A, "image")):
        z = d[d.cond == c]; out[f"GEN|{m}|global|{cn}|stale"] = boot(z, "capture"); out[f"GEN|{m}|global|{cn}|acc"] = boot(z, "correct"); out[f"GEN|{m}|global|{cn}|n"] = len(z)
    d = load(m, "p10_behaviour")
    for c, cn in ((T, "text"), (A, "image")):
        z = d[(d.cond == c) & (d.family == "noncancel3")]; out[f"GEN|{m}|photo|{cn}|stale"] = boot(z, "capture"); out[f"GEN|{m}|photo|{cn}|readback"] = float(d[(d.cond == c) & (d.family == "readback")].correct.mean())
    for f, name, ops, by, conds in (("esc_boxes_conf", "boxes", ("col", "knd"), "set", (None,)), ("esc_people_conf", "people", ("hat", "pet"), "set", (None,)), ("esc_photoframe_conf", "frames", ("frm", "pho"), "grid", ("L", "A"))):
        d = pd.DataFrame(rows(m, f)); d = d[d.op.isin(ops) & ((d.depth == "n1") if "depth" in d else True)]
        for c in conds:
            z = d if c is None else d[d.cond == c]; cn = {None: "text", "L": "text", "A": "image"}[c]; ch = z.changed.astype(bool); u = z[~ch].copy()
            u["other"] = [q not in (o, r, t) for q, o, r, t in zip(u.pred, u.orig, u.partner, u.target)]; u["ex"] = u.leak.astype(float) - u.other / 7
            out[f"GEN|{m}|{name}|{cn}|partner"] = boot(u, "leak", by=by); out[f"GEN|{m}|{name}|{cn}|moved"] = boot(z[ch], "correct", by=by)
            if name == "frames": out[f"GEN|{m}|{name}|{cn}|excess"] = boot(u, "ex", by=by)
            out[f"GEN|{m}|{name}|{cn}|n"] = len(u)
    d = pd.DataFrame(rows(m, "p23_behaviour_conf")); d = d[(d.cond == "A") & (d.feat == "color")]; d["net"] = d.at_b.astype(float) - d.at_c.astype(float)
    x, y = d[d.seq == "X1u"], d[d.seq == "M1"]
    out[f"GEN|{m}|clevr|partner"] = boot(x, "at_b", by="pair"); out[f"GEN|{m}|clevr|excess"] = boot2(x, y, "net", by="pair"); out[f"GEN|{m}|clevr|n"] = len(x); out[f"GEN|{m}|clevr|pairs"] = int(x.pair.nunique())
    if m != "32B":
        c5 = load(m, "p5b_cot_labelled"); c5 = c5[c5.family == "noncancel3"]; p1 = load(m, "p1_labelled"); p1 = p1[p1["mode"] == "code"]
        for d in (c5, p1): d["k"] = [f"{a}|{b}|{g}|{q}|{str(sq)}" for a, b, g, q, sq in zip(d.cond, d.family, d.grid, d.q, d.seq)]
        j = c5.merge(p1[["k", "capture", "correct"]], on="k", suffixes=("_w", "_s"))
        for c, cn in ((T, "text"), (A, "image")):
            z = j[j.cond == c]; ok = z.parsed.astype(bool)
            out[f"GEN|{m}|written|{cn}"] = [float(z.capture_s.astype(float).mean()), float(z.capture_w.astype(float).mean()), len(z), float(ok.mean())]
# ---- F. position or name (P23, tagged grids shown as images): whole-copy source, patched at the layer fixed in advance
for m in SEL:
    d = pd.DataFrame(rows(m, "p23g_routes_conf")); key = ["pair", "dir", "t", "feat", "overlay"]
    un = d[d.stype == "none"].set_index(key).pred.rename("bp"); L = int(d.lstar.dropna().iloc[0]); out[f"TAG|{m}|layer"] = L
    x = d[(d.stype == "s0") & (d.layer == L)].join(un, on=key)
    x["pos"] = [p == v[int(k)] for p, v, k in zip(x.pred, x.vals, x.src_pos)]; x["name"] = [p == v[int(k)] for p, v, k in zip(x.pred, x.vals, x.name_pos)]
    x["bpos"] = [p == v[int(k)] for p, v, k in zip(x.bp, x.vals, x.src_pos)]; x["bname"] = [p == v[int(k)] for p, v, k in zip(x.bp, x.vals, x.name_pos)]
    x["pn"] = x.pos.astype(float) - x.name.astype(float) - x.bpos.astype(float) + x.bname.astype(float)
    z = x[x.overlay == "permuted"]; lv = 97.5 if m in ("IVL", "GEM") else 95
    out[f"TAG|{m}|reg_h34f"] = boot(z, "pn", by="pair", lv=lv); out[f"TAG|{m}|level"] = lv; out[f"TAG|{m}|n"] = len(z); out[f"TAG|{m}|pairs"] = int(z.pair.nunique())
    c = z[(z.src_pos != z.own_pos) & (z.name_pos != z.own_pos)]; out[f"TAG|{m}|n_clean"] = len(c)
    for e in ("pos", "name", "at_content", "bpos", "bname", "correct"): out[f"TAG|{m}|{e}"] = boot(c, e, by="pair")
    out[f"TAG|{m}|content_all"] = boot(z, "at_content", by="pair")
    w = pd.DataFrame(rows(m, "p23g_behaviour_conf")); out[f"TAG|{m}|readback"] = float(w.correct.mean())
    out[f"TAG|{m}|layers"] = {"IVL": 36, "7B": 28, "32B": 64, "GEM": 62}[m]
print(json.dumps(out))
