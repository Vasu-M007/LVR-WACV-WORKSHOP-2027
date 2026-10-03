"""P3b analysis (PREREG amendment 5): linear probes on answer-position hidden states (CPU).
Per arm (A, B, L) and layer: standardised features -> multinomial logistic regression, L2 strength C from {0.01, 0.1, 1}
by 5-fold CV on train grids 160-199; test on grids 200-219. Targets: the UPDATED colour (target) and the SOURCE colour.
The layer is chosen on training CV only. Primary: on test items answered with the source code, accuracy of the
target-colour probe vs the 97.5th percentile of label-shuffled probes (same layer, same C).
Usage: python analysis/p3_probe.py --model qwen2.5-vl-32b-4bit [--jobs 8] [--shuffles 100]"""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from gridsim.grid import COLOURS

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen2.5-vl-32b-4bit")
ap.add_argument("--jobs", type=int, default=8)
ap.add_argument("--shuffles", type=int, default=100)
ap.add_argument("--train-max-grid", type=int, default=199)
a = ap.parse_args()
CS = (0.01, 0.1, 1.0)
meta = pd.read_json(f"results/{a.model}/p3_hidden_meta.jsonl", lines=True)
lines = []
log = lambda s: (print(s, flush=True), lines.append(s))


def fit(X, y, C):
    return LogisticRegression(C=C, max_iter=300, tol=1e-3).fit(X, y)


def layer_cv(X, y, groups):
    """Mean 5-fold grouped CV accuracy for each C on the training set."""
    res = {}
    for C in CS:
        accs = []
        for tr, va in GroupKFold(5).split(X, y, groups):
            sc = StandardScaler().fit(X[tr])
            accs.append(fit(sc.transform(X[tr]), y[tr], C).score(sc.transform(X[va]), y[va]))
        res[C] = float(np.mean(accs))
    return res


for cond in ("A_img_grid", "B_txt_rows", "L_txt_labelled"):
    m = meta[meta.cond == cond].sort_values("row")
    if m.empty:
        continue
    H = np.load(f"results/{a.model}/p3_hidden_{cond}.npy", mmap_mode="r")
    tr = (m.grid <= a.train_max_grid).to_numpy()
    te = ~tr
    y_t = m.target.map(COLOURS.index).to_numpy()
    y_s = m.orig.map(COLOURS.index).to_numpy()
    groups = m.grid.to_numpy()
    n_layers = H.shape[1]
    log(f"\n== {a.model} {cond}: {len(m)} items ({tr.sum()} train / {te.sum()} test), {n_layers} layers, d={H.shape[2]}")
    log(f"   behaviour on test: accuracy {m[te].correct.mean():.3f}, source-code answers {m[te].capture.mean():.3f}")
    for name, y in (("updated", y_t), ("source", y_s)):
        cv = Parallel(n_jobs=a.jobs)(delayed(layer_cv)(np.asarray(H[:, L], np.float32)[tr], y[tr], groups[tr])
                                     for L in range(n_layers))
        best = [max(c, key=c.get) for c in cv]
        scores = np.array([c[b] for c, b in zip(cv, best)])
        Lb = int(scores.argmax())
        Cb = best[Lb]
        X = np.asarray(H[:, Lb], np.float32)
        sc = StandardScaler().fit(X[tr])
        clf = fit(sc.transform(X[tr]), y[tr], Cb)
        pred = clf.predict(sc.transform(X[te]))
        cap = m[te].capture.to_numpy()
        cor = m[te].correct.to_numpy()
        acc_all, acc_cap, acc_cor = (pred == y[te]).mean(), (pred[cap] == y[te][cap]).mean(), (pred[cor] == y[te][cor]).mean()
        log(f"   probe[{name} colour]: best layer {Lb} (train CV {scores[Lb]:.3f}, C={Cb}); test acc all {acc_all:.3f}, "
            f"on source-code answers {acc_cap:.3f} (n={cap.sum()}), on correct answers {acc_cor:.3f} (n={cor.sum()})")
        log("      CV accuracy by layer (every 4th): " + " ".join(f"{L}:{scores[L]:.2f}" for L in range(0, n_layers, 4)))
        if name == "updated":
            rng = np.random.default_rng(0)

            def shuffled(seed):
                yy = y[tr].copy()
                np.random.default_rng(seed).shuffle(yy)
                p = fit(sc.transform(X[tr]), yy, Cb).predict(sc.transform(X[te]))
                return (p[cap] == y[te][cap]).mean()
            null = np.array(Parallel(n_jobs=a.jobs)(delayed(shuffled)(int(s)) for s in rng.integers(1e9, size=a.shuffles)))
            thr = np.percentile(null, 97.5)
            verdict = "DECODABLE -> 'computed but not used'" if acc_cap > thr else "NOT decodable -> 'update not computed'"
            log(f"   PRIMARY: updated-colour probe on source-code answers {acc_cap:.3f} vs shuffled 97.5th pct {thr:.3f} "
                f"(null mean {null.mean():.3f}) -> {verdict}")
open(f"results/{a.model}/p3_probe.txt", "w").write("\n".join(lines) + "\n")
