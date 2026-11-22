"""Per-class decision bias on log-probabilities, tuned to maximise macro F1.
Honest evaluation: tune on one set of sessions, score on the held-out sessions (2-fold, repeated)."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import lgbm
from common import LABELS


def tune_bias(L, y, steps=(-1.0, -0.5, -0.25, 0.25, 0.5, 1.0), iters=3):
    """Coordinate ascent on an additive per-class bias (rest bias fixed at 0)."""
    b = np.zeros(6)
    best = f1_score(y, (L + b).argmax(1), average="macro")
    for _ in range(iters):
        for k in range(6):
            if LABELS[k] == "rest":
                continue
            for s in steps:
                c = b.copy(); c[k] += s
                f = f1_score(y, (L + c).argmax(1), average="macro")
                if f > best + 1e-4:
                    best, b = f, c
    return b


if __name__ == "__main__":
    G = json.load(open("cache/groups.json"))
    tr = pd.read_pickle("cache/feat_train.pkl"); tl = lgbm.testlike_mask(tr)
    P = np.load("cache/final_oof_v9.npy")[tl]; m = tr[tl]
    y = m.label.map(LABELS.index).to_numpy(); sess = m.session.to_numpy()
    g = np.array([G[s] for s in sess]); L = np.log(P + 1e-9)
    rng = np.random.default_rng(0)
    res = {"none": [], "global bias": [], "per-group bias": []}
    for rep in range(20):
        us = np.unique(sess); rng.shuffle(us)
        half = set(us[: len(us) // 2])
        A = np.array([s in half for s in sess])
        for tr_m, te_m in ((A, ~A), (~A, A)):
            res["none"].append(f1_score(y[te_m], L[te_m].argmax(1), average="macro"))
            b = tune_bias(L[tr_m], y[tr_m])
            res["global bias"].append(f1_score(y[te_m], (L[te_m] + b).argmax(1), average="macro"))
            pred = np.zeros(te_m.sum(), int); yt = y[te_m]; gt = g[te_m]; Lt = L[te_m]
            for gg in (50, 60):
                bg = tune_bias(L[tr_m & (g == gg)], y[tr_m & (g == gg)])
                pred[gt == gg] = (Lt[gt == gg] + bg).argmax(1)
            res["per-group bias"].append(f1_score(yt, pred, average="macro"))
    for k, v in res.items():
        print(f"{k:16s} held-out macro F1 {np.mean(v):.4f} (+/- {np.std(v) / np.sqrt(len(v)):.4f})")
    print("bias tuned on all sessions:", dict(zip(LABELS, tune_bias(L, y).round(2))))
    for gg in (50, 60):
        print(f"  {gg} Hz:", dict(zip(LABELS, tune_bias(L[g == gg], y[g == gg]).round(2))))
