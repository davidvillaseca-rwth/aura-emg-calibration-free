"""Experiment harness: test-like CV (centred windows), offset weighting, pseudo-labeling.

Test-like eval set per session = gesture windows at offset 0.8 (centred in ~3 s) and
rest windows at offset 0.1 (centred in ~1.6 s), i.e. 30 rest + 30 gestures, like a test file.
Per-session normalisation stats come from each session's test-like windows only,
exactly as they come from the 60 actions of a test file.
"""
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from common import LABELS, PARAMS, constrained, feature_cols

REST = LABELS.index("rest")


def testlike_mask(df):
    return (((df.label == "rest") & (df.offset == 0.1)) |
            ((df.label != "rest") & (df.offset == 0.8))).to_numpy()


def norm_by(df, cols, ref_mask):
    """z-score per session using stats from rows where ref_mask is True."""
    out = df.copy()
    X = df[cols].to_numpy(float).copy()
    for s, idx in df.groupby("session").indices.items():
        r = idx[ref_mask[idx]]
        mu, sd = X[r].mean(0), X[r].std(0) + 1e-6
        X[idx] = (X[idx] - mu) / sd
    out[cols] = X
    return out


def sample_weights(df, sigma):
    """Class balance to the test prior x Gaussian weight on gesture offset around 0.8."""
    lab = df.label.to_numpy()
    w = np.ones(len(df))
    if sigma is not None:
        g = lab != "rest"
        w[g] = np.exp(-0.5 * ((df.offset.to_numpy()[g] - 0.8) / sigma) ** 2)
    out = np.zeros(len(df))
    for l in LABELS:
        m = lab == l
        out[m] = w[m] / w[m].sum() * (0.5 if l == "rest" else 0.1)
    return out * len(df)


def fit(X, y, w, seed=0, n_est=None):
    p = dict(PARAMS, random_state=seed)
    if n_est:
        p["n_estimators"] = n_est
    return lgb.LGBMClassifier(**p).fit(X, y, sample_weight=w)


def pseudo_round(Xtr, ytr, wtr, Xte, P, sess_te, frac=0.6, pw=1.0, seed=0, lab=None):
    """Add confident, count-constrained test predictions as extra training rows.
    `lab` overrides the labels (e.g. from within-file prototype EM)."""
    if lab is None:
        lab = constrained(P, sess_te)
    conf = P[np.arange(len(P)), lab]
    keep = np.zeros(len(P), bool)
    for s in np.unique(sess_te):
        for k in range(6):          # top `frac` per (file, class) -> stays class balanced
            i = np.where((sess_te == s) & (lab == k))[0]
            if len(i):
                keep[i[np.argsort(-conf[i])[: max(1, int(round(frac * len(i))))]]] = True
    wp = np.full(keep.sum(), pw * wtr.mean())
    X2 = np.vstack([Xtr, Xte[keep]])
    y2 = np.concatenate([ytr, lab[keep]])
    w2 = np.concatenate([wtr, wp])
    return fit(X2, y2, w2, seed)


def run(tr, cols, sigma=None, pseudo=0, frac=0.6, n_splits=7, return_oof=False):
    tl = testlike_mask(tr)
    d = norm_by(tr, cols, tl)
    y = d.label.map(LABELS.index).to_numpy()
    X = d[cols].to_numpy(float)
    sess = d.session.to_numpy()
    oof = np.zeros((len(d), 6))
    for trn, val in GroupKFold(n_splits).split(d, y, sess):
        val = val[tl[val]]                       # evaluate on test-like windows only
        w = sample_weights(d.iloc[trn], sigma)
        m = fit(X[trn], y[trn], w)
        P = m.predict_proba(X[val])
        for r in range(pseudo):
            m = pseudo_round(X[trn], y[trn], w, X[val], P, sess[val], frac=frac, seed=r + 1)
            P = m.predict_proba(X[val])
        oof[val] = P
    P, yy, ss = oof[tl], y[tl], sess[tl]
    a = f1_score(yy, P.argmax(1), average="macro")
    c = f1_score(yy, constrained(P, ss), average="macro")
    per = pd.Series({s: f1_score(yy[ss == s], constrained(P[ss == s], ss[ss == s]), average="macro")
                     for s in np.unique(ss)})
    if return_oof:
        return a, c, per, oof
    return a, c, per


if __name__ == "__main__":
    tr = pd.read_pickle("cache/feat_train.pkl")
    cols = feature_cols(tr)
    exps = {
        "base (no offset wt)": dict(sigma=None),
        "offset sigma=0.4": dict(sigma=0.4),
        "offset sigma=0.2": dict(sigma=0.2),
    }
    if len(sys.argv) > 1 and sys.argv[1] == "pseudo":
        sig = float(sys.argv[2]) if len(sys.argv) > 2 else 0.4
        exps = {f"sigma={sig} pseudo x{p} frac={f}": dict(sigma=sig, pseudo=p, frac=f)
                for p, f in [(0, 0.6), (1, 0.5), (1, 0.8), (2, 0.6), (3, 0.8)]}
    for name, kw in exps.items():
        a, c, per = run(tr, cols, **kw)
        print(f"{name:32s} argmax={a:.4f} constrained={c:.4f} "
              f"worst={per.sort_values().head(3).round(2).to_dict()}", flush=True)
