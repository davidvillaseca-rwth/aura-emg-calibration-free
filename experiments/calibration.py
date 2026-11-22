"""How well calibrated is each model? Expected calibration error and the NLL-optimal temperature
for LightGBM (group-only, no pseudo-labels), the deep CNN, CovNet and their v11 blend, on
session-held-out test-like windows."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

import lgbm
from common import LABELS, feature_cols


def temper(P, T):
    L = np.log(P + 1e-12) / T
    L -= L.max(1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(1, keepdims=True)


def nll(P, y):
    return -np.log(P[np.arange(len(y)), y] + 1e-12).mean()


def ece(P, y, bins=10):
    c, pr = P.max(1), P.argmax(1)
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (c > lo) & (c <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs((pr[m] == y[m]).mean() - c[m].mean())
    return e


def best_T(P, y):
    return minimize_scalar(lambda T: nll(temper(P, T), y), bounds=(0.2, 5), method="bounded").x


if __name__ == "__main__":
    G = json.load(open("cache/groups.json"))
    tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
    cols = feature_cols(tr)
    tl = lgbm.testlike_mask(tr)
    d = lgbm.norm_by(tr, cols, tl)
    X, y = d[cols].to_numpy(float), d.label.map(LABELS.index).to_numpy()
    sess = d.session.to_numpy()
    grp = np.array([G[s] for s in sess])
    P_lgb = np.zeros((len(d), 6))
    for trn, val in GroupKFold(7).split(d, y, sess):
        val = val[tl[val]]
        for g in np.unique(grp[val]):
            k = trn[grp[trn] == g]
            v = val[grp[val] == g]
            P_lgb[v] = lgbm.fit(X[k], y[k], lgbm.sample_weights(d.iloc[k], 0.4)).predict_proba(X[v])
    np.save("cache/lgb_group_oof.npy", P_lgb)
    comps = {"LightGBM (group)": P_lgb, "deep CNN": np.load("cache/cnn_oof.npy"),
             "CovNet": np.load("cache/cnn3_oof.npy")}
    if _os.path.exists("cache/final_oof_v11.npy"):
        comps["v11 blend (after pseudo-labels)"] = np.load("cache/final_oof_v11.npy")
    yt = y[tl]
    print(f"{'model':34s} {'F1':>6s} {'NLL':>6s} {'ECE':>6s} {'best T':>7s} {'ECE@T':>6s}  mean conf / accuracy")
    for name, P in comps.items():
        Pt = P[tl]
        T = best_T(Pt, yt)
        print(f"{name:34s} {f1_score(yt, Pt.argmax(1), average='macro'):6.3f} {nll(Pt, yt):6.3f} "
              f"{ece(Pt, yt):6.3f} {T:7.2f} {ece(temper(Pt, T), yt):6.3f}  "
              f"{Pt.max(1).mean():.3f} / {(Pt.argmax(1) == yt).mean():.3f}")
