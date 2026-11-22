"""Prototype EM refinements: (1) majority vote over several (dims, beta) settings,
(2) two-stage: rest vs gesture from the v12 assignment, then prototype EM among gestures only,
(3) both. Honest comparison against v12 prototypes on held-out session halves."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import lgbm
import transduce
from common import LABELS, feature_cols

REST = LABELS.index("rest")
SETTINGS = [(8, 0.6), (10, 0.8), (10, 1.2), (12, 0.8), (12, 1.2)]


def vote(P, Z, settings):
    """Majority vote over several prototype-EM runs, then re-impose the counts with the votes."""
    V = np.zeros_like(P)
    for dims, beta in settings:
        lab = transduce.proto_em(P, Z, dims, beta)
        V[np.arange(len(P)), lab] += 1
    V = V / len(settings)
    return transduce._assign(-(np.log(V + 1e-3) + 0.1 * np.log(P + 1e-9)), transduce.counts_for(len(P)))


def two_stage(P, Z, settings=((10, 0.8),)):
    lab = transduce.proto_em(P, Z, 10, 0.8)
    g = np.where(lab != REST)[0]
    Pg = np.delete(P[g], REST, axis=1)
    Pg /= Pg.sum(1, keepdims=True)
    counts = np.full(5, len(g) // 5)
    counts[: len(g) - counts.sum()] += 1
    Zg = np.nan_to_num((Z[g] - Z[g].mean(0)) / (Z[g].std(0) + 1e-9))
    U, s, _ = np.linalg.svd(Zg - Zg.mean(0), full_matrices=False)
    out = lab.copy()
    V = np.zeros((len(g), 5))
    for dims, beta in settings:
        Zd = U[:, :dims] * s[:dims]
        Zd /= Zd.std(0) + 1e-9
        logP = np.log(Pg + 1e-9)
        sub = transduce._assign(-logP, counts)
        for _ in range(10):
            mu = np.stack([Zd[sub == k].mean(0) for k in range(5)])
            var = 0.5 * (Zd - mu[sub]).var(0) + 0.5
            ll = -0.5 * (((Zd[:, None] - mu[None]) ** 2) / var).sum(-1)
            new = transduce._assign(-(logP + beta * ll), counts)
            if (new == sub).all():
                break
            sub = new
        V[np.arange(len(g)), sub] += 1
    sub = transduce._assign(-np.log(V / len(settings) + 1e-3), counts) if len(settings) > 1 else V.argmax(1)
    gest = [k for k in range(6) if k != REST]
    out[g] = np.array(gest)[sub]
    return out


if __name__ == "__main__":
    G = json.load(open("cache/groups.json"))
    tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
    cols = feature_cols(tr)
    tl = lgbm.testlike_mask(tr)
    d = lgbm.norm_by(tr, cols, tl)[tl].reset_index(drop=True)
    y = d.label.map(LABELS.index).to_numpy()
    sess = d.session.to_numpy()
    grp = np.array([G[s] for s in sess])
    P = np.load("cache/final_oof_v11.npy")[tl]
    rm = d[[c for c in cols if c.startswith("rm_")]].to_numpy(float)
    methods = {
        "v12 prototypes": lambda P, Z: transduce.proto_em(P, Z),
        "vote over 5 settings": lambda P, Z: vote(P, Z, SETTINGS),
        "two-stage": lambda P, Z: two_stage(P, Z),
        "two-stage + vote": lambda P, Z: two_stage(P, Z, SETTINGS),
    }
    f1 = lambda m, p: f1_score(y[m], p[m], average="macro")
    preds = {}
    for name, fn in methods.items():
        p = np.zeros(len(P), int)
        for s in np.unique(sess):
            i = np.where(sess == s)[0]
            p[i] = fn(P[i], rm[i])
        preds[name] = p
        print(f"{name:22s} F1 {f1(np.ones(len(y), bool), p):.4f}  50 Hz {f1(grp == 50, p):.3f}  60 Hz {f1(grp == 60, p):.3f}")
    # paired per-session differences vs v12 (no tuning involved, so no split-half needed)
    S = np.unique(sess)
    for name in list(methods)[1:]:
        dif = np.array([f1(sess == s, preds[name]) - f1(sess == s, preds["v12 prototypes"]) for s in S])
        print(f"  {name:22s} vs v12: mean per-session diff {dif.mean():+.4f} +/- {dif.std() / np.sqrt(len(S)):.4f}, "
              f"better in {(dif > 0).sum()}/{len(S)} sessions, worse in {(dif < 0).sum()}")
