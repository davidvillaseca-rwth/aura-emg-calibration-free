"""Within-file label propagation on a kNN graph in Riemannian covariance space.

For every recording (a test file, or a held-out training session): build a symmetric kNN graph
over its windows, smooth the model's probabilities over the graph
    F <- alpha * S F + (1 - alpha) * P      (S = normalised adjacency)
and predict argmax, or the protocol-constrained assignment (30 rest + 6 per gesture).
Honest evaluation: parameters are picked on one half of the sessions and scored on the other.
"""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import lgbm
from common import LABELS, constrained, feature_cols


def propagate(P, Z, k=5, alpha=0.7, iters=30):
    Z = np.nan_to_num((Z - Z.mean(0)) / (Z.std(0) + 1e-9))
    D = ((Z[:, None] - Z[None]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, 1)[:, :k]
    W = np.zeros_like(D)
    W[np.repeat(np.arange(len(Z)), k), nn.ravel()] = 1.0
    W = np.maximum(W, W.T)
    dg = W.sum(1)
    S = W / np.sqrt(np.outer(dg, dg) + 1e-12)
    F = P.copy()
    for _ in range(iters):
        F = alpha * S @ F + (1 - alpha) * P
    return F / F.sum(1, keepdims=True)


def run(P, Zall, sess, keys, k, alpha, cons):
    out = np.zeros(len(P), int)
    for s in keys:
        i = np.where(sess == s)[0]
        F = propagate(P[i], Zall[i], k, alpha) if alpha > 0 else P[i]
        out[i] = constrained(F, sess[i]) if cons else F.argmax(1)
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
    reps = {"rm": [c for c in cols if c.startswith("rm_")], "all": cols}
    grid = list(itertools.product(reps, (3, 5, 8), (0.3, 0.5, 0.7, 0.85), (False, True)))
    S_all = np.unique(sess)
    f1 = lambda m, p: f1_score(y[m], p[m], average="macro")

    # full-data table (optimistic, for orientation)
    base = {c: run(P, None, sess, S_all, 0, 0, c) for c in (False, True)}
    print(f"v11 baseline: argmax {f1(np.ones(len(y), bool), base[False]):.4f}  "
          f"constrained {f1(np.ones(len(y), bool), base[True]):.4f}")
    res = []
    for rep, k, a, c in grid:
        Z = d[reps[rep]].to_numpy(float)
        p = run(P, Z, sess, S_all, k, a, c)
        res.append(dict(rep=rep, k=k, alpha=a, constrained=c, f1=f1(np.ones(len(y), bool), p),
                        f50=f1(grp == 50, p), f60=f1(grp == 60, p)))
    R = pd.DataFrame(res).sort_values("f1", ascending=False)
    print(R.head(10).round(4).to_string(index=False))

    # honest estimate: pick the best setting on half the sessions, score on the other half
    rng = np.random.default_rng(0)
    hon, hon_base = [], []
    for rep_i in range(20):
        perm = rng.permutation(S_all)
        A, B = set(perm[:14]), set(perm[14:])
        for fit_s, ev_s in ((A, B), (B, A)):
            mf = np.isin(sess, list(fit_s)); me = np.isin(sess, list(ev_s))
            best, bf = None, -1
            for rep, k, a, c in grid:
                Z = d[reps[rep]].to_numpy(float)
                v = f1(mf, run(P, Z, sess, fit_s, k, a, c))
                if v > bf:
                    best, bf = (rep, k, a, c), v
            rep, k, a, c = best
            hon.append(f1(me, run(P, d[reps[rep]].to_numpy(float), sess, ev_s, k, a, c)))
            hon_base.append(f1(me, base[False]))
    print(f"\nhonest held-out estimate: propagation {np.mean(hon):.4f} vs v11 {np.mean(hon_base):.4f} "
          f"(gain {np.mean(hon) - np.mean(hon_base):+.4f} +/- {np.std(np.array(hon) - np.array(hon_base)) / np.sqrt(len(hon)):.4f})")
