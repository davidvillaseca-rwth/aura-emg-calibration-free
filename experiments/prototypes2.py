"""Prototype EM variants: diagonal vs shared full covariance (LDA-like), feature sets, dims, beta.
Full-data scores for orientation, then an honest split-half estimate for the best variants."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import lgbm
import transduce
from common import LABELS, feature_cols


def proto_em2(P, Z, dims=10, beta=0.8, cov="diag", iters=15, shrink=0.5):
    Z = np.nan_to_num((Z - Z.mean(0)) / (Z.std(0) + 1e-9))
    U, s, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    Z = U[:, :dims] * s[:dims]
    Z /= Z.std(0) + 1e-9
    logP = np.log(P + 1e-9)
    counts = transduce.counts_for(len(P))
    lab = transduce._assign(-logP, counts)
    for _ in range(iters):
        mu = np.stack([Z[lab == k].mean(0) if (lab == k).any() else Z.mean(0) for k in range(6)])
        R = Z - mu[lab]
        if cov == "diag":
            var = shrink * R.var(0) + (1 - shrink)
            ll = -0.5 * (((Z[:, None] - mu[None]) ** 2) / var).sum(-1)
        else:                                   # shared full covariance, shrunk toward identity
            C = shrink * np.cov(R.T) + (1 - shrink) * np.eye(dims)
            Ci = np.linalg.inv(C)
            D = Z[:, None] - mu[None]
            ll = -0.5 * np.einsum("nkd,de,nke->nk", D, Ci, D)
        new = transduce._assign(-(logP + beta * ll), counts)
        if (new == lab).all():
            break
        lab = new
    return lab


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
    fsets = {"rm": [c for c in cols if c.startswith("rm_")],
             "rm+corr": [c for c in cols if c.startswith(("rm_", "c_corr", "h_corr"))],
             "rm b0+b3": [c for c in cols if c.startswith(("rm_b0", "rm_b3"))]}
    Zs = {k: d[v].to_numpy(float) for k, v in fsets.items()}
    S_all = np.unique(sess)
    f1 = lambda m, p: f1_score(y[m], p[m], average="macro")
    grid = list(itertools.product(fsets, (6, 8, 10, 12), (0.5, 0.8, 1.2), ("diag", "full")))

    def run(keys, fs, dims, beta, cov):
        out = np.zeros(len(P), int)
        for s in keys:
            i = np.where(sess == s)[0]
            out[i] = proto_em2(P[i], Zs[fs][i], dims, beta, cov)
        return out

    allm = np.ones(len(y), bool)
    rows = []
    for g in grid:
        p = run(S_all, *g)
        rows.append(dict(zip(("feats", "dims", "beta", "cov"), g), f1=f1(allm, p), f50=f1(grp == 50, p), f60=f1(grp == 60, p)))
    R = pd.DataFrame(rows).sort_values("f1", ascending=False)
    print("reference: current transduce (rm, 10, 0.8, diag) = 0.8029")
    print(R.head(10).round(4).to_string(index=False))
    rng = np.random.default_rng(0)
    hon, base = [], []
    for _ in range(10):
        perm = rng.permutation(S_all)
        A, B = set(perm[:14]), set(perm[14:])
        for fit_s, ev_s in ((A, B), (B, A)):
            mf, me = np.isin(sess, list(fit_s)), np.isin(sess, list(ev_s))
            best = max(grid, key=lambda g: f1(mf, run(fit_s, *g)))
            hon.append(f1(me, run(ev_s, *best)))
            base.append(f1(me, run(ev_s, "rm", 10, 0.8, "diag")))
    diff = np.array(hon) - np.array(base)
    print(f"\nhonest: searched variants vs current transduce: {diff.mean():+.4f} +/- {diff.std() / np.sqrt(len(diff)):.4f}")
