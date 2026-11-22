"""Per-file prototype EM: within each recording, alternate
  (1) class prototypes = mean Riemannian-tangent vector of the windows currently assigned to a class
  (2) reassign with the protocol counts, cost = -log P_model - beta * log-likelihood under the prototypes
Same honest protocol as propagate.py: choose settings on half the sessions, score on the other half."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import itertools
import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score

import lgbm
from common import LABELS, constrained, feature_cols


def counts_for(n):
    prior = np.array([0.1 if l != "rest" else 0.5 for l in LABELS])
    c = np.floor(prior * n).astype(int)
    for k in np.argsort(-(prior * n - c))[: n - c.sum()]:
        c[k] += 1
    return c


def assign(cost, counts):
    slots = np.repeat(np.arange(6), counts)
    r, c = linear_sum_assignment(cost[:, slots])
    out = np.empty(len(cost), int)
    out[r] = slots[c]
    return out


def proto_em(P, Z, dims=10, beta=0.5, iters=10, shrink=0.5):
    Z = np.nan_to_num((Z - Z.mean(0)) / (Z.std(0) + 1e-9))
    U, s, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    Z = U[:, :dims] * s[:dims]
    Z /= Z.std(0) + 1e-9
    logP = np.log(P + 1e-9)
    counts = counts_for(len(P))
    lab = assign(-logP, counts)
    for _ in range(iters):
        mu = np.stack([Z[lab == k].mean(0) if (lab == k).any() else Z.mean(0) for k in range(6)])
        resid = Z - mu[lab]
        var = shrink * resid.var(0) + (1 - shrink) * 1.0
        ll = -0.5 * (((Z[:, None] - mu[None]) ** 2) / var).sum(-1)
        new = assign(-(logP + beta * ll), counts)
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
    Zrm = d[[c for c in cols if c.startswith("rm_")]].to_numpy(float)
    S_all = np.unique(sess)
    f1 = lambda m, p: f1_score(y[m], p[m], average="macro")
    grid = list(itertools.product((5, 10, 15, 20), (0.2, 0.4, 0.8, 1.5, 3.0)))

    def run(keys, dims, beta):
        out = np.zeros(len(P), int)
        for s in keys:
            i = np.where(sess == s)[0]
            out[i] = proto_em(P[i], Zrm[i], dims, beta)
        return out

    allm = np.ones(len(y), bool)
    print(f"v11 argmax {f1(allm, P.argmax(1)):.4f}  constrained {f1(allm, constrained(P, sess)):.4f}")
    rows = []
    for dims, beta in grid:
        p = run(S_all, dims, beta)
        rows.append(dict(dims=dims, beta=beta, f1=f1(allm, p), f50=f1(grp == 50, p), f60=f1(grp == 60, p)))
    print(pd.DataFrame(rows).sort_values("f1", ascending=False).head(8).round(4).to_string(index=False))

    rng = np.random.default_rng(0)
    hon, base = [], []
    for _ in range(20):
        perm = rng.permutation(S_all)
        A, B = set(perm[:14]), set(perm[14:])
        for fit_s, ev_s in ((A, B), (B, A)):
            mf, me = np.isin(sess, list(fit_s)), np.isin(sess, list(ev_s))
            best = max(grid, key=lambda g: f1(mf, run(fit_s, *g)))
            hon.append(f1(me, run(ev_s, *best)))
            base.append(f1(me, P.argmax(1)))
    diff = np.array(hon) - np.array(base)
    print(f"\nhonest held-out: prototype EM {np.mean(hon):.4f} vs v11 {np.mean(base):.4f} "
          f"(gain {diff.mean():+.4f} +/- {diff.std() / np.sqrt(len(diff)):.4f})")
