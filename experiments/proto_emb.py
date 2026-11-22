"""Prototype EM in different spaces: Riemannian tangent (v12), the CovNet embedding, or both.
Embeddings come from session-held-out CovNet models (cnn.py cv with CNN_TAG=_embcov)."""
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


def block(Z):
    Z = np.nan_to_num((Z - Z.mean(0)) / (Z.std(0) + 1e-9))
    return Z / np.sqrt(Z.shape[1])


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
    emb = np.load(_sys.argv[1] if len(_sys.argv) > 1 else "cache/cnn_embcov_emb_oof.npy")[tl]
    spaces = {"rm (v12)": lambda i: rm[i], "CovNet embedding": lambda i: emb[i],
              "rm + embedding": lambda i: np.hstack([block(rm[i]), block(emb[i])])}
    S_all = np.unique(sess)
    f1 = lambda m, p: f1_score(y[m], p[m], average="macro")
    grid = list(itertools.product(spaces, (6, 10, 15), (0.4, 0.8, 1.2)))

    def run(keys, sp, dims, beta):
        out = np.zeros(len(P), int)
        for s in keys:
            i = np.where(sess == s)[0]
            out[i] = transduce.proto_em(P[i], spaces[sp](i), dims, beta)
        return out

    allm = np.ones(len(y), bool)
    rows = []
    for g in grid:
        p = run(S_all, *g)
        rows.append(dict(space=g[0], dims=g[1], beta=g[2], f1=f1(allm, p), f50=f1(grp == 50, p), f60=f1(grp == 60, p)))
    print(pd.DataFrame(rows).sort_values("f1", ascending=False).head(10).round(4).to_string(index=False))
    rng = np.random.default_rng(0)
    for cand in ("CovNet embedding", "rm + embedding"):
        sub = [g for g in grid if g[0] == cand]
        diffs = []
        for _ in range(10):
            perm = rng.permutation(S_all)
            A, B = set(perm[:14]), set(perm[14:])
            for fit_s, ev_s in ((A, B), (B, A)):
                mf, me = np.isin(sess, list(fit_s)), np.isin(sess, list(ev_s))
                best = max(sub, key=lambda g: f1(mf, run(fit_s, *g)))
                diffs.append(f1(me, run(ev_s, *best)) - f1(me, run(ev_s, "rm (v12)", 10, 0.8)))
        diffs = np.array(diffs)
        print(f"honest: {cand} vs v12 prototypes: {diffs.mean():+.4f} +/- {diffs.std() / np.sqrt(len(diffs)):.4f}")
