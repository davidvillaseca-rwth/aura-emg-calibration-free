"""Per-file prototype strength from unsupervised cluster quality.

Prototype EM helps some recordings a lot (train_5 +0.31) and hurts others (train_8 -0.09). If a
label-free measure of a file's cluster quality predicts that, each file can get its own strength.
1. For every held-out session and strength multiplier k, the v14 prototype vote with beta x k
   (k = 0 is the plain count-constrained blend), on network runs A and B.
2. Label-free quality per file, computed like a test file (PCA-10 of standardised rm features,
   assignment = v14 prototype labels): Fisher ratio (between-class / within-class variance),
   agreement of prototype labels with the blend's constrained labels, mean blend confidence.
3. Rule: k = best fixed multiplier within each quality bin (bins by quantile). Honest estimate: learn
   the bin edges and per-bin k on a random half of the sessions, score on the other half (200 splits),
   gain vs v14 (per-group strength) averaged over runs A and B."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import lgbm
import transduce
from common import LABELS, constrained, feature_cols

G = json.load(open("cache/groups.json"))
tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
cols = feature_cols(tr)
tl = lgbm.testlike_mask(tr)
d = lgbm.norm_by(tr, cols, tl)[tl].reset_index(drop=True)
y = d.label.map(LABELS.index).to_numpy()
sess = d.session.to_numpy()
rm = d[[c for c in cols if c.startswith("rm_")]].to_numpy(float)
S = np.unique(sess)
RUNS = {"A": np.load("cache/final_oof_v11.npy")[tl], "B": np.load("cache/final_oof_covB.npy")[tl]}
KS = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def proto(P, Z, k):
    if k == 0:
        return constrained(P, np.zeros(len(P), int))
    return transduce.vote(P, Z, [(dm, b * k) for dm, b in transduce.VOTE_SETTINGS])


def quality(P, Z, lab):
    Zs = np.nan_to_num((Z - Z.mean(0)) / (Z.std(0) + 1e-9))
    U, s_, _ = np.linalg.svd(Zs - Zs.mean(0), full_matrices=False)
    Q = U[:, :10] * s_[:10]
    Q /= Q.std(0) + 1e-9
    mu = np.stack([Q[lab == c].mean(0) for c in range(6)])
    within = np.mean([(Q[lab == c] - mu[c]).var(0).mean() for c in range(6)])
    between = ((mu - Q.mean(0)) ** 2).mean()
    con = constrained(P, np.zeros(len(P), int))
    return {"fisher": between / within, "agree": (con == lab).mean(), "conf": P.max(1).mean()}


F1 = {}          # (run, session, k) -> F1
QQ = {}          # (run, session) -> quality dict
for r, P in RUNS.items():
    for s in S:
        i = np.where(sess == s)[0]
        for k in KS:
            F1[r, s, k] = f1_score(y[i], proto(P[i], rm[i], k), average="macro")
        QQ[r, s] = quality(P[i], rm[i], proto(P[i], rm[i], transduce.GROUP_STRENGTH[G[s]]))
v14 = {(r, s): F1[r, s, transduce.GROUP_STRENGTH[G[s]]] for r in RUNS for s in S}

tab = pd.DataFrame([{"run": r, "s": s, "g": G[s], **QQ[r, s], "best_k": max(KS, key=lambda k: F1[r, s, k]),
                     "gain_k1_vs_k0": F1[r, s, 1.0] - F1[r, s, 0], "v14": v14[r, s]} for r in RUNS for s in S])
print(tab[tab.run == "A"].sort_values("fisher").round(3).to_string(index=False))
for q in ("fisher", "agree", "conf"):
    print(f"corr({q}, prototype gain k1 vs k0): A {np.corrcoef(tab[tab.run=='A'][q], tab[tab.run=='A'].gain_k1_vs_k0)[0,1]:+.2f}"
          f"  B {np.corrcoef(tab[tab.run=='B'][q], tab[tab.run=='B'].gain_k1_vs_k0)[0,1]:+.2f}")

print("\nmean F1 over sessions per fixed k (A, B):")
for k in KS:
    print(f"  k={k:<4} A {np.mean([F1['A', s, k] for s in S]):.4f}  B {np.mean([F1['B', s, k] for s in S]):.4f}")
print(f"  v14 (50 Hz x1.5, 60 Hz x1)  A {np.mean([v14['A', s] for s in S]):.4f}  B {np.mean([v14['B', s] for s in S]):.4f}")

rng = np.random.default_rng(0)
for q in ("fisher", "agree", "conf"):
    for nb in (2, 3):
        gains = []
        for _ in range(200):
            half = rng.permutation(S)[: len(S) // 2]
            rest = np.setdiff1d(S, half)
            qv = {s: np.mean([QQ[r, s][q] for r in RUNS]) for s in S}
            edges = np.quantile([qv[s] for s in half], np.linspace(0, 1, nb + 1)[1:-1])
            b = lambda s: int(np.searchsorted(edges, qv[s]))
            kb = {}
            for bi in range(nb):
                hs = [s for s in half if b(s) == bi]
                kb[bi] = max(KS, key=lambda k: np.mean([F1[r, s, k] - v14[r, s] for r in RUNS for s in hs])) if hs else 1.0
            gains.append(np.mean([F1[r, s, kb[b(s)]] - v14[r, s] for r in RUNS for s in rest]))
        print(f"rule on {q:6s} with {nb} bins: honest gain vs v14 {np.mean(gains):+.4f} ± {np.std(gains) / np.sqrt(200):.4f}")
