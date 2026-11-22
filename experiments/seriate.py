"""Can the clock features put a file's windows back in time order?
Per training session (test-like windows), compare the recovered order with the true order
(|Spearman rho|; 0 = no information, 1 = perfect):
  (a) best single clock feature
  (b) spectral seriation (Fiedler vector of a similarity graph) on the smoothest clock features
  (c) ridge regression predicting time position from clock features, trained on other sessions
      (features z-scored within each session)
Also: how well can we tell which of the 5 gesture blocks a gesture window belongs to?"""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV

TR = pd.read_pickle("cache/clock_train.pkl")
feats = [c for c in TR.columns if c not in ("session", "seg", "label", "t0")]
TR[feats] = TR.groupby("session")[feats].transform(lambda x: (x - x.mean()) / (x.std() + 1e-9)).fillna(0)
TR["pos"] = TR.groupby("session").t0.rank(pct=True)
smooth = ["humabs_ch4", "floor_ch4", "floor_mean", "floor_ch6", "floor_ch5", "rows_per_s", "humabs_ch5",
          "humabs_ch7", "humabs_ch3", "floor_ch7", "floor_ch2", "floor_ch3", "hum_ch4", "humabs_ch2",
          "hum_ch5", "humabs_ch6", "hum_mean", "hum_ch3"]


def fiedler(Z):
    D = ((Z[:, None] - Z[None]) ** 2).sum(-1)
    W = np.exp(-D / np.median(D[D > 0]))
    L = np.diag(W.sum(1)) - W
    _, V = np.linalg.eigh(L)
    return V[:, 1]


res = {"best single feature": [], "Fiedler seriation": [], "ridge (other sessions)": []}
for s, g in TR.groupby("session"):
    pos = g.pos.to_numpy()
    res["best single feature"].append(max(abs(spearmanr(g[c], pos)[0]) for c in smooth))
    res["Fiedler seriation"].append(abs(spearmanr(fiedler(g[smooth].to_numpy()), pos)[0]))
    oth = TR[TR.session != s]
    m = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(oth[feats], oth.pos)
    res["ridge (other sessions)"].append(spearmanr(m.predict(g[feats]), pos)[0])
for k, v in res.items():
    print(f"{k:24s} rank correlation with true time: mean {np.mean(v):.3f}  (min {np.min(v):.2f}, max {np.max(v):.2f})")

# block identification for gesture windows: 5 blocks of 6, nearest-time grouping
G = TR[TR.label != "rest"].copy()
G["block"] = G.groupby("session").t0.rank(method="first").sub(1).floordiv(6).astype(int)
acc = []
for s, g in G.groupby("session"):
    oth = TR[TR.session != s]
    m = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(oth[feats], oth.pos)
    pred_rank = pd.Series(m.predict(g[feats])).rank(method="first").sub(1).floordiv(6).astype(int).to_numpy()
    acc.append((pred_rank == g.block.to_numpy()).mean())
print(f"\ngesture block (1 of 5) from predicted time: accuracy {np.mean(acc):.3f} (chance 0.20)")
