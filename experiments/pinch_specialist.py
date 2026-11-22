"""Pinch-vs-rest specialist: a binary LightGBM trained only on pinch and rest windows
(same features, same session normalisation, same folds). Its log-odds re-weight the
main model's pinch-vs-rest decision. Evaluated on the v9 out-of-fold predictions."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

import lgbm  # noqa: E402
from common import LABELS, feature_cols  # noqa: E402

G = json.load(open("cache/groups.json"))
tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
cols = feature_cols(tr)
tl = lgbm.testlike_mask(tr)
d = lgbm.norm_by(tr, cols, tl)
X = d[cols].to_numpy(float)
y = d.label.map(LABELS.index).to_numpy()
sess = d.session.to_numpy()
grp = np.array([G[s] for s in sess])
PI, RE = LABELS.index("pinch"), LABELS.index("rest")

spec = np.full(len(d), np.nan)                     # P(pinch | pinch or rest)
for trn, val in GroupKFold(7).split(d, y, sess):   # same folds as final.py
    val = val[tl[val]]
    for g in np.unique(grp[val]):
        k = trn[(grp[trn] == g) & np.isin(y[trn], [PI, RE])]
        w = lgbm.sample_weights(d.iloc[k], 0.4)
        mdl = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=30,
                                 feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5,
                                 verbose=-1).fit(X[k], (y[k] == PI).astype(int), sample_weight=w)
        v = val[grp[val] == g]
        spec[v] = mdl.predict_proba(X[v])[:, 1]

P = np.load("cache/final_oof_v9.npy")[tl]
s = spec[tl]
yy = y[tl]
gg = grp[tl]
base = f1_score(yy, P.argmax(1), average="macro")
print(f"v9 baseline macro F1 {base:.4f}  pinch F1 {f1_score(yy, P.argmax(1), average=None)[PI]:.3f}")
for a in (0.25, 0.5, 1.0):
    L = np.log(P + 1e-9)
    lo = np.log(s + 1e-6) - np.log(1 - s + 1e-6)
    L2 = L.copy()
    L2[:, PI] += a * lo / 2
    L2[:, RE] -= a * lo / 2
    p2 = L2.argmax(1)
    print(f"specialist weight {a}: macro F1 {f1_score(yy, p2, average='macro'):.4f}  "
          f"pinch F1 {f1_score(yy, p2, average=None)[PI]:.3f}  "
          f"by group {[round(f1_score(yy[gg == g], p2[gg == g], average='macro'), 3) for g in (50, 60)]}")
np.save("cache/pinch_spec_oof.npy", spec)
