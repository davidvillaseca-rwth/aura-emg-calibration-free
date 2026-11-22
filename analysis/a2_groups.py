"""A2. 50 Hz vs 60 Hz recording groups: do they differ, and does group-aware training help?
Leave-one-session-out LightGBM (feats + Riemann), test-like windows, no pseudo-labeling."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import lgbm  # noqa: E402
from common import LABELS, feature_cols  # noqa: E402

S = pd.read_csv("analysis/sessions.csv", index_col=0)
grp = S.mains.to_dict()
tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
cols = feature_cols(tr)
tl = lgbm.testlike_mask(tr)
d = lgbm.norm_by(tr, cols, tl)
X = d[cols].to_numpy(float)
y = d.label.map(LABELS.index).to_numpy()
sess = d.session.to_numpy()
g = np.array([grp[s] for s in sess])

res = []
for s in np.unique(sess):
    te = (sess == s) & tl
    other = sess != s
    variants = {
        "all": other,
        "same_group": other & (g == grp[s]),
        "all_upweight_same": other,
    }
    for name, m in variants.items():
        idx = np.where(m)[0]
        w = lgbm.sample_weights(d.iloc[idx], 0.4)
        if name == "all_upweight_same":
            w = w * np.where(g[idx] == grp[s], 3.0, 1.0)
        mdl = lgbm.fit(X[idx], y[idx], w, n_est=400)
        p = mdl.predict(X[te])
        res.append(dict(session=s, group=grp[s], variant=name, f1=f1_score(y[te], p, average="macro")))
R = pd.DataFrame(res)
print(R.pivot_table(index="group", columns="variant", values="f1", aggfunc="mean").round(3))
print(R.pivot_table(index="session", columns="variant", values="f1").assign(group=lambda x: x.index.map(grp))
      .sort_values(["group", "all"]).round(2).to_string())
R.to_csv("analysis/groups.csv", index=False)
