"""Quick LightGBM CV: down-weight training windows whose camera curls contradict the label."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import os, sys
import numpy as np, pandas as pd
import lgbm
from common import feature_cols, LABELS
from labelq import quality
from sklearn.metrics import f1_score
tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
cols = feature_cols(tr)
q, agree = quality()
orig = lgbm.sample_weights
for name, fn in [("baseline", None),
                 ("gesture windows: disagree x0.4", lambda lab, q, a: np.where((lab != "rest") & ~a, 0.4, 1.0)),
                 ("all windows: disagree x0.4", lambda lab, q, a: np.where(~a, 0.4, 1.0)),
                 ("soft: 0.3+0.7*q (gestures)", lambda lab, q, a: np.where(lab != "rest", 0.3 + 0.7 * np.nan_to_num(q, nan=1), 1.0))]:
    if fn is None:
        lgbm.sample_weights = orig
    else:
        mult = pd.Series(fn(tr.label.values, q, agree), index=tr.index)
        lgbm.sample_weights = lambda df, s, _m=mult: orig(df, s) * _m.loc[df.index].values
    a, c, per = lgbm.run(tr, cols, sigma=0.4, return_oof=False)
    _, _, _, oof = lgbm.run(tr, cols, sigma=0.4, return_oof=True) if False else (None, None, None, None)
    print(f"{name:34s} argmax={a:.4f} constrained={c:.4f}", flush=True)
