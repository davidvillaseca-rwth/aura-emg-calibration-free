"""Quick LightGBM CV: down-weight training windows whose camera curls contradict the label."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
import exp
from train import feature_cols, LABELS
from labelq import quality
from sklearn.metrics import f1_score
tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
cols = feature_cols(tr)
q, agree = quality()
orig = exp.sample_weights
for name, fn in [("baseline", None),
                 ("gesture windows: disagree x0.4", lambda lab, q, a: np.where((lab != "rest") & ~a, 0.4, 1.0)),
                 ("all windows: disagree x0.4", lambda lab, q, a: np.where(~a, 0.4, 1.0)),
                 ("soft: 0.3+0.7*q (gestures)", lambda lab, q, a: np.where(lab != "rest", 0.3 + 0.7 * np.nan_to_num(q, nan=1), 1.0))]:
    if fn is None:
        exp.sample_weights = orig
    else:
        mult = pd.Series(fn(tr.label.values, q, agree), index=tr.index)
        exp.sample_weights = lambda df, s, _m=mult: orig(df, s) * _m.loc[df.index].values
    a, c, per = exp.run(tr, cols, sigma=0.4, return_oof=False)
    _, _, _, oof = exp.run(tr, cols, sigma=0.4, return_oof=True) if False else (None, None, None, None)
    print(f"{name:34s} argmax={a:.4f} constrained={c:.4f}", flush=True)
