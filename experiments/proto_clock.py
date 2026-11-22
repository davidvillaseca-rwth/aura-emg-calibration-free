"""Does adding the weak 'clock' (drift) features to the prototype space help?
Windows of the same gesture block share drift, so a little clock similarity might sharpen the
per-file prototypes. Paired per-session comparison against v12/v13 prototypes."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import lgbm
import transduce
from common import LABELS, feature_cols

tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
cols = feature_cols(tr)
tl = lgbm.testlike_mask(tr)
d = lgbm.norm_by(tr, cols, tl)[tl].reset_index(drop=True)
CL = pd.read_pickle("cache/clock_train.pkl").reset_index(drop=True)
assert (CL[["session", "seg"]].values == d[["session", "seg"]].values).all()
smooth = ["humabs_ch4", "floor_ch4", "floor_mean", "floor_ch6", "floor_ch5", "rows_per_s", "humabs_ch5",
          "humabs_ch7", "humabs_ch3", "floor_ch7", "floor_ch2", "floor_ch3"]
y = d.label.map(LABELS.index).to_numpy()
sess = d.session.to_numpy()
P = np.load("cache/final_oof_v11.npy")[tl]
rm = d[[c for c in cols if c.startswith("rm_")]].to_numpy(float)
clk = CL[smooth].to_numpy(float)


def block(Z):
    Z = np.nan_to_num((Z - Z.mean(0)) / (Z.std(0) + 1e-9))
    return Z / np.sqrt(Z.shape[1])


def run(lam):
    out = np.zeros(len(P), int)
    for s in np.unique(sess):
        i = np.where(sess == s)[0]
        Z = rm[i] if lam == 0 else np.hstack([block(rm[i]), lam * block(clk[i])])
        out[i] = transduce.vote(P[i], Z)
    return out


base = run(0)
S = np.unique(sess)
f = lambda p, s: f1_score(y[sess == s], p[sess == s], average="macro")
print(f"v13 prototypes (rm only): {f1_score(y, base, average='macro'):.4f}")
for lam in (0.25, 0.5, 1.0):
    p = run(lam)
    dif = np.array([f(p, s) - f(base, s) for s in S])
    print(f"rm + clock x{lam}: {f1_score(y, p, average='macro'):.4f}   per-session diff {dif.mean():+.4f} "
          f"+/- {dif.std() / np.sqrt(len(S)):.4f}, better {(dif > 0).sum()}, worse {(dif < 0).sum()}")
