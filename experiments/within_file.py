"""Do windows of the same gesture cluster within one recording (same person, same block)?
kNN label purity inside each session, for several representations, on test-like windows.
High purity means within-file clustering / label propagation can fix cross-person errors."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))

import numpy as np
import pandas as pd

import lgbm
from common import LABELS, feature_cols

tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
cols = feature_cols(tr)
tl = lgbm.testlike_mask(tr)
d = lgbm.norm_by(tr, cols, tl)[tl].reset_index(drop=True)
y = d.label.to_numpy()
P = np.load("cache/final_oof_v11.npy")[tl]
reps = {
    "all features": [c for c in cols],
    "Riemann tangent (rm_*)": [c for c in cols if c.startswith("rm_")],
    "Riemann band 75-115 Hz": [c for c in cols if c.startswith("rm_b2")],
    "channel log-RMS + rel": [c for c in cols if "lrms_ch" in c or "lrel_ch" in c],
    "low-freq drift (lf_*)": [c for c in cols if c.startswith("lf_")],
    "v11 probabilities": None,
}
for k in (1, 3, 5):
    print(f"\nk={k}: fraction of a gesture window's k nearest same-session gesture windows with the same label "
          f"(chance ~{5/29:.2f}; 5 other windows of the same class among 29)")
    for name, cs in reps.items():
        pur = []
        for s, i in d.groupby("session").indices.items():
            i = i[y[i] != "rest"]
            Z = P[i] if cs is None else d.loc[i, cs].to_numpy(float)
            Z = np.nan_to_num((Z - Z.mean(0)) / (Z.std(0) + 1e-9))
            D = ((Z[:, None] - Z[None]) ** 2).sum(-1)
            np.fill_diagonal(D, np.inf)
            nn = np.argsort(D, 1)[:, :k]
            pur.append((y[i][nn] == y[i][:, None]).mean())
        print(f"  {name:26s} {np.mean(pur):.3f}   (worst session {np.min(pur):.2f})")
