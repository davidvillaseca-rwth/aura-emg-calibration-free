"""Within one session, which feature space separates the 6 pinch windows from the 30 rest windows?
For each space: kNN purity of pinch windows among the session's pinch+rest windows (chance 5/35),
and the within-session Fisher score of single features (which ones separate pinch/rest consistently)."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))

import numpy as np
import pandas as pd

import lgbm
from common import feature_cols

tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
cols = feature_cols(tr)
tl = lgbm.testlike_mask(tr)
d = lgbm.norm_by(tr, cols, tl)[tl].reset_index(drop=True)
CL = pd.read_pickle("cache/clock_train.pkl").reset_index(drop=True)
emb = np.load("cache/cnn_embcov_emb_oof.npy")[tl]
P = np.load("cache/final_oof_v11.npy")[tl]
LAB = np.array(d.label.astype(str).tolist(), dtype=object)
fam = {
    "rm (all bands)": [c for c in cols if c.startswith("rm_")],
    "rm band 20-45": [c for c in cols if c.startswith("rm_b1")],
    "rm band 45-75": [c for c in cols if c.startswith("rm_b2")],
    "rm band 75-115": [c for c in cols if c.startswith("rm_b3")],
    "rm broadband": [c for c in cols if c.startswith("rm_b0")],
    "channel corr": [c for c in cols if "corr" in c],
    "log-RMS / rel": [c for c in cols if "lrms" in c or "lrel" in c],
    "spectral (bp, mdf, mnf)": [c for c in cols if c.startswith(("h_bp", "h_mdf", "h_mnf"))],
    "IMU": [c for c in cols if c.startswith("imu_")],
    "temporal quarters": [c for c in cols if c.startswith("h_q")],
}
spaces = {k: d[v].to_numpy(float) for k, v in fam.items()}
spaces["CovNet embedding"] = emb
spaces["model probabilities"] = P
spaces["clock / drift"] = CL[[c for c in CL.columns if c not in ("session", "seg", "label", "t0")]].to_numpy(float)
print("kNN purity of pinch among pinch+rest windows in the same session (k=3; chance 0.14):")
for name, Zall in spaces.items():
    pur = []
    for s, i in d.groupby("session").indices.items():
        i = i[np.isin(LAB[i], ["pinch", "rest"])]
        Z = np.nan_to_num((Zall[i] - Zall[i].mean(0)) / (Zall[i].std(0) + 1e-9))
        D = ((Z[:, None] - Z[None]) ** 2).sum(-1)
        np.fill_diagonal(D, np.inf)
        nn = np.argsort(D, 1)[:, :3]
        lab = LAB[i]
        pi = lab == "pinch"
        pur.append((lab[nn[pi]] == "pinch").mean())
    print(f"  {name:24s} {np.mean(pur):.3f}")
# single features: within-session effect size |pinch mean - rest mean| / pooled sd, averaged
eff = {}
for c in cols:
    e = []
    for s, g in d.groupby("session"):
        a, b = g.loc[g.label == "pinch", c], g.loc[g.label == "rest", c]
        sd = np.sqrt((a.var() + b.var()) / 2) + 1e-9
        e.append(abs(a.mean() - b.mean()) / sd)
    eff[c] = np.nanmean(e)
E = pd.Series(eff).sort_values(ascending=False)
print("\nfeatures with the largest within-session pinch-vs-rest effect size (Cohen's d):")
print(E.head(15).round(2).to_string())
