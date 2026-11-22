"""A3. Where is the gesture information? Frequency (Fisher ratio per PSD bin), channels,
feature families (LightGBM gain), modality."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal  # noqa: E402

import lgbm  # noqa: E402
from common import LABELS, feature_cols  # noqa: E402

S = pd.read_csv("analysis/sessions.csv", index_col=0)
X = np.load("cache/raw_train.npz")["X"]               # cleaned, 250 Hz, 280 samples, 20 Hz HP
m = pd.read_pickle("cache/raw_train_meta.pkl")
tl = (((m.label == "rest") & (m.offset == 0.1)) | ((m.label != "rest") & (m.offset == 0.8))).to_numpy()
X, m = X[tl], m[tl].reset_index(drop=True)
y = m.label.to_numpy()

# ---- spectral Fisher ratio
f, P = signal.welch(X[:, :8], fs=250, nperseg=128, axis=-1)       # (n, 8, F)
L = np.log(P + 1e-12)
for s, i in m.groupby("session").indices.items():                # per-session z-score
    L[i] = (L[i] - L[i].mean(0)) / (L[i].std(0) + 1e-9)


def fisher(Z, lab):
    mu = Z.mean(0)
    cls = np.unique(lab)
    between = sum((lab == c).sum() * (Z[lab == c].mean(0) - mu) ** 2 for c in cls)
    within = sum(((Z[lab == c] - Z[lab == c].mean(0)) ** 2).sum(0) for c in cls)
    return between / (within + 1e-9)


out = {}
for name, msk in [("all 6 classes", np.ones(len(y), bool)), ("gestures only (5)", y != "rest")]:
    fr = fisher(L[msk], y[msk]).mean(0)                           # avg over channels
    out[name] = fr
grp = m.session.map(S.mains).to_numpy()
for gname in (50, 60):
    msk = (grp == gname) & (y != "rest")
    out[f"gestures, {gname} Hz group"] = fisher(L[msk], y[msk]).mean(0)

fig, ax = plt.subplots(figsize=(8, 4))
for k, v in out.items():
    ax.plot(f, v, label=k)
ax.axvline(50, ls=":", c="gray"); ax.axvline(60, ls=":", c="gray")
ax.set_xlabel("Hz"); ax.set_ylabel("Fisher ratio (log PSD, session z-scored)")
ax.set_title("Where gesture information sits in frequency"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("analysis/fig_spectral_fisher.png", dpi=120)
for k, v in out.items():
    top = f[np.argsort(-v)[:6]]
    bands = {b: round(float(v[(f >= b[0]) & (f < b[1])].mean()), 4)
             for b in [(0, 20), (20, 45), (45, 75), (75, 125)]}
    print(f"{k:24s} peak bins {np.sort(top).round(0)}  band means {bands}")

# ---- class-mean PSD shape (avg over channels and sessions)
fig, ax = plt.subplots(figsize=(8, 4))
for c in LABELS:
    ax.plot(f, L[y == c].mean((0, 1)), label=c)
ax.set_xlabel("Hz"); ax.set_ylabel("z-scored log PSD"); ax.legend(fontsize=8)
ax.set_title("Class-mean spectrum (session-normalised)")
fig.tight_layout(); fig.savefig("analysis/fig_class_spectra.png", dpi=120)

# ---- per channel: gesture discriminability of log RMS, per session then averaged
R = np.log(np.sqrt((X[:, :8] ** 2).mean(-1)) + 1e-9)
chf = []
for s, i in m.groupby("session").indices.items():
    i = i[y[i] != "rest"]
    Z = (R[i] - R[i].mean(0)) / (R[i].std(0) + 1e-9)
    chf.append(pd.Series(fisher(Z, y[i]), index=[f"ch{k+1}" for k in range(8)], name=s))
CHF = pd.DataFrame(chf)
print("\nPer-channel gesture Fisher (log RMS) - mean over sessions:", CHF.mean().round(2).to_dict())
print("  best channel per session varies:", CHF.idxmax(1).value_counts().to_dict())
print("  rest vs gesture amplitude step per channel (dB, median over sessions):",
      {f"ch{k+1}": round(float(np.median([20 / np.log(10) * (R[i][y[i] != 'rest', k].mean() - R[i][y[i] == 'rest', k].mean())
                                           for i in m.groupby('session').indices.values()])), 2) for k in range(8)})

# ---- IMU discriminability
I = X[:, 8:]
imu_std = np.log(I.std(-1) + 1e-9)
for s, i in m.groupby("session").indices.items():
    imu_std[i] = (imu_std[i] - imu_std[i].mean(0)) / (imu_std[i].std(0) + 1e-9)
print("\nIMU per-axis Fisher (log std, all classes):",
      dict(zip(["ax", "ay", "az", "gx", "gy", "gz"], fisher(imu_std, y).round(3))))
print("IMU per-axis Fisher (gestures only):",
      dict(zip(["ax", "ay", "az", "gx", "gy", "gz"], fisher(imu_std[y != "rest"], y[y != "rest"]).round(3))))

# ---- feature-family importance (LightGBM gain on full train)
tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
cols = feature_cols(tr)
d = lgbm.norm_by(tr, cols, lgbm.testlike_mask(tr))
mdl = lgbm.fit(d[cols].to_numpy(float), d.label.map(LABELS.index).to_numpy(), lgbm.sample_weights(d, 0.4))
gain = pd.Series(mdl.booster_.feature_importance("gain"), index=cols)


def fam(c):
    c = re.sub(r"_ch\d$", "", c)
    c = re.sub(r"_\d\d$", "", c)
    c = re.sub(r"^rm_b(\d)_\d+$", r"riemann_band\1", c)
    c = re.sub(r"^imu_(q\d|std|rng|dif|trend)_.*", r"imu_\1", c)
    return c


fg = gain.groupby(gain.index.map(fam)).sum().sort_values(ascending=False)
fg = (fg / fg.sum() * 100).round(1)
print("\nFeature-family share of LightGBM gain (%):")
print(fg.head(25).to_string())
print("Modality share: EMG %.1f%%, IMU %.1f%%, Riemann %.1f%%" % (
    fg[[k for k in fg.index if not k.startswith(("imu", "riemann"))]].sum(),
    fg[[k for k in fg.index if k.startswith("imu")]].sum(),
    fg[[k for k in fg.index if k.startswith("riemann")]].sum()))
print("Top 15 single features:", (gain.sort_values(ascending=False).head(15) / gain.sum() * 100).round(2).to_dict())
