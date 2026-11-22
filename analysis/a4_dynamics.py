"""A4. Temporal dynamics inside a gesture segment, and drift across the session."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal  # noqa: E402

CH = [f"ch{i}" for i in range(1, 9)]
FS = 250
BIN = 25                                     # 0.1 s at the true 250 Hz
PRE, POST = int(0.6 * FS), int(3.6 * FS)
HP = signal.butter(4, 20, "high", fs=FS, output="sos")
NOTCH = [signal.iirnotch(f0, 25, FS) for f0 in (50, 60, 100)]

env, imu, pat = {}, {}, {}
for f in sorted(glob.glob("cache/train/*.pkl")):
    df = pd.read_pickle(f).reset_index(drop=True)
    X = df[CH].to_numpy(float)
    X = X - X.mean(0)
    for b, a in NOTCH:
        X = signal.filtfilt(b, a, X, axis=0)
    X = signal.sosfiltfilt(HP, X, axis=0)
    if os.path.basename(f) == "train_5.pkl":
        X[:, 7] = 0
    acc = np.abs(np.diff(df[["ax", "ay", "az"]].to_numpy(float), axis=0, prepend=0)).sum(1)
    key = df.label_source.astype(str) + "|" + df.label.astype(str)
    sid = key.ne(key.shift()).cumsum()
    starts = df.groupby(sid).head(1)
    starts = starts[(starts.label_source == "guided")]
    nb = (PRE + POST) // BIN
    rest_level = []
    trials = []
    for i0, lab in zip(starts.index, starts.label):
        if lab == "rest" or i0 - PRE < 0 or i0 + POST > len(X):
            continue
        seg = X[i0 - PRE:i0 + POST]
        e = np.log(np.sqrt((seg[: nb * BIN].reshape(nb, BIN, 8) ** 2).mean(1)) + 1e-9)   # (nb, 8)
        a = acc[i0 - PRE:i0 + POST][: nb * BIN].reshape(nb, BIN).mean(1)
        trials.append((lab, e, a))
    base = np.median(np.stack([t[1][: PRE // BIN] for t in trials]), axis=(0, 1))   # pre-onset level
    abase = np.median(np.stack([t[2][: PRE // BIN] for t in trials]))
    plateau = {}
    for lab, e, a in trials:
        env.setdefault(lab, []).append((e - base).mean(1) * 20 / np.log(10))
        imu.setdefault(lab, []).append(a / (abase + 1e-9))
        pat.setdefault(lab, []).append(e - e.mean(1, keepdims=True))

t = (np.arange((PRE + POST) // BIN) * BIN - PRE) / FS + BIN / FS / 2
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for lab in env:
    axs[0].plot(t, np.mean(env[lab], 0), label=lab)
    axs[1].plot(t, np.mean(imu[lab], 0), label=lab)
for ax in axs:
    ax.axvspan(0.8 * 250 / 230, 2.2 * 250 / 230, color="gray", alpha=0.12)
    ax.axvline(0, c="k", lw=0.5)
axs[0].set_title("EMG envelope vs pre-onset (dB, avg channels)")
axs[1].set_title("Accelerometer activity vs pre-onset (ratio)")
axs[0].set_xlabel("s from segment start (true 250 Hz time)"); axs[1].set_xlabel("s")
axs[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig("analysis/fig_dynamics.png", dpi=120)

print("EMG envelope (dB above pre-onset), class mean at selected times:")
sel = [-0.3, 0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.3]
rows = {lab: [round(float(np.mean(env[lab], 0)[np.argmin(abs(t - s))]), 2) for s in sel] for lab in env}
print(pd.DataFrame(rows, index=sel).T.to_string())
print("\nAccelerometer activity ratio:")
rows = {lab: [round(float(np.mean(imu[lab], 0)[np.argmin(abs(t - s))]), 2) for s in sel] for lab in imu}
print(pd.DataFrame(rows, index=sel).T.to_string())

# when does the gesture-specific spatial pattern establish? correlate the per-bin
# channel pattern with the trial's own late-plateau pattern (1.0-2.5 s)
plt_idx = (t > 1.0) & (t < 2.5)
lat = []
for lab in pat:
    P = np.stack(pat[lab])                                   # (trials, nb, 8)
    ref = P[:, plt_idx].mean(1, keepdims=True)
    c = (P * ref).sum(-1) / (np.linalg.norm(P, axis=-1) * np.linalg.norm(ref, axis=-1) + 1e-9)
    lat.append(pd.Series(c.mean(0), index=t.round(2), name=lab))
LAT = pd.DataFrame(lat)
print("\nSpatial-pattern similarity to own plateau (cosine) at selected times:")
print(LAT.iloc[:, [np.argmin(abs(t - s)) for s in sel]].round(2).to_string())

# ---- drift: can rest windows tell which block of the session they come from?
import lgbm  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from common import feature_cols  # noqa: E402
import lightgbm as lgb  # noqa: E402

tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
cols = feature_cols(tr)
d = lgbm.norm_by(tr, cols, lgbm.testlike_mask(tr))
d = d[lgbm.testlike_mask(tr)].copy()
# block = the gesture block a window falls into (rest windows inherit the next gesture's block)
blocks = []
for s, g in d.groupby("session", sort=False):
    nxt = g.label.where(g.label != "rest").bfill().fillna("thumb-up")
    blocks.append(nxt)
d["block"] = pd.concat(blocks)
R = d[d.label == "rest"]
yb = R.block.astype("category").cat.codes.to_numpy()
pred = np.zeros(len(R), int)
for a, b in GroupKFold(7).split(R, yb, R.session):
    mdl = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, verbose=-1)
    pred[b] = mdl.fit(R.iloc[a][cols], yb[a]).predict(R.iloc[b][cols])
print(f"\nDrift test: predicting the block (1 of 5) from REST windows only: "
      f"accuracy {(pred == yb).mean():.3f} (chance 0.20)")
