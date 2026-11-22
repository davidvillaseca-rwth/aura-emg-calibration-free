"""A1. Per-session profile: sampling, mains, handedness, amplitude/SNR, optical label
agreement, and how each relates to the held-out score of the v5 pipeline."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import spearmanr

import lgbm  # noqa: E402
from common import LABELS  # noqa: E402

CH = [f"ch{i}" for i in range(1, 9)]
CURL = ["thumb_curl", "index_curl", "middle_curl", "ring_curl", "pinky_curl", "pinch", "openness", "thumb_up"]
FS = 250.0


def mains(X, fs_est):
    f, P = signal.welch(signal.detrend(X, axis=0), fs=FS, nperseg=512, axis=0)
    Pm = np.log(np.median(P, 1))
    r = Pm - signal.medfilt(Pm, 31)
    cand = {50: r[np.argmin(abs(f - 50))], 60: r[np.argmin(abs(f - 60))]}
    k = max(cand, key=cand.get)
    return k, round(cand[k], 1)


def segs(df):
    key = df.label_source.astype(str) + "|" + df.label.astype(str)
    sid = key.ne(key.shift()).cumsum()
    for _, g in df.groupby(sid, sort=False):
        if g.label_source.iloc[0] == "guided" and g.t.iloc[-1] - g.t.iloc[0] > 1.3:
            yield g


tr = pd.read_pickle("cache/feat_train.pkl")
tl = lgbm.testlike_mask(tr)
oof = np.load("cache/final_oof_v5.npy")
y = tr.label.map(LABELS.index).to_numpy()
from sklearn.metrics import f1_score  # noqa: E402

score = {s: f1_score(y[i], oof[i].argmax(1), average="macro")
         for s, i in tr[tl].groupby("session").indices.items()
         for i in [np.where(tl)[0][i]]}

rows, seg_rows = [], []
for f in sorted(glob.glob("cache/train/*.pkl"), key=lambda x: int(x.split("_")[-1][:-4])):
    s = os.path.basename(f)[:-4]
    df = pd.read_pickle(f)
    fs_est = len(df) / df.t.iloc[-1]
    hz, pk = mains(df[CH].values, fs_est)
    hand = df.loc[df.label_source == "guided", "handedness"].value_counts(normalize=True)
    rest_rms, gest_rms = [], []
    for g in segs(df):
        X = g[CH].values
        X = signal.sosfiltfilt(signal.butter(4, 20, "high", fs=FS, output="sos"),
                               signal.detrend(X - X.mean(0), axis=0), axis=0)
        n = len(X)
        Xc = X[n // 4: 3 * n // 4]                    # central part of the segment
        rms = np.sqrt((Xc ** 2).mean(0))
        lab = g.label.iloc[0]
        (rest_rms if lab == "rest" else gest_rms).append(rms)
        cur = g[CURL].iloc[len(g) // 4: 3 * len(g) // 4].mean()
        seg_rows.append(dict(session=s, label=lab, **cur.to_dict(),
                             present=g.optical_present.mean(), tot_rms=np.log(rms.mean())))
    rr, gr = np.array(rest_rms), np.array(gest_rms)
    rows.append(dict(session=s, fs_t=round(fs_est), mains=hz, mains_pk=pk,
                     right_hand=round(hand.get("Right", 0), 2),
                     rest_uV=round(float(np.median(rr.mean(1))), 1),
                     snr_db=round(float(20 * np.log10(np.median(gr.mean(1)) / np.median(rr.mean(1)))), 1),
                     cv_f1=round(score[s], 3)))
S = pd.DataFrame(rows).set_index("session")
SEG = pd.DataFrame(seg_rows)

# optical agreement: classify each gesture segment from its finger-curl profile with a
# leave-one-session-out nearest-centroid; low agreement = person did not do the gesture
# as instructed (or tracking failed).
G = SEG[SEG.label != "rest"].dropna(subset=CURL).reset_index(drop=True)
agree = []
for s in G.session.unique():
    trn, te = G[G.session != s], G[G.session == s]
    cen = trn.groupby("label")[CURL].mean()
    sd = trn[CURL].std()
    d = (((te[CURL].values[:, None, :] - cen.values[None]) / sd.values) ** 2).sum(-1)
    pred = cen.index.values[d.argmin(1)]
    agree.append((s, (pred == te.label.values).mean()))
S["optical_agree"] = pd.Series(dict(agree)).round(2)
S["rest_vs_gest_rms_overlap"] = SEG.groupby("session").apply(
    lambda g: round(float((g[g.label == "rest"].tot_rms.max() > g[g.label != "rest"].tot_rms).mean()), 2))

pd.set_option("display.width", 200)
print(S.sort_values("cv_f1").to_string())
print("\nSpearman correlation of per-session CV F1 with:")
for c in ["fs_t", "rest_uV", "snr_db", "optical_agree", "right_hand", "mains_pk", "rest_vs_gest_rms_overlap"]:
    r, p = spearmanr(S[c], S.cv_f1)
    print(f"  {c:26s} rho={r:+.2f}  p={p:.3f}")
print("\nmains 50 vs 60 Hz mean F1:", S.groupby("mains").cv_f1.agg(["mean", "count"]).round(3).to_dict())
print("\nGlobal finger-curl profile per gesture (centre of segment):")
print(SEG.groupby("label")[CURL].mean().round(2).to_string())
print("\nOptical-curl LOSO agreement per gesture:",
      G.assign(ok=0).pipe(lambda _: None))
S.to_csv("analysis/sessions.csv")
SEG.to_csv("analysis/segments.csv", index=False)
