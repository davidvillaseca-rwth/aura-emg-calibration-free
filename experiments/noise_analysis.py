"""What noise is in the EMG? Uses the cleaned network arrays (250 Hz, notched, 20 Hz high-pass,
280-sample crop) on test-like windows.
1. Spectral: narrow peaks in the median rest spectrum beyond the mains frequencies already notched.
2. Spatial: eigenvalue spectrum of each session's rest covariance - how much power sits in shared
   components - and whether those components change between rest and gestures (signal) or not (noise).
3. Artifacts: fraction of windows with spikes (samples > 8 robust SDs)."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))

import numpy as np
import pandas as pd
from scipy import signal

X = np.load("cache/raw_train.npz")["X"][:, :8].astype(float)
m = pd.read_pickle("cache/raw_train_meta.pkl")
tl = (((m.label == "rest") & (m.offset == 0.1)) | ((m.label != "rest") & (m.offset == 0.8))).to_numpy()
X, m = X[tl], m[tl].reset_index(drop=True)
rest = (m.label == "rest").to_numpy()

# 1. spectral peaks
f, P = signal.welch(X, fs=250, nperseg=128, axis=-1)
peaks = {}
for s, i in m.groupby("session").indices.items():
    r = i[rest[i]]
    S = np.log(np.median(P[r].mean(1), 0))
    base = signal.medfilt(S, 9)
    for k in signal.find_peaks(S - base, height=0.4)[0]:
        if f[k] > 22:
            peaks.setdefault(round(f[k]), []).append(s)
print("1. narrow spectral peaks in rest windows (freq Hz: number of sessions):")
print({k: len(v) for k, v in sorted(peaks.items(), key=lambda kv: -len(kv[1]))[:12]})

# 2. spatial structure
ev_share, signal_ratio = [], []
for s, i in m.groupby("session").indices.items():
    r, g = i[rest[i]], i[~rest[i]]
    C = np.einsum("nct,ndt->cd", X[r], X[r]) / (len(r) * X.shape[-1])
    w, V = np.linalg.eigh(C)
    w, V = w[::-1], V[:, ::-1]
    ev_share.append(w / w.sum())
    # power of each rest component during gestures vs during rest (>1 => carries gesture signal)
    pr = np.array([np.mean((np.einsum("c,nct->nt", V[:, k], X[r])) ** 2) for k in range(8)])
    pg = np.array([np.mean((np.einsum("c,nct->nt", V[:, k], X[g])) ** 2) for k in range(8)])
    signal_ratio.append(pg / pr)
ev = np.mean(ev_share, 0)
sr = np.mean(signal_ratio, 0)
print("\n2. rest covariance eigen-components (largest first):")
print("   share of rest power  :", np.round(ev, 3))
print("   gesture/rest power   :", np.round(sr, 2), " (about 1 = pure noise, >1 = carries gesture signal)")
print("   common-mode loading of component 1 (|mean weight| / rms weight):",
      round(float(np.mean([abs(np.linalg.eigh(np.einsum('nct,ndt->cd', X[i[rest[i]]], X[i[rest[i]]]))[1][:, -1].mean())
                           / np.sqrt((np.linalg.eigh(np.einsum('nct,ndt->cd', X[i[rest[i]]], X[i[rest[i]]]))[1][:, -1] ** 2).mean())
                           for s, i in m.groupby('session').indices.items()])), 2), "(1 = identical on all channels)")

# 3. spikes
med = np.median(np.abs(X), axis=-1, keepdims=True) / 0.6745 + 1e-9
spk = (np.abs(X) > 8 * med).any(-1).any(-1)
print(f"\n3. windows with spikes (> 8 robust SD on any channel): {spk.mean():.3f}  "
      f"(rest {spk[rest].mean():.3f}, gestures {spk[~rest].mean():.3f})")
