"""Is a file one recording or two? Cluster its windows into 2 groups on recording "fingerprints"
(things that differ between sessions but not between gestures: per-channel noise floor, mains hum
strength, low-frequency drift, sampling-rate estimate) and check how clean the split is.
Control: single training sessions (should not split cleanly) and pairs of training sessions glued
together (should split cleanly)."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

CH = [f"ch{i}" for i in range(1, 9)]


def fingerprint(w):
    X = w[CH].to_numpy(float)
    X = signal.detrend(X - X.mean(0), axis=0)
    f, P = signal.welch(X, fs=250, nperseg=128, axis=0)
    hi = np.log(P[(f > 100) & (f < 124)].mean(0) + 1e-9)            # noise floor per channel
    m50 = np.log(P[(f > 48) & (f < 52)].mean(0) + 1e-9) - hi        # mains strength per channel
    m60 = np.log(P[(f > 58) & (f < 62)].mean(0) + 1e-9) - hi
    rate = len(w) / max(w.t.iloc[-1] - w.t.iloc[0], 0.5)
    return np.r_[hi - hi.mean(), m50, m60, rate / 100]


def split_score(F):
    Z = (F - F.mean(0)) / (F.std(0) + 1e-9)
    km = KMeans(2, n_init=20, random_state=0).fit(Z)
    sizes = np.bincount(km.labels_, minlength=2)
    return silhouette_score(Z, km.labels_), sorted(sizes), km.labels_


if __name__ == "__main__":
    import features
    rows = []
    sess = {}
    for i in range(1, 29):
        wins = features.train_windows(f"cache/train/train_{i}.pkl")
        tl = [d for d in wins if (d["label"] == "rest" and d["offset"] == 0.1) or
              (d["label"] != "rest" and d["offset"] == 0.8)]
        sess[i] = np.stack([fingerprint(d["w"]) for d in tl])
    for i in range(1, 29):
        s, sz, _ = split_score(sess[i])
        rows.append(("single", f"train_{i}", s, sz))
    rng = np.random.default_rng(0)
    for _ in range(12):
        a, b = rng.choice(np.arange(1, 29), 2, replace=False)
        F = np.vstack([sess[a], sess[b]])
        s, sz, lab = split_score(F)
        truth = np.r_[np.zeros(len(sess[a])), np.ones(len(sess[b]))]
        acc = max((lab == truth).mean(), (lab != truth).mean())
        rows.append(("pair", f"train_{a}+{b} (split acc {acc:.2f})", s, sz))
    for i in range(1, 6):
        df = pd.read_pickle(f"cache/test/test_{i}.pkl")
        F = np.stack([fingerprint(g) for _, g in df.groupby("action_id", sort=False)])
        s, sz, _ = split_score(F)
        rows.append(("TEST", f"test_{i} ({len(F)} actions)", s, sz))
    R = pd.DataFrame(rows, columns=["kind", "file", "silhouette", "cluster sizes"])
    for k in ("single", "pair"):
        r = R[R.kind == k]
        print(f"{k:6s}: silhouette mean {r.silhouette.mean():.3f}  range {r.silhouette.min():.3f}-{r.silhouette.max():.3f}")
    print(R[R.kind == "pair"].to_string(index=False))
    print(R[R.kind == "TEST"].to_string(index=False))
