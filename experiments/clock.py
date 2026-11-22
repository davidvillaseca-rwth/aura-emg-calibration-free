"""Search for a 'clock': window properties that drift smoothly over a session but don't depend on
the gesture. Every window is processed exactly like a test action (channels mean-centred per window).
Smoothness = von Neumann ratio over consecutive REST windows in true time order
(1 = no temporal structure, 0 = perfectly smooth), averaged over training sessions.
Saves per-window clock features for all test-like train windows and all test actions."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import glob
import json

import numpy as np
import pandas as pd
from scipy import signal

import features

CH = [f"ch{i}" for i in range(1, 9)]
IMU = ["ax", "ay", "az", "gx", "gy", "gz"]
G = json.load(open("cache/groups.json"))


def clock_features(w, mains):
    X = w[CH].to_numpy(float)
    X = X - X.mean(0)
    n = len(X)
    f, P = signal.welch(signal.detrend(X, axis=0), fs=250, nperseg=min(256, n), axis=0)
    band = lambda lo, hi: np.log(P[(f >= lo) & (f < hi)].mean(0) + 1e-9)
    hum = band(mains - 1.5, mains + 1.5)
    floor = band(100, 124)
    out = {}
    for i, c in enumerate(CH):
        out[f"hum_{c}"] = hum[i] - floor[i]            # mains strength relative to the noise floor
        out[f"floor_{c}"] = floor[i] - floor.mean()    # noise-floor pattern across channels
        out[f"humabs_{c}"] = hum[i]
        out[f"low_{c}"] = band(0.5, 4)[i] - floor[i]   # slow drift / motion relative to floor
    # phase of the mains hum in each channel relative to channel 1 (impedance-dependent)
    t = np.arange(n) / 250
    ref = np.exp(-2j * np.pi * mains * t)
    ph = (signal.detrend(X, axis=0) * ref[:, None]).sum(0)
    for i, c in enumerate(CH[1:], 1):
        d = ph[i] * np.conj(ph[0])
        out[f"phcos_{c}"], out[f"phsin_{c}"] = np.real(d) / (abs(d) + 1e-9), np.imag(d) / (abs(d) + 1e-9)
    out["hum_mean"] = hum.mean()
    out["floor_mean"] = floor.mean()
    dt = np.diff(w.t.to_numpy())
    out["rows_per_s"] = n / max(w.t.iloc[-1] - w.t.iloc[0], 0.5)
    out["t_zero_frac"] = (dt == 0).mean()
    out["t_gap_max"] = dt.max()
    I = w[IMU].to_numpy(float)
    new = w.imu_new.to_numpy() == 1 if "imu_new" in w else np.ones(n, bool)
    out["imu_rate"] = new.mean()
    for j, c in enumerate(IMU):
        Ii = I[new, j]
        out[f"imu_noise_{c}"] = np.log(np.abs(np.diff(Ii)).mean() + 1e-9)
    return out


def vn_ratio(x):
    x = np.asarray(x, float)
    if np.nanstd(x) == 0:
        return np.nan
    return np.mean(np.diff(x) ** 2) / (2 * np.var(x))


if __name__ == "__main__":
    rows = []
    for f in sorted(glob.glob("cache/train/*.pkl")):
        s = _os.path.basename(f)[:-4]
        mains = G[s]
        for d in features.train_windows(f):
            if not ((d["label"] == "rest" and d["offset"] == 0.1) or (d["label"] != "rest" and d["offset"] == 0.8)):
                continue
            w = d["w"]
            r = clock_features(w, mains)
            r.update(session=s, seg=d["seg"], label=d["label"], t0=w.t.iloc[0])
            rows.append(r)
    TR = pd.DataFrame(rows)
    test_rows = []
    for f in sorted(glob.glob("cache/test/*.pkl")):
        s = _os.path.basename(f)[:-4]
        for a, w in pd.read_pickle(f).groupby("action_id", sort=False):
            r = clock_features(w, G[s])
            r.update(session=s, action_id=a)
            test_rows.append(r)
    TE = pd.DataFrame(test_rows)
    TR.to_pickle("cache/clock_train.pkl"); TE.to_pickle("cache/clock_test.pkl")
    feats = [c for c in TR.columns if c not in ("session", "seg", "label", "t0")]
    res = {}
    for c in feats:
        vr_rest, vr_all = [], []
        for s, g in TR.groupby("session"):
            g = g.sort_values("t0")
            vr_rest.append(vn_ratio(g[g.label == "rest"][c]))
            vr_all.append(vn_ratio(g[c]))
        res[c] = (np.nanmean(vr_rest), np.nanmean(vr_all))
    R = pd.DataFrame(res, index=["VN rest", "VN all windows"]).T.sort_values("VN rest")
    print("Smoothest candidate clocks (von Neumann ratio; 1 = random, lower = smoother over time):")
    print(R.head(25).round(3).to_string())
    print("\n... least smooth:")
    print(R.tail(5).round(3).to_string())
