"""Spatial denoising of the EMG before the hand-built features.

In rest windows one spatial component carries ~73% of the power but barely changes with gestures
(gesture/rest power 1.16), while the small components carry the gesture signal (ratio 4-5).
Per recording (no labels: reference = the file's test-like windows, like the Euclidean alignment),
estimate the channel covariance C of the cleaned EMG and transform every window's channels:
  white : X -> C^-1/2 X                (all spatial components equalised)
  drop1 : X -> (I - v1 v1^T) X        (remove the dominant component)
  drop2 : X -> (I - V2 V2^T) X        (remove the two largest)
Spatial filters commute with the per-channel temporal filters, so they are applied to the raw
mean-centred window and the normal feature code runs unchanged.

python experiments/spatial_denoise.py build   -> cache/feat_{train,test}_{mode}.pkl
python experiments/spatial_denoise.py eval    -> quick LightGBM CV (+ Riemann features) per mode
"""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import glob
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import signal

MODES = ("white", "drop1", "drop2")
HP = signal.butter(4, 20, "high", fs=250, output="sos")


def clean(X):
    import features
    X = signal.detrend(X - X.mean(0), axis=0)
    return signal.sosfiltfilt(HP, features.denoise(X), axis=0)


def spatial(C, mode):
    w, V = np.linalg.eigh(C + 1e-6 * np.trace(C) * np.eye(8))
    if mode == "white":
        return (V / np.sqrt(w)) @ V.T * np.sqrt(w.mean())        # keep overall scale
    k = 1 if mode == "drop1" else 2
    Vk = V[:, -k:]
    return np.eye(8) - Vk @ Vk.T


def one_file(args):
    import features
    kind, f = args
    if kind == "train":
        wins = features.train_windows(f)
        ref = [d for d in wins if (d["label"] == "rest" and d["offset"] == 0.1) or
               (d["label"] != "rest" and d["offset"] == 0.8)]
    else:
        wins = features.test_windows(f)
        ref = wins
    Cs = [clean(d["w"][features.CH].to_numpy(float)) for d in ref]
    C = np.mean([x.T @ x / len(x) for x in Cs], 0)
    out = {}
    for mode in MODES:
        W = spatial(C, mode)
        rows = []
        for d in wins:
            w = d["w"].copy()
            X = w[features.CH].to_numpy(float)
            w[features.CH] = (X - X.mean(0)) @ W.T
            r = {k: v for k, v in d.items() if k != "w"}
            r.update(features.window_features(w))
            rows.append(r)
        out[mode] = pd.DataFrame(rows)
    return out


def build():
    for kind in ("train", "test"):
        files = sorted(glob.glob(f"cache/{kind}/*.pkl"))
        with ProcessPoolExecutor() as ex:
            parts = list(ex.map(one_file, [(kind, f) for f in files]))
        for mode in MODES:
            df = pd.concat([p[mode] for p in parts], ignore_index=True)
            df.to_pickle(f"cache/feat_{kind}_{mode}.pkl")
        print(kind, "done", flush=True)


def evaluate():
    import lgbm
    from common import feature_cols
    rm = pd.read_pickle("cache/rm_train.pkl")
    base = pd.read_pickle("cache/feat_train.pkl")
    variants = {"original": base}
    variants.update({m: pd.read_pickle(f"cache/feat_train_{m}.pkl") for m in MODES})
    for name, F in variants.items():
        assert (F[["session", "seg", "offset"]].values == base[["session", "seg", "offset"]].values).all()
        d = pd.concat([F.reset_index(drop=True), rm], axis=1)
        for lab, cols in (("hand features", feature_cols(F)), ("hand + Riemann", feature_cols(F) + list(rm.columns))):
            a, c, per = lgbm.run(d, cols, sigma=0.4)
            print(f"{name:9s} {lab:15s} argmax {a:.4f}  constrained {c:.4f}", flush=True)
    both = pd.concat([base.reset_index(drop=True), pd.read_pickle("cache/feat_train_white.pkl")
                      [feature_cols(base)].add_prefix("w_"), rm], axis=1)
    cols = feature_cols(base) + ["w_" + c for c in feature_cols(base)] + list(rm.columns)
    a, c, per = lgbm.run(both, cols, sigma=0.4)
    print(f"original + white + Riemann       argmax {a:.4f}  constrained {c:.4f}")


if __name__ == "__main__":
    {"build": build, "eval": evaluate}[_sys.argv[1]]()
