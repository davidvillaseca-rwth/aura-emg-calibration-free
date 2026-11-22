"""Riemannian tangent features from the FULL window (all ~300-344 samples) instead of the 280-sample
crop, for the prototype step. Same processing otherwise: notch + 20 Hz high-pass, per-session channel
scale and Euclidean whitening, per-band covariance, per-session Riemannian re-centring.
Then a paired per-session comparison of prototype EM with crop vs full-window features."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import glob

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.metrics import f1_score

import features
import lgbm
import riemann
import transduce
from common import LABELS, feature_cols

CH = features.CH
HP = signal.butter(4, 20, "high", fs=250, output="sos")
BANDS = [signal.butter(4, [lo, min(hi, 0.95 * 125)], "band", fs=250, output="sos") for lo, hi in riemann.BANDS]


def emg(w):
    X = w[CH].to_numpy(float)
    X = signal.detrend(X - X.mean(0), axis=0)
    X = features.denoise(X)
    return signal.sosfiltfilt(HP, X, axis=0)


def session_tangent(Xs, ref):
    """Xs: list of (n_i, 8) EMG arrays of one session; ref: bool mask of reference windows."""
    sc = np.sqrt(np.mean([(x ** 2).mean(0) for x, r in zip(Xs, ref) if r], 0)) + 1e-6
    Xs = [np.clip(x / sc, -20, 20) for x in Xs]
    R = np.mean([x.T @ x / len(x) for x, r in zip(Xs, ref) if r], 0)
    wv, V = np.linalg.eigh(R + 1e-6 * np.trace(R) * np.eye(8))
    Wi = (V / np.sqrt(wv)) @ V.T
    Xs = [np.clip(x @ Wi, -20, 20) for x in Xs]
    C = np.zeros((len(Xs), len(BANDS), 8, 8))
    for i, x in enumerate(Xs):
        for b, sos in enumerate(BANDS):
            y = signal.sosfiltfilt(sos, x, axis=0)[12:-12]
            c = y.T @ y / len(y)
            c = c / (np.trace(c) + 1e-9)
            C[i, b] = 0.95 * c + 0.05 * np.eye(8) / 8
    return riemann.aligned_tangent(C, np.zeros(len(Xs)), np.asarray(ref))


if __name__ == "__main__":
    tr_rows = []
    for f in sorted(glob.glob("cache/train/*.pkl")):
        wins = [d for d in features.train_windows(f)
                if (d["label"] == "rest" and d["offset"] == 0.1) or (d["label"] != "rest" and d["offset"] == 0.8)]
        Xs = [emg(d["w"]) for d in wins]
        T = session_tangent(Xs, np.ones(len(Xs), bool))
        tr_rows.append(T)
    RF_tr = np.vstack(tr_rows)
    te_rows, te_ids = [], []
    for f in sorted(glob.glob("cache/test/*.pkl")):
        wins = features.test_windows(f)
        Xs = [emg(d["w"]) for d in wins]
        te_rows.append(session_tangent(Xs, np.ones(len(Xs), bool)))
        te_ids += [d["action_id"] for d in wins]
    np.save("cache/rmfull_train_tl.npy", RF_tr); np.save("cache/rmfull_test.npy", np.vstack(te_rows))
    pd.Series(te_ids).to_pickle("cache/rmfull_test_ids.pkl")

    tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
    cols = feature_cols(tr)
    tl = lgbm.testlike_mask(tr)
    d = lgbm.norm_by(tr, cols, tl)[tl].reset_index(drop=True)
    assert len(d) == len(RF_tr)
    y = d.label.map(LABELS.index).to_numpy()
    sess = d.session.to_numpy()
    P = np.load("cache/final_oof_v11.npy")[tl]
    rm = d[[c for c in cols if c.startswith("rm_")]].to_numpy(float)
    a = transduce.by_file(P, rm, sess)
    b = transduce.by_file(P, RF_tr, sess)
    c = transduce.by_file(P, np.hstack([rm, RF_tr]), sess)
    f = lambda p, s: f1_score(y[sess == s], p[sess == s], average="macro")
    S = np.unique(sess)
    print(f"prototypes, 280-sample crop (v13): {f1_score(y, a, average='macro'):.4f}")
    for name, p in (("full window", b), ("crop + full", c)):
        dif = np.array([f(p, s) - f(a, s) for s in S])
        print(f"prototypes, {name:12s}: {f1_score(y, p, average='macro'):.4f}  per-session {dif.mean():+.4f} "
              f"+/- {dif.std() / np.sqrt(len(S)):.4f}, better {(dif > 0).sum()}, worse {(dif < 0).sum()}")
