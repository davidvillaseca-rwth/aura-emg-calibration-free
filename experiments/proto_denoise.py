"""Prototype EM in a spatially denoised covariance space.
Per recording (reference = its test-like windows; no labels), take the eigenvectors V of the
channel covariance of the scaled EMG and keep only the components after the top k (k = 0, 1, 2):
the dominant rest component is ~73% of the power but carries almost no gesture signal.
Band covariances are computed in that subspace, re-centred per recording (Riemannian alignment)
and mapped to tangent space; prototype EM then runs on those features. Paired comparison with the
current covariance features on identical model probabilities (v11 OOF)."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import json

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.metrics import f1_score

import cnn
import lgbm
import riemann
import transduce
from common import LABELS, feature_cols

BANDS = [signal.butter(4, [lo, min(hi, 0.95 * 125)], "band", fs=250, output="sos") for lo, hi in riemann.BANDS]


def _fn(C, f):
    w, V = np.linalg.eigh(C)
    return (V * f(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


def denoised_tangent(E, ref, k):
    """E: (n, 8, T) scaled EMG of one recording; ref: bool mask; k: dominant components to drop."""
    C = np.einsum("nct,ndt->cd", E[ref], E[ref]) / (ref.sum() * E.shape[-1])
    w, V = np.linalg.eigh(C)
    B = V[:, ::-1][:, k:]                                    # keep components k..7 (descending order)
    Y = np.einsum("cd,nct->ndt", B, E)
    dim = B.shape[1]
    iu = np.triu_indices(dim)
    coef = np.where(iu[0] == iu[1], 1.0, np.sqrt(2))
    feats = []
    for sos in BANDS:
        Z = signal.sosfiltfilt(sos, Y, axis=-1)[..., 12:-12]
        Cb = np.einsum("nct,ndt->ncd", Z, Z) / Z.shape[-1]
        Cb = Cb / (np.trace(Cb, axis1=1, axis2=2)[:, None, None] + 1e-12)
        Cb = 0.95 * Cb + 0.05 * np.eye(dim) / dim
        M = _fn(_fn(Cb[ref], np.log).mean(0), np.exp)
        Wi = _fn(M, lambda v: 1 / np.sqrt(v))
        L = _fn(Wi @ Cb @ Wi, np.log)
        feats.append(L[:, iu[0], iu[1]] * coef)
    return np.hstack(feats)


if __name__ == "__main__":
    G = json.load(open("cache/groups.json"))
    Xraw = np.load("cache/raw_train.npz")["X"]
    meta = pd.read_pickle("cache/raw_train_meta.pkl")
    tl = (((meta.label == "rest") & (meta.offset == 0.1)) | ((meta.label != "rest") & (meta.offset == 0.8))).to_numpy()
    sess_all = meta.session.to_numpy()
    E = cnn.session_scale(Xraw, sess_all, tl)[:, :8].astype(float)
    tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
    cols = feature_cols(tr)
    d = lgbm.norm_by(tr, cols, tl)[tl].reset_index(drop=True)
    y = d.label.map(LABELS.index).to_numpy()
    sess = d.session.to_numpy()
    P = np.load("cache/final_oof_v11.npy")[tl]
    rm = d[[c for c in cols if c.startswith("rm_")]].to_numpy(float)
    Et = E[tl]
    spaces = {"current covariance (v14)": rm}
    for k in (0, 1, 2):
        Z = np.zeros((len(Et), 4 * (8 - k) * (9 - k) // 2))
        for s in np.unique(sess):
            i = np.where(sess == s)[0]
            Z[i] = denoised_tangent(Et[i], np.ones(len(i), bool), k)
        spaces[f"denoised, drop top {k}"] = Z
    S = np.unique(sess)
    f = lambda p, s: f1_score(y[sess == s], p[sess == s], average="macro")
    labs = {name: transduce.by_file(P, Z, sess, groups=G) for name, Z in spaces.items()}
    base = labs["current covariance (v14)"]
    # kNN purity of gesture windows (k=1) as a direct measure of cluster quality
    for name, Z in spaces.items():
        pur = []
        for s, i in d.groupby("session").indices.items():
            i = i[y[i] != LABELS.index("rest")]
            Zi = np.nan_to_num((Z[i] - Z[i].mean(0)) / (Z[i].std(0) + 1e-9))
            D = ((Zi[:, None] - Zi[None]) ** 2).sum(-1)
            np.fill_diagonal(D, np.inf)
            pur.append((y[i][D.argmin(1)] == y[i]).mean())
        p = labs[name]
        dif = np.array([f(p, s) - f(base, s) for s in S])
        print(f"{name:26s} 1-NN purity {np.mean(pur):.3f}  prototypes F1 {f1_score(y, p, average='macro'):.4f}  "
              f"vs v14 {dif.mean():+.4f} +/- {dif.std() / np.sqrt(len(S)):.4f} (better {(dif > 0).sum()}, worse {(dif < 0).sum()})")
