"""Riemannian-aligned filter-bank covariance features.

Per window and band: 8x8 EMG covariance (shrunk, trace-normalised).
Per session: reference R = log-Euclidean mean of the session's reference windows;
re-centre C' = R^-1/2 C R^-1/2 (removes per-person/placement mixing + gain), then
tangent-space map at identity -> upper triangle of logm(C') (36 feats per band).
"""
import numpy as np
import pandas as pd
from scipy import signal

from features import CLEAN
FS = 250.0 if CLEAN else 256 / 1.4  # sample rate of cache/raw_*.npz
BANDS = [(20, 115), (20, 45), (45, 75), (75, 115)] if CLEAN else [(20, 90), (20, 40), (40, 60), (60, 90)]
IU = np.triu_indices(8)
COEF = np.where(IU[0] == IU[1], 1.0, np.sqrt(2))


def _fn(C, f):
    w, V = np.linalg.eigh(C)
    return (V * f(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


def covs(X):
    """X: (n, 14, L) raw arrays -> (n, nb, 8, 8) covariances."""
    E = X[:, :8].astype(float)
    out = []
    for lo, hi in BANDS:
        sos = signal.butter(4, [lo, min(hi, 0.95 * FS / 2)], "band", fs=FS, output="sos")
        Y = signal.sosfiltfilt(sos, E, axis=-1)[..., 12:-12]       # drop edges
        C = np.einsum("nct,ndt->ncd", Y, Y) / Y.shape[-1]
        C = C / (np.trace(C, axis1=1, axis2=2)[:, None, None] + 1e-9)
        C = 0.95 * C + 0.05 * np.eye(8) / 8                          # shrinkage
        out.append(C)
    return np.stack(out, 1)


def aligned_tangent(C, sess, ref):
    n, nb = C.shape[:2]
    T = np.zeros((n, nb, len(IU[0])))
    for s in np.unique(sess):
        i = np.where(sess == s)[0]
        r = i[ref[i]]
        for b in range(nb):
            M = _fn(_fn(C[r, b], np.log).mean(0), np.exp)            # log-Euclidean mean
            Wi = _fn(M, lambda w: 1 / np.sqrt(w))
            A = Wi @ C[i, b] @ Wi
            L = _fn(A, np.log)
            T[i, b] = L[:, IU[0], IU[1]] * COEF
    return T.reshape(n, -1)


def features(X, meta, ref):
    T = aligned_tangent(covs(X), meta.session.to_numpy(), ref)
    names = [f"rm_b{b}_{i}{j}" for b in range(len(BANDS)) for i, j in zip(*IU)]
    return pd.DataFrame(T, columns=names)


if __name__ == "__main__":
    from cnn import RAW_TAG, load
    for kind in ("train", "test"):
        X, m, ref = load(kind)
        F = features(X, m, ref)
        F.to_pickle(f"cache/rm_{kind}{RAW_TAG}.pkl")          # RAW_TAG: variant of the network arrays
        print(kind, F.shape)
