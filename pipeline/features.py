"""Cut 1.4 s windows (train) / read test actions, and compute per-window features.

Train and test windows go through exactly the same `window_features` path:
mean-centre per window -> detrend -> (common-average ref) -> filter -> features.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy import signal

CH = [f"ch{i}" for i in range(1, 9)]
ACC = ["ax", "ay", "az"]
GYR = ["gx", "gy", "gz"]
WIN = 1.4
GEST_OFFSETS = np.arange(0.0, 1.61, 0.2)   # within ~3 s gesture segments
REST_OFFSETS = np.arange(0.0, 0.21, 0.1)   # within ~1.6 s rest segments
EPS = 1e-6
# Device samples at a fixed 250 Hz (mains peaks land exactly on 50/60 Hz at 250 Hz;
# the `t` column clock is unreliable).  CLEAN=1 -> use 250 Hz + notch mains.
CLEAN = os.environ.get("CLEAN", "1") == "1"
FS_TRUE = 250.0
# 50 Hz harmonics fold onto 0/50/100 Hz at fs=250; 60 Hz mains adds a strong 120 Hz harmonic
# (present in every 60 Hz session, incl. test_3/test_5). DENOISE=2 also low-passes at 115 Hz.
DENOISE = int(os.environ.get("DENOISE", "0"))   # 1/2 tested: no gain
_NOTCH = [signal.iirnotch(f0, 25, FS_TRUE) for f0 in ((50, 60, 100) if DENOISE == 0 else (50, 60, 100, 120))]
_LP = signal.butter(6, 115, "low", fs=FS_TRUE, output="sos")


def denoise(X):
    for b, a in _NOTCH:
        X = signal.filtfilt(b, a, X, axis=0)
    if DENOISE >= 2:
        X = signal.sosfiltfilt(_LP, X, axis=0)
    return X


# ---------------------------------------------------------------- windowing
def segments(df):
    key = df.label_source.astype(str) + "|" + df.label.astype(str)
    seg = key.ne(key.shift()).cumsum()
    for _, g in df.groupby(seg, sort=False):
        if g.label_source.iloc[0] != "guided":
            continue
        dur = g.t.iloc[-1] - g.t.iloc[0]
        if dur < 1.3:          # short rests never appear in test
            continue
        yield g


def repair(df):
    """Zero out broken EMG channels (high-frequency noise > 4x the session median)."""
    if not CLEAN:
        return df
    sd = df[CH].diff().std()
    bad = [c for c in CH if sd[c] > 4 * sd.median()]
    if bad:
        df = df.copy()
        df[bad] = 0.0
    return df


def train_windows(path):
    df = repair(pd.read_pickle(path))
    sess = os.path.basename(path).replace(".pkl", "")
    out = []
    for k, g in enumerate(segments(df)):
        lab = g.label.iloc[0]
        t0, t1 = g.t.iloc[0], g.t.iloc[-1]
        offs = REST_OFFSETS if lab == "rest" else GEST_OFFSETS
        for o in offs:
            a = t0 + o
            if a + WIN > t1 + 0.05:
                break
            w = g[(g.t >= a) & (g.t < a + WIN)]
            if len(w) < 150:
                continue
            out.append(dict(session=sess, seg=k, offset=round(o, 2), label=lab, w=w))
    return out


def test_windows(path):
    df = pd.read_pickle(path)
    if CLEAN:   # judge noise on per-action-centred data (actions are not contiguous)
        cen = df.groupby("action_id")[CH].transform(lambda x: x - x.mean())
        sd = cen.groupby(df.action_id).diff().std()
        bad = [c for c in CH if sd[c] > 4 * sd.median()]
        if bad:
            df = df.copy()
            df[bad] = 0.0
    sess = os.path.basename(path).replace(".pkl", "")
    return [dict(session=sess, action_id=a, w=g) for a, g in df.groupby("action_id", sort=False)]


# ---------------------------------------------------------------- features
def _hjorth(x):
    d1 = np.diff(x, axis=0)
    d2 = np.diff(d1, axis=0)
    v0, v1, v2 = x.var(0) + EPS, d1.var(0) + EPS, d2.var(0) + EPS
    mob = np.sqrt(v1 / v0)
    comp = np.sqrt(v2 / v1) / mob
    return mob, comp


def emg_feats(X, fs, prefix):
    f = {}
    n = len(X)
    rms = np.sqrt((X ** 2).mean(0)) + EPS
    lrms = np.log(rms)
    wl = np.abs(np.diff(X, axis=0)).mean(0) + EPS
    thr = 0.05 * rms
    zc = ((X[:-1] * X[1:] < 0) & (np.abs(X[:-1] - X[1:]) > thr)).mean(0)
    d = np.diff(X, axis=0)
    ssc = ((d[:-1] * d[1:] < 0)).mean(0)
    mob, comp = _hjorth(X)
    # spectrum
    fr, P = signal.welch(X, fs=fs, nperseg=min(128, n), axis=0)
    tot = P.sum(0) + EPS
    bands = [(0, 10), (10, 25), (25, 45), (45, 55), (55, 80), (80, 130)]
    cum = np.cumsum(P, 0) / tot
    mdf = fr[np.argmax(cum >= 0.5, axis=0)]
    mnf = (fr[:, None] * P).sum(0) / tot
    # temporal envelope profile (quarters), relative to whole window
    q = np.array_split(X, 4)
    qr = np.stack([np.log(np.sqrt((s ** 2).mean(0)) + EPS) for s in q]) - lrms
    for i, c in enumerate(CH):
        f[f"{prefix}lrms_{c}"] = lrms[i]
        f[f"{prefix}lrel_{c}"] = lrms[i] - lrms.mean()      # gain-invariant pattern
        f[f"{prefix}lwl_{c}"] = np.log(wl[i])
        f[f"{prefix}wlr_{c}"] = np.log(wl[i]) - lrms[i]
        f[f"{prefix}zc_{c}"] = zc[i]
        f[f"{prefix}ssc_{c}"] = ssc[i]
        f[f"{prefix}mob_{c}"] = mob[i]
        f[f"{prefix}comp_{c}"] = comp[i]
        f[f"{prefix}mdf_{c}"] = mdf[i]
        f[f"{prefix}mnf_{c}"] = mnf[i]
        for lo, hi in bands:
            m = (fr >= lo) & (fr < hi)
            f[f"{prefix}bp{lo}_{c}"] = P[m, i].sum() / tot[i] if m.any() else 0.0
        for k in range(4):
            f[f"{prefix}q{k}_{c}"] = qr[k, i]
    f[f"{prefix}lrms_mean"] = lrms.mean()
    f[f"{prefix}lrms_std"] = lrms.std()
    # channel correlation structure
    C = np.corrcoef(X.T)
    iu = np.triu_indices(8, 1)
    for a, b in zip(*iu):
        f[f"{prefix}corr_{a+1}{b+1}"] = C[a, b]
    # envelope correlation
    env = np.abs(signal.hilbert(X, axis=0))
    E = np.corrcoef(env.T)
    for a, b in zip(*iu):
        f[f"{prefix}ecorr_{a+1}{b+1}"] = E[a, b]
    # first principal direction of covariance, sign-fixed (spatial pattern)
    cov = np.cov(X.T) / (rms.mean() ** 2)
    ev, V = np.linalg.eigh(cov)
    v = V[:, -1] * np.sign(V[:, -1].sum() + EPS)
    for i, c in enumerate(CH):
        f[f"{prefix}pc1_{c}"] = v[i]
    f[f"{prefix}ev_ratio"] = ev[-1] / (ev.sum() + EPS)
    return f


def imu_feats(w):
    f = {}
    m = w[w.imu_new == 1] if (w.imu_new == 1).sum() >= 10 else w
    for grp, cols in (("acc", ACC), ("gyr", GYR)):
        A = m[cols].to_numpy(float)
        A = A - A.mean(0)
        mag = np.linalg.norm(A, axis=1)
        for i, c in enumerate(cols):
            x = A[:, i]
            f[f"imu_std_{c}"] = np.log(x.std() + EPS)
            f[f"imu_rng_{c}"] = np.log(np.ptp(x) + EPS)
            f[f"imu_dif_{c}"] = np.log(np.abs(np.diff(x)).mean() + EPS)
            q = np.array_split(x, 4)
            for k in range(4):
                f[f"imu_q{k}_{c}"] = np.log(q[k].std() + EPS) - np.log(x.std() + EPS)
            # trend: net change first->last quarter
            f[f"imu_trend_{c}"] = (q[-1].mean() - q[0].mean()) / (x.std() + EPS)
        f[f"imu_{grp}_magstd"] = np.log(mag.std() + EPS)
        f[f"imu_{grp}_magmax"] = np.log(mag.max() + EPS)
        Cc = np.corrcoef(A.T)
        f[f"imu_{grp}_c01"], f[f"imu_{grp}_c02"], f[f"imu_{grp}_c12"] = Cc[0, 1], Cc[0, 2], Cc[1, 2]
    return {k: (0.0 if not np.isfinite(v) else v) for k, v in f.items()}


def window_features(w):
    X = w[CH].to_numpy(float)
    X = X - X.mean(0)
    n = len(X)
    dur = max(w.t.iloc[-1] - w.t.iloc[0], 0.5)
    fs = FS_TRUE if CLEAN else n / dur
    X = signal.detrend(X, axis=0)
    if CLEAN:
        X = denoise(X)
    f = {"n_rows": n, "fs": fs}
    # low-frequency / drift content (pre-filter)
    lo = signal.sosfiltfilt(signal.butter(2, 8, "low", fs=fs, output="sos"), X, axis=0)
    for i, c in enumerate(CH):
        f[f"lf_lstd_{c}"] = np.log(lo[:, i].std() + EPS)
    f["lf_common"] = np.log(lo.mean(1).std() + EPS)
    hp = signal.butter(4, 20, "high", fs=fs, output="sos")
    Xh = signal.sosfiltfilt(hp, X, axis=0)
    f.update(emg_feats(Xh, fs, "h_"))
    Xc = Xh - Xh.mean(1, keepdims=True)       # common-average reference
    fc = emg_feats(Xc, fs, "c_")
    f.update({k: v for k, v in fc.items() if k.split("_")[1] in ("lrms", "lrel", "corr", "pc1")})
    f.update(imu_feats(w))
    return f


def build(kind):
    from concurrent.futures import ProcessPoolExecutor
    files = sorted(glob.glob(f"cache/{kind}/*.pkl"))
    with ProcessPoolExecutor() as ex:
        parts = list(ex.map(_build_one, [(kind, f) for f in files]))
    return pd.concat(parts, ignore_index=True)


def _build_one(args):
    kind, f = args
    wins = train_windows(f) if kind == "train" else test_windows(f)
    rows = []
    for d in wins:
        w = d.pop("w")
        d.update(window_features(w))
        rows.append(d)
    return pd.DataFrame(rows)


SUFFIX = "" if CLEAN else "_raw"

if __name__ == "__main__":
    import time
    t = time.time()
    tr = build("train"); tr.to_pickle(f"cache/feat_train{SUFFIX}.pkl")
    print("train", tr.shape, tr.label.value_counts().to_dict(), f"{time.time()-t:.0f}s")
    te = build("test"); te.to_pickle(f"cache/feat_test{SUFFIX}.pkl")
    print("test", te.shape, f"{time.time()-t:.0f}s")
