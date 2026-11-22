"""Per-session data-quality report: narrow spectral peaks (line noise), per-channel
noise ratio (bad/flat channels), duplicated samples."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import glob
import os

import numpy as np
import pandas as pd
from scipy import signal

CH = [f"ch{i}" for i in range(1, 9)]


def psd_peaks(X, fs):
    X = signal.detrend(X - X.mean(0), axis=0)
    f, P = signal.welch(X, fs=fs, nperseg=512, axis=0)
    Pm = np.median(P, 1)
    base = signal.medfilt(np.log(Pm), 31)
    r = np.log(Pm) - base
    return [(round(f[i], 1), round(r[i], 1)) for i in sorted(np.argsort(-r)[:4]) if f[i] > 5]


rows = []
files = sorted(glob.glob("cache/train/*.pkl"), key=lambda x: int(x.split("_")[-1][:-4])) + \
    sorted(glob.glob("cache/test/*.pkl"))
for f in files:
    df = pd.read_pickle(f)
    if "action_id" in df:
        X = np.concatenate([g[CH].values - g[CH].values.mean(0) for _, g in df.groupby("action_id")])
        fs = len(df) / df.groupby("action_id").t.max().sum()
    else:
        X = df[CH].values
        fs = len(df) / df.t.iloc[-1]
    Xd = np.diff(X, axis=0)
    sd = Xd.std(0)
    rows.append(dict(f=os.path.basename(f)[:-4], fs=round(fs), peaks=psd_peaks(X, fs),
                     ch_noise=np.round(sd / np.median(sd), 1).tolist(),
                     dup=round(float((Xd == 0).all(1).mean()), 3)))
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 120)
print(pd.DataFrame(rows).to_string())
