"""Recording-group detection: 60 Hz-mains sessions behave like a different domain
(different site/setup).  Group = 60 if the 60 Hz (and 120 Hz) line peaks clearly beat 50 Hz,
else 50 (includes sessions with no visible mains).  Writes cache/groups.json."""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import signal

CH = [f"ch{i}" for i in range(1, 9)]


def line_peak(X, f0):
    f, P = signal.welch(signal.detrend(X, axis=0), fs=250, nperseg=1024, axis=0)
    Pm = np.log(np.median(P, 1))
    r = Pm - signal.medfilt(Pm, 41)
    return r[(f > f0 - 1.5) & (f < f0 + 1.5)].max()


def group_of(X):
    p50, p60, p120 = line_peak(X, 50), line_peak(X, 60), line_peak(X, 120)
    return 60 if (p60 > 1.0 and p60 > p50) or p120 > 1.5 else 50


if __name__ == "__main__":
    g = {}
    for f in sorted(glob.glob("cache/train/*.pkl")):
        g[os.path.basename(f)[:-4]] = group_of(pd.read_pickle(f)[CH].values)
    for f in sorted(glob.glob("cache/test/*.pkl")):
        df = pd.read_pickle(f)
        X = np.concatenate([a[CH].values - a[CH].values.mean(0) for _, a in df.groupby("action_id")])
        g[os.path.basename(f)[:-4]] = group_of(X)
    json.dump(g, open("cache/groups.json", "w"), indent=0)
    print({k: v for k, v in g.items() if v == 60})
