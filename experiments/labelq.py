"""Label-quality weights: how well each training window's camera finger curls match its
instructed gesture (nearest-centroid soft agreement). Aligned with cache/feat_train.pkl."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import numpy as np
import pandas as pd

LABELS = ["fist", "open", "pinch", "point", "rest", "thumb-up"]


def quality(temp=1.0):
    C = np.load("cache/curl_train.npy")            # z-scored curls, NaN if no tracking
    m = pd.read_pickle("cache/raw_train_meta.pkl")
    y = m.label.to_numpy()
    ok = ~np.isnan(C).any(1)
    cen = np.stack([np.nanmean(C[(y == l) & ok], 0) for l in LABELS])
    d = ((np.nan_to_num(C)[:, None, :] - cen[None]) ** 2).sum(-1)
    p = np.exp(-(d - d.min(1, keepdims=True)) / (2 * temp))
    p /= p.sum(1, keepdims=True)
    q = p[np.arange(len(y)), [LABELS.index(l) for l in y]]
    q[~ok] = np.nan
    return q, d.argmin(1) == np.array([LABELS.index(l) for l in y])


if __name__ == "__main__":
    q, agree = quality()
    m = pd.read_pickle("cache/raw_train_meta.pkl")
    print(pd.DataFrame({"label": m.label, "q": q, "agree": agree}).groupby("label")[["q", "agree"]].mean().round(2))
