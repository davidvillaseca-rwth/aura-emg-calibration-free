"""Camera finger-curl targets for every training window (auxiliary network target).
Aligned row-for-row with cache/raw_train_meta.pkl. NaN where hand tracking is missing."""
import glob

import numpy as np
import pandas as pd

from features import train_windows

CURL = ["thumb_curl", "index_curl", "middle_curl", "ring_curl", "pinky_curl", "pinch", "openness", "thumb_up"]

if __name__ == "__main__":
    out, meta = [], []
    for f in sorted(glob.glob("cache/train/*.pkl")):
        for d in train_windows(f):
            w = d.pop("w")
            ok = w.optical_present.fillna(0) > 0
            out.append(w.loc[ok, CURL].mean().to_numpy(float) if ok.mean() > 0.5 else np.full(8, np.nan))
            meta.append((d["session"], d["seg"], d["offset"]))
    C = np.array(out)
    m = pd.read_pickle("cache/raw_train_meta.pkl")
    assert [tuple(r) for r in m[["session", "seg", "offset"]].values] == meta
    mu, sd = np.nanmean(C, 0), np.nanstd(C, 0) + 1e-6
    np.save("cache/curl_train.npy", ((C - mu) / sd).astype(np.float32))
    print("curl targets", C.shape, "missing rows", np.isnan(C).any(1).mean().round(3))
    print(pd.DataFrame(C, columns=CURL).groupby(m.label.values).mean().round(2).to_string())
