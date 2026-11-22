"""Continuous self-calibration for live mode, validated as a causal replay.

Each held-out session is replayed in time order. Calibration starts from a 10-window rest
warm-up; windows are classified in chunks of 10 using only the calibration known so far;
after each chunk, windows the model confidently calls 'rest' (p_rest > tau) are added to the
calibration set and the per-user statistics (feature normalisation, channel scale, Euclidean
alignment, Riemannian reference) are recomputed. Models are NOT retrained.

Variants (same trained models): static warm-up, self-calibration (tau 0.6 / 0.8 / 0.9),
oracle (adds the chunk's truly-rest windows; upper bound).
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

import cnn
import lgbm
import live
import riemann
from common import LABELS, feature_cols

CHUNK, WARM = 10, 10
TAUS = (0.6, 0.8, 0.9)
REST = LABELS.index("rest")


class Fold:
    """Models trained on the training sessions of one fold (rest-only reference, like live.train)."""

    def __init__(self, Xf, Xn, y, meta, C, trn, grp, seeds=2):
        self.lgb, self.nets = {}, {}
        w = lgbm.sample_weights(meta.iloc[trn], 0.4)
        for g in (50, 60):
            k = trn[grp[trn] == g]
            self.lgb[g] = lgbm.fit(Xf[k], y[k], lgbm.sample_weights(meta.iloc[k], 0.4))
        for arch, rot in (("deep", 0.3), ("cov", 0.0)):
            cnn.ARCH, cnn.AUG_ROT = arch, rot
            for sd in range(seeds):
                base = cnn.train_model(Xn[trn], y[trn], w, seed=sd, C=C[trn])
                for g in (50, 60):
                    kk = grp[trn] == g
                    ft = cnn.train_model(Xn[trn][kk], y[trn][kk], w[kk], epochs=cnn.FT_EPOCHS, seed=100 + sd,
                                         C=C[trn][kk], init=base, lr=cnn.FT_LR)
                    self.nets.setdefault((arch, g), []).append(ft)

    def predict(self, Xf, Xn, g):
        parts = [(self.lgb[g].predict_proba(Xf), live.W_LGB)]
        for arch, wt in (("deep", live.W_DEEP), ("cov", live.W_COV)):
            cnn.ARCH = arch
            parts.append((np.mean([cnn.predict(n, Xn) for n in self.nets[(arch, g)]], 0), wt))
        return live.blend(parts)


def session_view(feat_s, meta_s, Xraw_s, ref_s, cols):
    """Normalised features + network inputs for one session, calibrated on rows ref_s."""
    sess = meta_s.session.to_numpy()
    Xn = live.net_inputs(Xraw_s, sess, ref_s)
    df = pd.concat([feat_s.reset_index(drop=True), riemann.features(Xn, meta_s.reset_index(drop=True), ref_s)],
                   axis=1)
    d = lgbm.norm_by(df, cols, ref_s)
    return d[cols].to_numpy(float), Xn


def replay(fold, feat_s, meta_s, Xraw_s, y_s, g, cols, tl_s, order_s, mode, tau=None):
    """Causal replay of one session. Returns predictions for its test-like windows (time order)."""
    idx = np.where(tl_s)[0]
    idx = idx[np.argsort(meta_s.seg.values[idx], kind="stable")]
    ref = np.zeros(len(meta_s), bool)
    ref[np.where(tl_s & (order_s < WARM))[0]] = True               # warm-up rest windows
    pred = {}
    for c in range(0, len(idx), CHUNK):
        ch = idx[c:c + CHUNK]
        Xf, Xn = session_view(feat_s, meta_s, Xraw_s, ref, cols)
        P = fold.predict(Xf[ch], Xn[ch], g)
        for i, p in zip(ch, P):
            pred[i] = p
        if mode == "self":
            ref[ch[(P[:, REST] > tau) & (P.argmax(1) == REST)]] = True
        elif mode == "oracle":
            ref[ch[y_s[ch] == REST]] = True
    return pred


def main(seeds=2):
    G = json.load(open("cache/groups.json"))
    meta = pd.read_pickle("cache/raw_train_meta.pkl")
    tl, rest, order = live.masks(meta)
    feat, meta, views, cols = live.build_views({"train": rest})
    Xf_tr, Xn_tr = views["train"]
    Xraw = np.load("cache/raw_train.npz")["X"]
    y = meta.label.map(LABELS.index).to_numpy()
    sess = meta.session.to_numpy()
    grp = np.array([G[s] for s in sess])
    C = np.load("cache/curl_train.npy")
    modes = [("static", None)] + [("self", t) for t in TAUS] + [("oracle", None)]
    out = {m: {} for m in modes}
    for f, (trn, val) in enumerate(GroupKFold(7).split(meta, y, sess)):
        fold = Fold(Xf_tr, Xn_tr, y, meta, C, trn, grp, seeds)
        for s in np.unique(sess[val]):
            r = np.where(sess == s)[0]
            args = (feat.iloc[r], meta.iloc[r], Xraw[r], y[r], G[s], cols, tl[r], order[r])
            for m in modes:
                for i, p in replay(fold, *args, mode=m[0], tau=m[1]).items():
                    out[m][r[i]] = p
        print(f"fold {f} done", flush=True)
    ev = tl & ~(rest & (order < live.EVAL_SKIP))
    ids = np.where(ev)[0]
    print(f"\nCausal live replay, scored on {len(ids)} windows (warm-up {WARM} rest windows, chunks of {CHUNK})")
    for m in modes:
        P = np.stack([out[m][i] for i in ids]); pr = P.argmax(1)
        per = {g: round(f1_score(y[ids][grp[ids] == g], pr[grp[ids] == g], average="macro"), 3) for g in (50, 60)}
        name = m[0] + (f" tau={m[1]}" if m[1] else "")
        print(f"  {name:16s} macro F1 {f1_score(y[ids], pr, average='macro'):.4f}  by group {per}")


if __name__ == "__main__":
    main()
