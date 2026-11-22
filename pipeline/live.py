"""Live / on-device mode: calibration-free, one window at a time.

A new user only *relaxes* for a short warm-up (no labels). From the warm-up we estimate
  - per-user feature normalisation (mean/sd of each feature over the rest windows),
  - per-channel EMG scale and the Euclidean-alignment whitening matrix (networks),
  - the Riemannian reference covariance per band (rm_* features),
  - the recording group (50 vs 60 Hz mains) from the mains hum.
Then every 1.4 s window is classified on its own: LightGBM (group model) + deep CNN + CovNet,
geometric blend, argmax.  No pseudo-labelling, no per-file class-count constraint.

Training uses the SAME rest-only reference per session, so train and live are consistent.

python pipeline/live.py cv      -> session-held-out validation of live mode (warm-up k = 5, 10, 30 rest windows)
python pipeline/live.py train   -> train all live models on all sessions, save to models/
python pipeline/live.py demo    -> plumbing self-check of LiveRecognizer on one recorded session

Usage on the device:
    rec = LiveRecognizer("models")
    rec.calibrate(rest_windows)          # list of ~10 raw 1.4 s windows while the user relaxes
    label, probs = rec.predict(window)   # one raw 1.4 s window (DataFrame: t, ch1..ch8, ax..gz, imu_new)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

import cnn
import lgbm
import riemann
from common import LABELS, feature_cols

W_LGB, W_DEEP, W_COV = 0.40, 0.25, 0.35
GROUPS = json.load(open("cache/groups.json"))
EVAL_SKIP = 10          # first 10 rest windows of each held-out session are warm-up: not scored


def masks(meta):
    """test-like mask, rest test-like mask, and order of rest windows within each session."""
    tl = (((meta.label == "rest") & (meta.offset == 0.1)) |
          ((meta.label != "rest") & (meta.offset == 0.8))).to_numpy()
    rest = tl & (meta.label == "rest").to_numpy()
    order = np.full(len(meta), 10 ** 6)
    for s, i in meta[rest].groupby("session").indices.items():
        idx = np.where(rest & (meta.session == s).to_numpy())[0]
        order[idx[np.argsort(meta.seg.values[idx])]] = np.arange(len(idx))
    return tl, rest, order


def net_inputs(Xraw, sess, ref):
    X = cnn.session_scale(Xraw, sess, ref)
    return cnn.euclid_align(X, sess, ref)


def rm_feats(Xnet, meta, ref):
    return riemann.features(Xnet, meta, ref)


def blend(parts):
    L = sum(w * np.log(P + 1e-9) for P, w in parts)
    P = np.exp(L - L.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def build_views(ref_masks):
    """For each reference mask: (normalised feature matrix, network input array)."""
    feat = pd.read_pickle("cache/feat_train.pkl")
    meta = pd.read_pickle("cache/raw_train_meta.pkl")
    assert (feat[["session", "seg", "offset"]].values == meta[["session", "seg", "offset"]].values).all()
    Xraw = np.load("cache/raw_train.npz")["X"]
    sess = meta.session.to_numpy()
    views = {}
    for name, ref in ref_masks.items():
        Xn = net_inputs(Xraw, sess, ref)
        df = pd.concat([feat.reset_index(drop=True), rm_feats(Xn, meta, ref)], axis=1)
        cols = feature_cols(df)
        d = lgbm.norm_by(df, cols, ref)
        views[name] = (d[cols].to_numpy(float), Xn)
    return feat, meta, views, cols


def cv(seeds=2):
    meta = pd.read_pickle("cache/raw_train_meta.pkl")
    tl, rest, order = masks(meta)
    refs = {"train": rest, "k5": rest & (order < 5), "k10": rest & (order < 10), "k30": rest}
    feat, meta, views, cols = build_views(refs)
    y = meta.label.map(LABELS.index).to_numpy()
    sess = meta.session.to_numpy()
    grp = np.array([GROUPS[s] for s in sess])
    C = np.load("cache/curl_train.npy")
    ks = ["k5", "k10", "k30"]
    oof = {k: {m: np.zeros((len(meta), 6)) for m in ("lgb", "deep", "cov")} for k in ks}
    Xtr_f, Xtr_n = views["train"]
    for fold, (trn, val) in enumerate(GroupKFold(7).split(meta, y, sess)):
        val = val[tl[val]]
        w = lgbm.sample_weights(meta.iloc[trn], 0.4)
        # LightGBM: one model per recording group, trained on that group's sessions only
        for g in np.unique(grp[val]):
            k_tr = trn[grp[trn] == g]
            mdl = lgbm.fit(Xtr_f[k_tr], y[k_tr], lgbm.sample_weights(meta.iloc[k_tr], 0.4))
            v = val[grp[val] == g]
            for k in ks:
                oof[k]["lgb"][v] = mdl.predict_proba(views[k][0][v])
        # networks: trained once per fold, predict every warm-up variant in one pass
        Xte = np.concatenate([views[k][1][val] for k in ks])
        ste = np.concatenate([sess[val]] * len(ks))
        for arch, rot in (("deep", 0.3), ("cov", 0.0)):
            cnn.ARCH, cnn.AUG_ROT = arch, rot
            P = cnn.fit_predict(Xtr_n[trn], y[trn], w, Xte, seeds, None, ste, C[trn], sess[trn])
            for j, k in enumerate(ks):
                oof[k][arch][val] = P[j * len(val):(j + 1) * len(val)]
        print(f"fold {fold} done", flush=True)
    ev = tl & ~(rest & (order < EVAL_SKIP))
    print(f"\nLive-mode validation (scored on {ev.sum()} test-like windows; first {EVAL_SKIP} rest windows "
          f"of each session are warm-up)")
    for k in ks:
        P = blend([(oof[k]["lgb"], W_LGB), (oof[k]["deep"], W_DEEP), (oof[k]["cov"], W_COV)])
        pr = P.argmax(1)
        per = {gg: round(f1_score(y[ev & (grp == gg)], pr[ev & (grp == gg)], average="macro"), 3) for gg in (50, 60)}
        parts = {m: round(f1_score(y[ev], oof[k][m][ev].argmax(1), average="macro"), 3) for m in oof[k]}
        print(f"  warm-up {k:4s}: blend macro F1 {f1_score(y[ev], pr[ev], average='macro'):.4f}  by group {per}  "
              f"models {parts}")
        np.save(f"cache/live_oof_{k}.npy", P)


# ------------------------------------------------------------------ training for deployment
def train(seeds=3, out="models"):
    import torch
    os.makedirs(out, exist_ok=True)
    meta = pd.read_pickle("cache/raw_train_meta.pkl")
    tl, rest, order = masks(meta)
    feat, meta, views, cols = build_views({"train": rest})
    Xf, Xn = views["train"]
    y = meta.label.map(LABELS.index).to_numpy()
    sess = meta.session.to_numpy()
    grp = np.array([GROUPS[s] for s in sess])
    w = lgbm.sample_weights(meta, 0.4)
    C = np.load("cache/curl_train.npy")
    for g in (50, 60):
        k = grp == g
        for sd in range(seeds):
            lgbm.fit(Xf[k], y[k], lgbm.sample_weights(meta[k], 0.4), seed=sd).booster_.save_model(
                f"{out}/lgb_g{g}_s{sd}.txt")
        print(f"LightGBM group {g} saved", flush=True)
    for arch, rot in (("deep", 0.3), ("cov", 0.0)):
        cnn.ARCH, cnn.AUG_ROT = arch, rot
        for sd in range(seeds):
            base = cnn.train_model(Xn, y, w, seed=sd, C=C)
            for g in (50, 60):
                k = grp == g
                ft = cnn.train_model(Xn[k], y[k], w[k], epochs=cnn.FT_EPOCHS, seed=100 + sd, C=C[k],
                                     init=base, lr=cnn.FT_LR)
                ft.z = None
                torch.save(ft.state_dict(), f"{out}/{arch}_g{g}_s{sd}.pt")
            print(f"{arch} seed {sd} saved", flush=True)
    json.dump({"labels": LABELS, "feature_cols": cols, "seeds": seeds,
               "weights": {"lgb": W_LGB, "deep": W_DEEP, "cov": W_COV}},
              open(f"{out}/live_meta.json", "w"), indent=1)
    print("saved", out)


# ------------------------------------------------------------------ on-device inference
class LiveRecognizer:
    """Calibration-free gesture recogniser: relax for a few seconds, then classify windows.
    Every transform below mirrors the training code exactly (cnn.session_scale, cnn.euclid_align,
    riemann.aligned_tangent, lgbm.norm_by), with the warm-up rest windows as the reference."""

    def __init__(self, model_dir="models"):
        import lightgbm as lgb
        import torch
        self.meta = json.load(open(f"{model_dir}/live_meta.json"))
        self.cols = self.meta["feature_cols"]
        S = self.meta["seeds"]
        self.lgb = {g: [lgb.Booster(model_file=f"{model_dir}/lgb_g{g}_s{s}.txt") for s in range(S)]
                    for g in (50, 60)}
        self.nets = {}
        for arch in ("deep", "cov"):
            cnn.ARCH = arch
            for g in (50, 60):
                nets = []
                for s in range(S):
                    n = cnn.make_net()
                    n.load_state_dict(torch.load(f"{model_dir}/{arch}_g{g}_s{s}.pt", map_location=cnn.DEV))
                    n.eval()
                    nets.append(n)
                self.nets[(arch, g)] = nets
        self.ready = False

    @staticmethod
    def _raw(window):
        import features
        return features.window_features(window), cnn.to_array(window)

    def _net_in(self, A):
        X = np.clip(A / self.sc[None, :, None], -20, 20)
        X[:, :8] = np.einsum("cd,ndt->nct", self.Wi, X[:, :8])
        return np.clip(X, -20, 20).astype(np.float32)

    def _rm(self, Xn):
        Cb = riemann.covs(Xn)
        T = np.zeros((len(Xn), Cb.shape[1], len(riemann.IU[0])))
        for b in range(Cb.shape[1]):
            A = self.Rref[b] @ Cb[:, b] @ self.Rref[b]
            L = riemann._fn(A, np.log)
            T[:, b] = L[:, riemann.IU[0], riemann.IU[1]] * riemann.COEF
        return T.reshape(len(Xn), -1)

    def _feature_matrix(self, F, Xn):
        df = pd.DataFrame(F)
        names = [f"rm_b{b}_{i}{j}" for b in range(len(riemann.BANDS)) for i, j in zip(*riemann.IU)]
        rm = pd.DataFrame(self._rm(Xn), columns=names)
        return pd.concat([df.reset_index(drop=True), rm], axis=1)[self.cols].to_numpy(float)

    # Self-calibration (validated in live_adapt.py: 0.709 -> 0.727 macro F1, oracle 0.734):
    # windows the model calls rest with p > ADAPT_TAU join the calibration set, and the per-user
    # statistics are recomputed every ADAPT_EVERY predictions. Models are never retrained.
    ADAPT_TAU, ADAPT_EVERY = 0.8, 10

    def calibrate(self, rest_windows):
        """rest_windows: list of raw 1.4 s DataFrames recorded while the user relaxes (>= 5; ~10 best)."""
        import groups
        raws = [self._raw(w) for w in rest_windows]
        emg = np.concatenate([w[cnn.CH].to_numpy(float) - w[cnn.CH].to_numpy(float).mean(0)
                              for w in rest_windows])
        self.group = groups.group_of(emg)
        self._ref = list(raws)            # calibration set (grows with self-calibration)
        self._pending, self._seen = [], 0
        self._fit(self._ref)
        self.ready = True
        return self

    def _fit(self, raws):
        A = np.stack([r[1] for r in raws])
        self.sc = np.sqrt((A ** 2).mean(axis=(0, 2))) + 1e-6
        X = np.clip(A / self.sc[None, :, None], -20, 20)
        E = X[:, :8].astype(np.float64)
        R = np.einsum("nct,ndt->cd", E, E) / (E.shape[0] * E.shape[2])
        wv, V = np.linalg.eigh(R + 1e-6 * np.trace(R) * np.eye(8))
        self.Wi = (V / np.sqrt(wv)) @ V.T
        Xn = self._net_in(A)
        Cb = riemann.covs(Xn)
        self.Rref = []
        for b in range(Cb.shape[1]):
            M = riemann._fn(riemann._fn(Cb[:, b], np.log).mean(0), np.exp)
            self.Rref.append(riemann._fn(M, lambda v: 1 / np.sqrt(v)))
        Fm = self._feature_matrix([r[0] for r in raws], Xn)
        self.mu, self.sd = Fm.mean(0), Fm.std(0) + 1e-6

    def predict_proba(self, windows, adapt=False):
        """Class probabilities for a list of raw windows. With adapt=True, confident rest windows
        are queued and the calibration is refreshed every ADAPT_EVERY windows."""
        import torch
        assert self.ready, "call calibrate() first"
        raws = [self._raw(w) for w in windows]
        P = self._proba(raws)
        if adapt:
            rest = self.meta["labels"].index("rest")
            for r, p in zip(raws, P):
                if p.argmax() == rest and p[rest] > self.ADAPT_TAU:
                    self._pending.append(r)
                self._seen += 1
                if self._seen % self.ADAPT_EVERY == 0 and self._pending:
                    self._ref += self._pending
                    self._pending = []
                    self._fit(self._ref)
        return P

    def _proba(self, raws):
        import torch
        Xn = self._net_in(np.stack([r[1] for r in raws]))
        Xf = (self._feature_matrix([r[0] for r in raws], Xn) - self.mu) / self.sd
        g = self.group
        parts = [(np.mean([b.predict(Xf) for b in self.lgb[g]], 0), self.meta["weights"]["lgb"])]
        for arch in ("deep", "cov"):
            cnn.ARCH = arch
            with torch.no_grad():
                P = np.mean([cnn.predict(n, Xn) for n in self.nets[(arch, g)]], 0)
            parts.append((P, self.meta["weights"][arch]))
        return blend(parts)

    def predict(self, window, adapt=True):
        """Classify one raw 1.4 s window. Self-calibration is on by default for streaming use."""
        p = self.predict_proba([window], adapt=adapt)[0]
        return self.meta["labels"][int(p.argmax())], p


def demo(f="cache/train/train_2.pkl", n_warm=10):
    """Plumbing self-check: replay one recorded session through LiveRecognizer
    (warm up on its first rest windows, then classify every other test-like window).
    The session is in the training set, so the score only proves the pipeline runs end to end."""
    import features
    wins = features.train_windows(f)
    tl = [d for d in wins if (d["label"] == "rest" and d["offset"] == 0.1) or
          (d["label"] != "rest" and d["offset"] == 0.8)]
    rest = sorted([d for d in tl if d["label"] == "rest"], key=lambda d: d["seg"])[:n_warm]
    warm = {id(d) for d in rest}
    rec = LiveRecognizer("models").calibrate([d["w"] for d in rest])
    todo = [d for d in tl if id(d) not in warm]
    P = rec.predict_proba([d["w"] for d in todo])
    pred = [LABELS[i] for i in P.argmax(1)]
    yt = [d["label"] for d in todo]
    print(f"{f}: detected group {rec.group} Hz, {len(todo)} windows, macro F1 "
          f"{f1_score(yt, pred, average='macro'):.3f} (training session: plumbing check only)")
    lab, p = rec.predict(todo[0]["w"])
    print("single-window predict:", lab, np.round(p, 3), "true:", yt[0])


if __name__ == "__main__":
    {"cv": cv, "train": train, "demo": demo}[sys.argv[1]]()
