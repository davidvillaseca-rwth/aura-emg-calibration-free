"""Final pipeline. Same code path for CV and for the submission.

LightGBM on hand-crafted + Riemannian-aligned covariance features (offset-weighted),
blended geometrically with the CNN (+ optional Riemann logistic regression), then 2
rounds of per-file pseudo-labeling driven by the blend, then count-constrained
assignment per file.

python pipeline/final.py cv       -> session-held-out score on test-like windows
python pipeline/final.py submit   -> write submission.csv / submission_argmax.csv

Requires: features.py, cnn.py prep, cnn.py cv (for cv) / cnn.py test (for submit), riemann.py
"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

import lgbm
import transduce
from common import LABELS, constrained, feature_cols

import os
W_CNN = float(os.environ.get("W_CNN", 0.25))
W_CNN2 = float(os.environ.get("W_CNN2", 0.35))  # second network (CovNet); with group fine-tuning CV 0.7830
CNN2_TAG = os.environ.get("CNN2_TAG", "3")      # "2" = ShallowNet, "3" = CovNet
CNN1_TAG = os.environ.get("CNN1_TAG", "")       # deep CNN cache suffix
FEAT_TAG = os.environ.get("FEAT_TAG", "")       # hand-feature variant (cache/feat_*<tag>.pkl, e.g. _white)
RM_TAG = os.environ.get("RM_TAG", "")           # Riemannian feature variant (cache/rm_*<tag>.pkl)
W_RMLR = 0.0
SEEDS = 3


def blend(parts):
    """parts: list of (P, weight); geometric mean."""
    L = sum(w * np.log(P + 1e-9) for P, w in parts)
    P = np.exp(L - L.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


PROTO_PL = os.environ.get("PROTO_PL", "0") == "1"   # pseudo-label with prototype-EM labels


# v15: 50 Hz files blend deep 0.30 / CovNet 0.45 / LightGBM 0.25 (60 Hz keeps 0.25 / 0.35 / 0.40)
GROUP_DEFAULTS = {("W_CNN", 50): 0.30, ("W_CNN2", 50): 0.45}
# v16: more strongly regularised LightGBM for the final pipeline (better than v14 on all four
# independent network runs, experiments/four_runs.py). Live mode keeps the common.PARAMS defaults.
FINAL_LGB = dict(lambda_l2=20.0, min_child_samples=80)
if "LGB_PARAMS" not in os.environ:
    import common
    common.PARAMS.update(FINAL_LGB)


def gset(name, g, default):
    """Per-recording-group setting: env NAME_<g> (e.g. W_CNN_60) overrides NAME, else the v15 group
    default, else the global default."""
    return float(os.environ.get(f"{name}_{g}", os.environ.get(name, GROUP_DEFAULTS.get((name, g), default))))


def pipeline(Xtr, ytr, wtr, Xte, sess_te, extras, seeds=SEEDS, Zte=None, frac=0.6, rounds=2):
    """extras: list of (P_test, weight) from other models. Zte: rm_* features for prototype EM."""
    out = []
    for seed in range(seeds):
        P0 = lgbm.fit(Xtr, ytr, wtr, seed=seed).predict_proba(Xte)
        P = blend([(P0, 1 - sum(w for _, w in extras))] + extras)
        for r in range(rounds):
            lab = transduce.by_file(P, Zte, sess_te) if (PROTO_PL and Zte is not None) else None
            Pl = lgbm.pseudo_round(Xtr, ytr, wtr, Xte, P, sess_te, frac=frac,
                                  seed=10 * seed + r + 1, lab=lab).predict_proba(Xte)
            P = blend([(Pl, 1 - sum(w for _, w in extras))] + extras)
        out.append(P)
    return np.mean(out, 0)


GROUP_W = float(os.environ.get("GROUP_W", 0.0))   # same-recording-group weight; 1 = off, 0 = same group only (best: CV 0.7589)
GROUPS = __import__("json").load(open("cache/groups.json"))


def group_pipeline(Xtr, ytr, wtr, gtr, Xte, sess_te, gte, extras, seeds=SEEDS, Zte=None):
    """Run `pipeline` separately for each recording group (50/60 Hz mains) of the target files,
    upweighting training sessions from the same group."""
    out = np.zeros((len(Xte), 6))
    for g in np.unique(gte):
        i = np.where(gte == g)[0]
        if GROUP_W == 0:
            k = gtr == g
            Xg, yg, wg = Xtr[k], ytr[k], wtr[k]
        else:
            Xg, yg, wg = Xtr, ytr, wtr * np.where(gtr == g, GROUP_W, 1.0)
        names = ["W_CNN", "W_CNN2"]                 # extras order: deep CNN, CovNet
        ex = [(P[i], gset(names[j], g, w) if j < 2 else w) for j, (P, w) in enumerate(extras)]
        out[i] = pipeline(Xg, yg, wg, Xte[i], sess_te[i], ex, seeds, None if Zte is None else Zte[i],
                          frac=gset("PL_FRAC", g, 0.6), rounds=int(gset("PL_ROUNDS", g, 2)))
    return out


def rmlr(Xtr, ytr, wtr, Xte):
    return LogisticRegression(C=0.1, max_iter=3000).fit(Xtr, ytr, sample_weight=wtr).predict_proba(Xte)


def load_train():
    tr = pd.concat([pd.read_pickle(f"cache/feat_train{FEAT_TAG}.pkl"), pd.read_pickle(f"cache/rm_train{RM_TAG}.pkl")], axis=1)
    return tr


def cols_of(tr):
    return feature_cols(tr)          # includes rm_* columns


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "cv"
    tr = load_train()
    cols = cols_of(tr)
    rmc = [c for c in tr.columns if c.startswith("rm_")]
    tl = lgbm.testlike_mask(tr)
    d = lgbm.norm_by(tr, cols, tl)
    X = d[cols].to_numpy(float)
    y = d.label.map(LABELS.index).to_numpy()
    sess = d.session.to_numpy()
    grp = np.array([GROUPS[s] for s in sess])

    if mode == "cv":
        cnn = np.load(f"cache/cnn{CNN1_TAG}_oof.npy")
        cnn2 = np.load(f"cache/cnn{CNN2_TAG}_oof.npy") if W_CNN2 else None
        oof = np.zeros((len(d), 6))
        for trn, val in GroupKFold(7).split(d, y, sess):
            val = val[tl[val]]
            w = lgbm.sample_weights(d.iloc[trn], 0.4)
            extras = [(cnn[val], W_CNN)] + ([(cnn2[val], W_CNN2)] if W_CNN2 else [])
            if W_RMLR:
                extras.append((rmlr(tr.iloc[trn][rmc].values, y[trn], w, tr.iloc[val][rmc].values), W_RMLR))
            oof[val] = group_pipeline(X[trn], y[trn], w, grp[trn], X[val], sess[val], grp[val], extras, seeds=1,
                                      Zte=d.iloc[val][rmc].to_numpy(float))
        np.save(f"cache/final_oof{os.environ.get('OOF_TAG', '')}.npy", oof)
        P, yy, ss = oof[tl], y[tl], sess[tl]
        per = pd.Series({k: f1_score(yy[ss == k], constrained(P[ss == k], ss[ss == k]), average="macro")
                         for k in np.unique(ss)})
        print(f"CV test-like: argmax={f1_score(yy, P.argmax(1), average='macro'):.4f} "
              f"constrained={f1_score(yy, constrained(P, ss), average='macro'):.4f} "
              f"median={per.median():.3f} worst={per.sort_values().head(3).round(2).to_dict()} "
              f"by group(argmax) {pd.Series({k: f1_score(yy[ss == k], P[ss == k].argmax(1), average='macro') for k in np.unique(ss)}).groupby(lambda k: GROUPS[k]).mean().round(3).to_dict()}")
        pp = transduce.by_file(P, d.loc[tl, rmc].to_numpy(float), ss, groups=GROUPS)
        gg = np.array([GROUPS[k] for k in ss])
        print(f"CV + within-file prototype EM: {f1_score(yy, pp, average='macro'):.4f}  "
              f"by group {{50: {f1_score(yy[gg == 50], pp[gg == 50], average='macro'):.3f}, "
              f"60: {f1_score(yy[gg == 60], pp[gg == 60], average='macro'):.3f}}}")
    else:
        te = pd.concat([pd.read_pickle(f"cache/feat_test{FEAT_TAG}.pkl"), pd.read_pickle(f"cache/rm_test{RM_TAG}.pkl")], axis=1)
        t = lgbm.norm_by(te, cols, np.ones(len(te), bool))
        sess_te = t.session.to_numpy()
        assert (pd.read_pickle("cache/raw_test_meta.pkl").action_id.values == te.action_id.values).all()
        w = lgbm.sample_weights(d, 0.4)
        extras = [(np.load(f"cache/cnn{CNN1_TAG}_test.npy"), W_CNN)]
        if W_CNN2:
            extras.append((np.load(f"cache/cnn{CNN2_TAG}_test.npy"), W_CNN2))
        if W_RMLR:
            extras.append((rmlr(tr[rmc].values, y, w, te[rmc].values), W_RMLR))
        P = group_pipeline(X, y, w, grp, t[cols].to_numpy(float), sess_te,
                           np.array([GROUPS[s] for s in sess_te]), extras, Zte=t[rmc].to_numpy(float))
        np.save("cache/final_test_proba.npy", P)
        ss = pd.read_csv("data/sample_submission.csv")
        proto = transduce.by_file(P, t[rmc].to_numpy(float), sess_te, groups=GROUPS)
        for fname, pred in [("submission_latest_constrained.csv", constrained(P, sess_te)),
                            ("submission_latest_argmax.csv", P.argmax(1)),
                            ("submission_latest.csv", proto)]:          # v12 recipe: prototype EM
            t["gesture"] = np.array(LABELS)[pred]
            sub = ss[["action_id"]].merge(t[["action_id", "gesture"]], on="action_id", how="left")
            assert len(sub) == 348 and sub.gesture.notna().all() and sub.action_id.is_unique
            assert set(sub.gesture) <= set(LABELS)
            sub.to_csv(fname, index=False)
            print(fname, "\n", t.groupby("session").gesture.value_counts().unstack(fill_value=0))
