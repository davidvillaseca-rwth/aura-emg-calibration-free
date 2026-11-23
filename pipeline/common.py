"""Session-held-out CV + final fit + submission.

python train.py cv      -> ablations with GroupKFold over sessions
python train.py submit  -> fit on all train, write submission.csv
"""
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

META = ["session", "seg", "offset", "label", "action_id"]
LABELS = ["fist", "open", "pinch", "point", "rest", "thumb-up"]


def session_norm(df, cols, balance):
    """Z-score each feature within each session (label-free for test).

    balance=True reweights train windows so rest and gesture windows carry equal
    mass, matching the ~50/50 rest/gesture mix of a test file."""
    out = df.copy()
    for s, idx in df.groupby("session").groups.items():
        X = df.loc[idx, cols].to_numpy(float)
        if balance and "label" in df and df.loc[idx, "label"].notna().all():
            r = (df.loc[idx, "label"] == "rest").to_numpy()
            w = np.where(r, 0.5 / max(r.sum(), 1), 0.5 / max((~r).sum(), 1))
        else:
            w = np.full(len(idx), 1.0 / len(idx))
        mu = (w[:, None] * X).sum(0)
        sd = np.sqrt((w[:, None] * (X - mu) ** 2).sum(0)) + 1e-6
        out.loc[idx, cols] = (X - mu) / sd
    return out


def feature_cols(df, which="all"):
    cols = [c for c in df.columns if c not in META and c not in ("n_rows", "fs")]
    if which == "emg":
        cols = [c for c in cols if not c.startswith("imu_")]
    elif which == "imu":
        cols = [c for c in cols if c.startswith("imu_")]
    return cols


PARAMS = dict(objective="multiclass", num_class=6, learning_rate=0.03, num_leaves=15,
              min_child_samples=40, feature_fraction=0.3, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=5.0, n_estimators=600, verbose=-1)
# experiment overrides, e.g. LGB_PARAMS="num_leaves=7,n_estimators=900"
PARAMS.update({k: __import__("ast").literal_eval(v) for k, v in
               (kv.split("=") for kv in __import__("os").environ.get("LGB_PARAMS", "").split(",") if kv)})


def fit(X, y, w=None, seed=0):
    m = lgb.LGBMClassifier(**PARAMS, random_state=seed)
    m.fit(X, y, sample_weight=w)
    return m


def class_weights(y):
    # each segment contributes several windows: balance classes to test prior (~50% rest)
    vc = pd.Series(y).value_counts()
    target = {l: (0.5 if l == "rest" else 0.1) for l in LABELS}
    return pd.Series(y).map(lambda l: target[l] / vc[l]).to_numpy() * len(y)


def constrained(P, sessions):
    """Per test file, assign labels so counts match the recording protocol
    (~50% rest, ~10% each gesture) via optimal assignment on log-probs."""
    from scipy.optimize import linear_sum_assignment
    out = np.empty(len(P), int)
    for s in np.unique(sessions):
        i = np.where(sessions == s)[0]
        n = len(i)
        prior = np.array([0.1 if l != "rest" else 0.5 for l in LABELS])
        counts = np.floor(prior * n).astype(int)
        for k in np.argsort(-(prior * n - counts))[: n - counts.sum()]:
            counts[k] += 1
        slots = np.repeat(np.arange(6), counts)
        r, c = linear_sum_assignment(-np.log(P[i][:, slots] + 1e-9))
        out[i[r]] = slots[c]
    return out


def cv(tr, cols, norm=True, n_splits=7, verbose=False):
    d = session_norm(tr, cols, balance=True) if norm else tr
    y = d.label.map(LABELS.index).to_numpy()
    oof = np.zeros((len(d), 6))
    for trn, val in GroupKFold(n_splits).split(d, y, d.session):
        m = fit(d.iloc[trn][cols], y[trn], class_weights(d.label.iloc[trn]))
        oof[val] = m.predict_proba(d.iloc[val][cols])
    pred = oof.argmax(1)
    f1 = f1_score(y, pred, average="macro")
    per_sess = pd.Series({s: f1_score(y[i], pred[i], average="macro")
                          for s, i in d.groupby("session").indices.items()})
    if verbose:
        print(pd.crosstab(d.label, pd.Series(np.array(LABELS)[pred], name="pred")))
        print("per-offset F1 (gestures):",
              {o: round(f1_score(y[i], pred[i], average="macro"), 3)
               for o, i in d[d.label != "rest"].groupby("offset").indices.items()})
    return f1, per_sess


if __name__ == "__main__":
    tr = pd.read_pickle("cache/feat_train.pkl")
    te = pd.read_pickle("cache/feat_test.pkl")
    mode = sys.argv[1] if len(sys.argv) > 1 else "cv"
    if mode == "cv":
        for name, which, norm in [("all+norm", "all", True), ("all raw", "all", False),
                                  ("emg+norm", "emg", True), ("imu+norm", "imu", True)]:
            f1, ps = cv(tr, feature_cols(tr, which), norm, verbose=(name == "all+norm"))
            print(f"{name:10s} macroF1={f1:.4f}  worst sessions: "
                  f"{ps.sort_values().head(4).round(3).to_dict()}", flush=True)
    else:
        cols = feature_cols(tr, "all")
        d = session_norm(tr, cols, balance=True)
        t = session_norm(te, cols, balance=False)
        y = d.label.map(LABELS.index).to_numpy()
        P = np.mean([fit(d[cols], y, class_weights(d.label), seed=s).predict_proba(t[cols])
                     for s in range(5)], axis=0)
        np.save("cache/test_proba.npy", P)
        ss = pd.read_csv("data/sample_submission.csv")
        for fname, pred in [("submission_argmax.csv", P.argmax(1)),
                            ("submission.csv", constrained(P, t.session.to_numpy()))]:
            t["gesture"] = np.array(LABELS)[pred]
            sub = ss[["action_id"]].merge(t[["action_id", "gesture"]], on="action_id", how="left")
            assert len(sub) == len(ss) == 348 and sub.gesture.notna().all()
            assert sub.action_id.is_unique and set(sub.gesture) <= set(LABELS)
            sub.to_csv(fname, index=False)
            print(fname, "\n", t.groupby("session").gesture.value_counts().unstack(fill_value=0))
