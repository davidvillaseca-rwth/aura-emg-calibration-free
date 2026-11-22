"""A5. Model errors (v5 pipeline OOF on test-like windows), optical label quality vs errors,
and test-file characterisation."""
import os as _os, sys as _sys  # make pipeline/ importable when run from the repo root
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

import lgbm  # noqa: E402
from common import LABELS, constrained, feature_cols  # noqa: E402

S = pd.read_csv("analysis/sessions.csv", index_col=0)
tr = pd.read_pickle("cache/feat_train.pkl")
tl = lgbm.testlike_mask(tr)
oof = np.load("cache/final_oof_v5.npy")[tl]
m = tr[tl].reset_index(drop=True)
y = m.label.map(LABELS.index).to_numpy()
sess = m.session.to_numpy()
grp = m.session.map(S.mains).to_numpy()
pa, pc = oof.argmax(1), constrained(oof, sess)

print("Confusion (rows=true, cols=pred, argmax):")
print(pd.DataFrame(confusion_matrix(y, pa), index=LABELS, columns=LABELS).to_string())
print("\nPer-class F1 argmax:", dict(zip(LABELS, f1_score(y, pa, average=None).round(3))))
for g in (50, 60):
    k = grp == g
    print(f"{g} Hz group: argmax F1 {f1_score(y[k], pa[k], average='macro'):.3f}  "
          f"constrained F1 {f1_score(y[k], pc[k], average='macro'):.3f}  "
          f"rest predicted {(pa[k] == LABELS.index('rest')).mean():.2f} (true 0.50)")

# calibration / confidence
conf = oof.max(1)
bins = pd.qcut(conf, 5)
print("\nConfidence quintile -> accuracy:",
      pd.Series(pa == y).groupby(bins, observed=True).mean().round(2).to_dict())

# ---- does the person actually doing the gesture (camera) explain errors?
SEG = pd.read_csv("analysis/segments.csv")
CURL = ["thumb_curl", "index_curl", "middle_curl", "ring_curl", "pinky_curl", "pinch", "openness", "thumb_up"]
cen = SEG[SEG.label != "rest"].groupby("label")[CURL].mean()
sd = SEG[CURL].std()
G = SEG[SEG.label != "rest"].dropna(subset=CURL).copy()
dist = (((G[CURL].values[:, None, :] - cen.values[None]) / sd.values) ** 2).sum(-1)
G["optical_ok"] = cen.index.values[dist.argmin(1)] == G.label.values
G["k"] = G.groupby("session").cumcount()
mg = m[m.label != "rest"].copy()
mg["k"] = mg.groupby("session").cumcount()
mg["correct"] = (pa == y)[m.label.values != "rest"]
J = mg.merge(G[["session", "k", "label", "optical_ok"]], on=["session", "k", "label"], how="left")
print("\nGesture-window accuracy when camera agrees with the instructed gesture vs not:",
      J.groupby("optical_ok").correct.agg(["mean", "count"]).round(3).to_dict())

# ---- test files
te = pd.read_pickle("cache/feat_test.pkl")
P5 = np.load("cache/final_test_proba.npy")
tinfo = te.groupby("session").agg(n=("action_id", "size"), rows=("n_rows", "median"))
tinfo["mean_conf"] = pd.Series(P5.max(1)).groupby(te.session.values).mean().round(3)
tinfo["pred_rest_frac"] = pd.Series(P5.argmax(1) == LABELS.index("rest")).groupby(te.session.values).mean().round(2)
tinfo["mains"] = {"test_1": 50, "test_2": 50, "test_3": 60, "test_4": 50, "test_5": 60}
print("\nTest files:\n", tinfo.to_string())
print("OOF mean confidence: 50 Hz %.3f, 60 Hz %.3f" % (conf[grp == 50].mean(), conf[grp == 60].mean()))

# adversarial validation: can a model tell train sessions from test files (after per-file norm)?
import lightgbm as lgb  # noqa: E402
from sklearn.model_selection import cross_val_predict  # noqa: E402
cols = feature_cols(tr)
A = pd.concat([lgbm.norm_by(tr, cols, lgbm.testlike_mask(tr))[tl][cols],
               lgbm.norm_by(te, cols, np.ones(len(te), bool))[cols]])
ya = np.r_[np.zeros(tl.sum()), np.ones(len(te))]
pp = cross_val_predict(lgb.LGBMClassifier(n_estimators=200, verbose=-1), A, ya, cv=5, method="predict_proba")[:, 1]
from sklearn.metrics import roc_auc_score  # noqa: E402
print(f"Adversarial AUC train-vs-test (after per-file normalisation): {roc_auc_score(ya, pp):.3f}")
mdl = lgb.LGBMClassifier(n_estimators=200, verbose=-1).fit(A, ya)
imp = pd.Series(mdl.feature_importances_, index=cols).sort_values(ascending=False)
print("Most train/test-shifted features:", imp.head(8).index.tolist())
