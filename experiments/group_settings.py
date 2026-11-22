"""Score the per-recording-group settings from experiments/run_group_settings.sh.

For every variant and both network runs (A = v14 CovNet, B = second CovNet run), apply the v14
prototype step and compute per-session macro F1. Then, per recording group:
  - paired gain vs the baseline (mean over sessions, wins / losses), on A and on B
  - honest split-half estimate: pick the best variant on a random half of the group's sessions
    (averaging runs A and B), score its gain on the other half; repeated 200 times
Finally the overall macro F1 when each group uses its own best variant."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import lgbm
import transduce
from common import LABELS, feature_cols

G = json.load(open("cache/groups.json"))
tr = pd.concat([pd.read_pickle("cache/feat_train.pkl"), pd.read_pickle("cache/rm_train.pkl")], axis=1)
cols = feature_cols(tr)
tl = lgbm.testlike_mask(tr)
d = lgbm.norm_by(tr, cols, tl)[tl].reset_index(drop=True)
y = d.label.map(LABELS.index).to_numpy()
sess = d.session.to_numpy()
grp = np.array([G[s] for s in sess])
rm = d[[c for c in cols if c.startswith("rm_")]].to_numpy(float)
S = np.unique(sess)

names = [n for n in ["base", "w1", "w2", "w3", "w4", "w5", "p1", "p2", "p3", "p4", "p5"]
         if all(_os.path.exists(f"cache/final_oof_gs_{r}_{n}.npy") for r in "AB")]
pred, per = {}, {}
for r in "AB":
    for n in names:
        P = np.load(f"cache/final_oof_gs_{r}_{n}.npy")[tl]
        p = transduce.by_file(P, rm, sess, groups=G)
        pred[r, n] = p
        per[r, n] = pd.Series({s: f1_score(y[sess == s], p[sess == s], average="macro") for s in S})

ref = np.load("cache/final_oof_v11.npy")[tl]
print("sanity: base A vs v11 OOF max abs diff", np.abs(np.load("cache/final_oof_gs_A_base.npy")[tl] - ref).max().round(4))
f = lambda p, k=slice(None): f1_score(y[k], p[k], average="macro")
print("\noverall macro F1 (all sessions)")
for n in names:
    print(f"  {n:5s} A {f(pred['A', n]):.4f}  B {f(pred['B', n]):.4f}  mean {(f(pred['A', n]) + f(pred['B', n])) / 2:.4f}")

rng = np.random.default_rng(0)
best = {}
for g in (50, 60):
    Sg = np.array([s for s in S if G[s] == g])
    k = grp == g
    print(f"\n== {g} Hz group ({len(Sg)} sessions)")
    for n in names:
        dA = per["A", n][Sg] - per["A", "base"][Sg]
        dB = per["B", n][Sg] - per["B", "base"][Sg]
        print(f"  {n:5s} F1 A {f(pred['A', n], k):.4f} B {f(pred['B', n], k):.4f} | gain/session A {dA.mean():+.4f} "
              f"({(dA > 0).sum()}+/{(dA < 0).sum()}-)  B {dB.mean():+.4f} ({(dB > 0).sum()}+/{(dB < 0).sum()}-)")
    gains, picks = [], []
    for _ in range(200):
        half = rng.permutation(Sg)[: len(Sg) // 2]
        rest = np.setdiff1d(Sg, half)
        score = {n: sum((per[r, n][half] - per[r, "base"][half]).mean() for r in "AB") / 2 for n in names}
        b = max(score, key=score.get)
        picks.append(b)
        gains.append(sum((per[r, b][rest] - per[r, "base"][rest]).mean() for r in "AB") / 2)
    print(f"  split-half: honest gain {np.mean(gains):+.4f} ± {np.std(gains) / np.sqrt(len(gains)):.4f} (sd {np.std(gains):.4f}); "
          f"picked {pd.Series(picks).value_counts().head(3).to_dict()}")
    full = {n: sum((per[r, n][Sg] - per[r, "base"][Sg]).mean() for r in "AB") / 2 for n in names}
    best[g] = max(full, key=full.get)

print(f"\nbest per group on all sessions: {best}")
for r in "AB":
    p = np.where(grp == 50, pred[r, best[50]], pred[r, best[60]])
    print(f"  run {r}: base {f(pred[r, 'base']):.4f} -> per-group best {f(p):.4f}")
