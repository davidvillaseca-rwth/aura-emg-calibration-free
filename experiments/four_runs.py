"""Score candidate changes on four independent CovNet runs (A, B, C, D) with the v14 prototype step.
Per variant: macro F1 per run, mean over runs, and per-session paired difference vs the baseline,
averaged over the four runs, split by recording group (50 Hz composed with 60 Hz from any variant)."""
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
RUNS = [r for r in "ABCD" if _os.path.exists(f"cache/final_oof_4r_{r}_base.npy")]
VARS = ["base", "w4", "w2", "l5", "l6", "l5w4", "l6w4", "white"]
f = lambda p, k=slice(None): f1_score(y[k], p[k], average="macro")

lab, per = {}, {}
for r in RUNS:
    for v in VARS:
        p = f"cache/final_oof_4r_{r}_{v}.npy"
        if _os.path.exists(p):
            lab[r, v] = transduce.by_file(np.load(p)[tl], rm, sess, groups=G)
            per[r, v] = pd.Series({s: f(lab[r, v], sess == s) for s in S})
avail = [v for v in VARS if all((r, v) in lab for r in RUNS)]
print("runs:", RUNS)
print(f"{'variant':7s} " + " ".join(f"{r:>7s}" for r in RUNS) + "    mean  | 50 Hz d/sess (wins)   60 Hz d/sess (wins)")
for v in avail:
    sc = [f(lab[r, v]) for r in RUNS]
    out = []
    for g in (50, 60):
        Sg = [s for s in S if G[s] == g]
        dd = np.mean([per[r, v][Sg] - per[r, "base"][Sg] for r in RUNS], 0)
        out.append(f"{dd.mean():+.4f} ({(dd > 0).sum()}+/{(dd < 0).sum()}-)")
    print(f"{v:7s} " + " ".join(f"{x:7.4f}" for x in sc) + f"  {np.mean(sc):.4f} | " + "   ".join(out))

print("\nper-group composition: best 50 Hz variant x best 60 Hz variant (mean over runs)")
best = {}
for g in (50, 60):
    Sg = [s for s in S if G[s] == g]
    gain = {v: np.mean([(per[r, v][Sg] - per[r, "base"][Sg]).mean() for r in RUNS]) for v in avail}
    wins_all = {v: all((per[r, v][Sg] - per[r, "base"][Sg]).mean() > 0 for r in RUNS) for v in avail}
    print(f"  {g} Hz: " + ", ".join(f"{v} {gain[v]:+.4f}{'*' if wins_all[v] else ''}" for v in avail) + "   (* = gain on every run)")
    best[g] = max(avail, key=gain.get)
for r in RUNS:
    p = np.where(grp == 50, lab[r, best[50]], lab[r, best[60]])
    print(f"  run {r}: base {f(lab[r, 'base']):.4f} -> 50 Hz {best[50]} + 60 Hz {best[60]}: {f(p):.4f}")
