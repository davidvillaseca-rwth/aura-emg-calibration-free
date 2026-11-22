"""Quick LightGBM (feats+Riemann) test-like CV with 50/60 Hz group breakdown."""
import os, sys
import pandas as pd
sys.path.insert(0, os.getcwd())
import exp
from train import feature_cols
S = pd.read_csv("analysis/sessions.csv", index_col=0)
S.loc["train_3", "mains"] = 50          # train_3 has no mains peak at all
tr = pd.read_pickle("cache/feat_train.pkl"); rm = pd.read_pickle("cache/rm_train.pkl")
d = pd.concat([tr, rm], axis=1)
a, c, per = exp.run(d, feature_cols(tr) + list(rm.columns), sigma=0.4)
g = per.groupby(per.index.map(S.mains)).mean().round(3).to_dict()
print(f"{sys.argv[1] if len(sys.argv) > 1 else ''}: argmax={a:.4f} constrained={c:.4f} by group {g}")
