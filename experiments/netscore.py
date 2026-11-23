"""Network-alone score of OOF files on test-like windows: argmax / constrained, and per recording group.
python experiments/netscore.py cache/cnn_cv_norot_oof.npy cache/cnn_dann_s03_oof.npy ..."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "pipeline"))
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import lgbm
from common import LABELS, constrained

G = json.load(open("cache/groups.json"))
tr = pd.read_pickle("cache/feat_train.pkl")
tl = lgbm.testlike_mask(tr)
y = tr.label.map(LABELS.index).to_numpy()[tl]
s = tr.session.to_numpy()[tl]
g = np.array([G[x] for x in s])
f = lambda a, b: f1_score(a, b, average="macro")
for path in _sys.argv[1:]:
    if not _os.path.exists(path):
        print(f"{path}: missing"); continue
    P = np.load(path)[tl]
    c = constrained(P, s)
    print(f"{_os.path.basename(path):28s} argmax {f(y, P.argmax(1)):.4f}  constrained {f(y, c):.4f}  "
          f"50 Hz {f(y[g == 50], c[g == 50]):.3f}  60 Hz {f(y[g == 60], c[g == 60]):.3f}")
