#!/bin/bash
# CovNet variant ablation round 2 (2 seeds, FT on, no rotation). Baseline: 0.7218 / 0.7425, 50 Hz 0.771, 60 Hz 0.549.
cd "$(dirname "$0")/.."   # run from the repo root
export PYTHONPATH=pipeline
export ARCH=cov CNN_SEEDS=2
pergroup () { python -W ignore -c "
import numpy as np, pandas as pd, json, lgbm
from sklearn.metrics import f1_score
from common import LABELS
G=json.load(open('cache/groups.json')); tr=pd.read_pickle('cache/feat_train.pkl'); tl=lgbm.testlike_mask(tr)
P=np.load('$1')[tl]; y=tr.label.map(LABELS.index).to_numpy()[tl]; g=tr.session.map(G).to_numpy()[tl]
print('   per group', {gg: round(f1_score(y[g==gg],P[g==gg].argmax(1),average='macro'),3) for gg in (50,60)}, flush=True)"; }
while read -r name opts; do
  echo "== $name ($opts)"
  env $opts CNN_TAG="_cv_$name" python -W ignore pipeline/cnn.py cv | tail -1
  pergroup "cache/cnn_cv_${name}_oof.npy"
done <<LIST
nodrop AUG_DROP=0
nocg AUG_CG=0
mix AUG_MIX=0.1
dim12 COV_DIM=12
dim6 COV_DIM=6
p05 COV_P=0.5
LIST
