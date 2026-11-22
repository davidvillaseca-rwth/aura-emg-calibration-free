#!/bin/bash
# Group fine-tuning ablation for both networks (2 seeds), reporting per-group F1.
cd "$(dirname "$0")/.."   # run from the repo root
export PYTHONPATH=pipeline
export CNN_SEEDS=2
pergroup () { python -W ignore -c "
import numpy as np, pandas as pd, json, lgbm
from sklearn.metrics import f1_score
from common import LABELS
G=json.load(open('cache/groups.json')); tr=pd.read_pickle('cache/feat_train.pkl'); tl=lgbm.testlike_mask(tr)
P=np.load('$1')[tl]; y=tr.label.map(LABELS.index).to_numpy()[tl]; g=tr.session.map(G).to_numpy()[tl]
print('   per group', {gg: round(f1_score(y[g==gg],P[g==gg].argmax(1),average='macro'),3) for gg in (50,60)})"; }
for arch in deep cov; do
  for ft in 0 10; do
    tag="_ft${ft}_${arch}"
    echo "== $arch FT_EPOCHS=$ft"
    ARCH=$arch CNN_TAG=$tag FT_EPOCHS=$ft python -W ignore pipeline/cnn.py cv | tail -1
    pergroup "cache/cnn${tag}_oof.npy"
  done
done
