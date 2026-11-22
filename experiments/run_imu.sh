#!/bin/bash
# IMU interpolation ablation: both networks on interpolated IMU inputs (2 seeds, FT on).
# Baselines (same settings, staircase IMU): deep 0.6704/0.7005 (50 Hz .719, 60 Hz .508);
#                                           CovNet 0.7218/0.7425 (50 Hz .771, 60 Hz .549)
cd "$(dirname "$0")/.."   # run from the repo root
export PYTHONPATH=pipeline RAW_TAG=_imu CNN_SEEDS=2
for arch in deep cov; do
  echo "== $arch (interpolated IMU)"
  ARCH=$arch CNN_TAG="_imu_$arch" python -W ignore pipeline/cnn.py cv | tail -1
  python -W ignore -c "
import numpy as np, pandas as pd, json, lgbm
from sklearn.metrics import f1_score
from common import LABELS
G=json.load(open('cache/groups.json')); tr=pd.read_pickle('cache/feat_train.pkl'); tl=lgbm.testlike_mask(tr)
P=np.load('cache/cnn_imu_${arch}_oof.npy')[tl]; y=tr.label.map(LABELS.index).to_numpy()[tl]; g=tr.session.map(G).to_numpy()[tl]
print('   per group', {gg: round(f1_score(y[g==gg],P[g==gg].argmax(1),average='macro'),3) for gg in (50,60)}, flush=True)"
done
