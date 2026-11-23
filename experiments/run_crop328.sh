#!/bin/bash
# Longer network crop: 328 samples (median test window length) instead of 280.
cd "$(dirname "$0")/.."   # run from the repo root
export CROP_L=328 RAW_TAG=_l328
python -W ignore pipeline/cnn.py prep
( ARCH=cov CNN_SEEDS=2 CNN_TAG=_l328cov python -W ignore pipeline/cnn.py cv > cache/l328cov.log 2>&1; echo "done CovNet: $(tail -1 cache/l328cov.log)" ) &
( ARCH=deep CNN_SEEDS=3 CNN_TAG=_l328deep python -W ignore pipeline/cnn.py cv > cache/l328deep.log 2>&1; echo "done deep: $(tail -1 cache/l328deep.log)" ) &
wait
