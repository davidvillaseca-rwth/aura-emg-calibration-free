#!/bin/bash
# Two more independent CovNet CV runs (C, D) with different seed sets, v14 settings (2 seeds each),
# so candidate changes can be judged on four network runs instead of two.
cd "$(dirname "$0")/.."   # run from the repo root
export ARCH=cov CNN_SEEDS=2
( SEED_OFFSET=10 CNN_TAG=_covC python -W ignore pipeline/cnn.py cv > cache/covC.log 2>&1; echo "done C: $(tail -1 cache/covC.log)" ) &
( SEED_OFFSET=20 CNN_TAG=_covD python -W ignore pipeline/cnn.py cv > cache/covD.log 2>&1; echo "done D: $(tail -1 cache/covD.log)" ) &
wait
