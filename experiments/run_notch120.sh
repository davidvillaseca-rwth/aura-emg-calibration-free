#!/bin/bash
# 120 Hz notch on the 60 Hz-mains files for the network arrays and Riemannian features.
# Prereq: RAW_TAG=_n120 NOTCH120=60 python pipeline/cnn.py prep && RAW_TAG=_n120 python pipeline/riemann.py
# 1) Riemannian features only (deterministic; existing networks A and B)  2) retrained networks.
cd "$(dirname "$0")/.."   # run from the repo root
export OMP_NUM_THREADS=4
( RM_TAG=_n120 CNN2_TAG=3 OOF_TAG=_n120rm_A python -W ignore pipeline/final.py cv > cache/n120rm_A.log 2>&1; echo "done rm-only A: $(tail -1 cache/n120rm_A.log)" ) &
( RM_TAG=_n120 CNN2_TAG=_embcov OOF_TAG=_n120rm_B python -W ignore pipeline/final.py cv > cache/n120rm_B.log 2>&1; echo "done rm-only B: $(tail -1 cache/n120rm_B.log)" ) &
( RAW_TAG=_n120 ARCH=cov CNN_SEEDS=2 CNN_TAG=_n120cov python -W ignore pipeline/cnn.py cv > cache/n120cov.log 2>&1; echo "done CovNet: $(tail -1 cache/n120cov.log)" ) &
( RAW_TAG=_n120 ARCH=deep CNN_SEEDS=3 CNN_TAG=_n120deep python -W ignore pipeline/cnn.py cv > cache/n120deep.log 2>&1; echo "done deep: $(tail -1 cache/n120deep.log)" ) &
wait
