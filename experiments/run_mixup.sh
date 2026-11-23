#!/bin/bash
# Mixup screening, network alone. Baselines: CovNet run A cnn3_oof 0.7218/0.7425 (2 seeds),
# run B cnn_embcov_oof 0.7200/0.7369; deep cnn_oof 0.6704/0.7005 (3 seeds).
cd "$(dirname "$0")/.."   # run from the repo root
run () { CNN_TAG=_mix_$1 ARCH=$2 CNN_SEEDS=$3 MIXUP=$4 python -W ignore pipeline/cnn.py cv > cache/mix_$1.log 2>&1; echo "done $1: $(tail -1 cache/mix_$1.log)"; }
run cov02 cov 2 0.2 &
run cov04 cov 2 0.4 &
run deep02 deep 3 0.2 &
wait
