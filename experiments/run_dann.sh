#!/bin/bash
# Domain-adversarial CovNet screening (2 seeds, group fine-tuning on, no rotation), network alone.
# Baseline (same settings, DANN off): cache/cnn_cv_norot_oof.npy = 0.722 / 0.743, 50 Hz 0.771, 60 Hz 0.549.
cd "$(dirname "$0")/.."   # run from the repo root
export ARCH=cov CNN_SEEDS=2
run () { CNN_TAG=_dann_$1 DANN=$2 DANN_DOM=$3 python -W ignore pipeline/cnn.py cv > cache/dann_$1.log 2>&1; echo "done $1: $(tail -1 cache/dann_$1.log)"; }
run s03 0.3 session &
run s10 1.0 session &
run g03 0.3 group &
wait
