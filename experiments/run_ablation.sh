#!/bin/bash
# Network ablation, 2 seeds each: base / AdaBN / curl aux / both
cd "$(dirname "$0")/.."   # run from the repo root
export PYTHONPATH=pipeline
export CNN_SEEDS=2
for cfg in "base 0 0" "adabn 1 0" "aux 0 0.3" "both 1 0.3"; do
  set -- $cfg
  echo "== $1 (ADABN=$2 AUX=$3)"
  CNN_TAG="_$1" ADABN=$2 AUX=$3 python -W ignore pipeline/cnn.py cv | tail -1
done
