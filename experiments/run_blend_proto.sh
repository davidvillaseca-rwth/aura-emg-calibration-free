#!/bin/bash
# Blend weights re-tuned for the final prototype step (v13: deep 0.25, CovNet 0.35 -> 0.805)
cd "$(dirname "$0")/.."   # run from the repo root
for cfg in "0.15 0.45" "0.35 0.35" "0.2 0.25" "0.3 0.5"; do
  set -- $cfg
  echo "== deep $1, CovNet $2"
  W_CNN=$1 W_CNN2=$2 python -W ignore pipeline/final.py cv | tail -2
done
