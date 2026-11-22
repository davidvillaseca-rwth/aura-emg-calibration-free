#!/bin/bash
# Per-recording-group blend weights and pseudo-label settings.
# Each variant sets the same values for both groups; groups are independent in final.py (each group's
# files only see that group's LightGBM and settings), so one run gives the result of that variant for
# the 50 Hz group AND for the 60 Hz group. experiments/group_settings.py then picks a setting per group
# with split-half selection and scores it on both network runs (A = v14 CovNet, B = second CovNet run).
cd "$(dirname "$0")/.."   # run from the repo root
export OMP_NUM_THREADS=4
VARIANTS="base:
w1:W_CNN=0.15 W_CNN2=0.45
w2:W_CNN=0.35 W_CNN2=0.25
w3:W_CNN=0.20 W_CNN2=0.25
w4:W_CNN=0.30 W_CNN2=0.45
w5:W_CNN=0.10 W_CNN2=0.30
p1:PL_FRAC=0.4
p2:PL_FRAC=0.8
p3:PL_ROUNDS=1
p4:PL_ROUNDS=3
p5:PL_ROUNDS=0"
jobs=()
while IFS=: read -r name envs; do
  jobs+=("A|$name|CNN2_TAG=3 $envs" "B|$name|CNN2_TAG=_embcov $envs")
done <<< "$VARIANTS"
printf '%s\n' "${jobs[@]}" | xargs -P 4 -I{} bash -c '
  IFS="|" read -r run name envs <<< "{}"
  env $envs OOF_TAG=_gs_${run}_${name} python -W ignore pipeline/final.py cv > cache/gs_${run}_${name}.log 2>&1
  echo "done $run $name: $(tail -1 cache/gs_${run}_${name}.log)"'
