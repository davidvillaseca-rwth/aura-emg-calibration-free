#!/bin/bash
# Re-test the candidate changes on four independent CovNet runs (A = v14, B = cnn_embcov, C, D).
# Output cache/final_oof_4r_<run>_<variant>.npy; scored by experiments/four_runs.py.
cd "$(dirname "$0")/.."   # run from the repo root
export OMP_NUM_THREADS=4
declare -A TAG=([A]=3 [B]=_embcov [C]=_covC [D]=_covD)
VARIANTS='base|X=0
w4|W_CNN_50=0.30 W_CNN2_50=0.45
w2|W_CNN_50=0.35 W_CNN2_50=0.25
l5|LGB_PARAMS=lambda_l2=20.0,min_child_samples=80
l6|LGB_PARAMS=extra_trees=True
l5w4|LGB_PARAMS=lambda_l2=20.0,min_child_samples=80 W_CNN_50=0.30 W_CNN2_50=0.45
l6w4|LGB_PARAMS=extra_trees=True W_CNN_50=0.30 W_CNN2_50=0.45
white|FEAT_TAG=_white'
jobs=()
for r in ${RUNS:-A B C D}; do
  while IFS='|' read -r name envs; do
    [ -f cache/final_oof_4r_${r}_${name}.npy ] || jobs+=("$r|$name|CNN2_TAG=${TAG[$r]} $envs")
  done <<< "$VARIANTS"
done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -d '\n' -I{} bash -c '
  IFS="|" read -r run name envs <<< "{}"
  env $envs OOF_TAG=_4r_${run}_${name} python -W ignore pipeline/final.py cv > cache/4r_${run}_${name}.log 2>&1
  echo "done $run $name: $(tail -1 cache/4r_${run}_${name}.log)"'
