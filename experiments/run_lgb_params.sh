#!/bin/bash
# LightGBM hyper-parameter variants in the full pipeline (v14 blend settings), network runs A and B.
# Baselines: cache/final_oof_gs_{A,B}_base.npy (0.8071 / 0.7896). Scored by experiments/lgb_params.py.
cd "$(dirname "$0")/.."   # run from the repo root
export OMP_NUM_THREADS=4
VARIANTS='l1|num_leaves=7,n_estimators=900
l2|num_leaves=31,min_child_samples=20
l3|feature_fraction=0.15
l4|feature_fraction=0.5
l5|lambda_l2=20.0,min_child_samples=80
l6|extra_trees=True'
jobs=()
while IFS='|' read -r name params; do
  jobs+=("A|$name|3|$params" "B|$name|_embcov|$params")
done <<< "$VARIANTS"
printf '%s\n' "${jobs[@]}" | xargs -P 4 -d '\n' -I{} bash -c '
  IFS="|" read -r run name tag params <<< "{}"
  LGB_PARAMS="$params" CNN2_TAG=$tag OOF_TAG=_lgb_${run}_${name} python -W ignore pipeline/final.py cv > cache/lgb_${run}_${name}.log 2>&1
  echo "done $run $name: $(tail -1 cache/lgb_${run}_${name}.log)"'
