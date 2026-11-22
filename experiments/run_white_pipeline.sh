#!/bin/bash
# Full pipeline with noise-whitened hand features vs original, for two independent network runs.
cd "$(dirname "$0")/.."   # run from the repo root
run () { echo "== $1 features, network run $2"; cp cache/feat_$3/feat_train.pkl cache/feat_train.pkl; cp cache/feat_$3/feat_test.pkl cache/feat_test.pkl
         CNN2_TAG=$4 python -W ignore pipeline/final.py cv | tail -2; }
mkdir -p cache/feat_white && cp cache/feat_train_white.pkl cache/feat_white/feat_train.pkl && cp cache/feat_test_white.pkl cache/feat_white/feat_test.pkl
run original A orig 3
run whitened A white 3
run original B orig _embcov
run whitened B white _embcov
cp cache/feat_orig/feat_train.pkl cache/feat_train.pkl; cp cache/feat_orig/feat_test.pkl cache/feat_test.pkl
echo "restored original features"
