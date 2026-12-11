#!/bin/bash
# Ranks 40 and 80 (doc section 4.6, pre-declared): QR with budget = R, and random placement.
# Same functions as run_rank_sweep.sh. Four chunks per run.
set -e
cd "$(dirname "$0")/.."
PY=/opt/anaconda3/bin/python
OUT=data/results/sensing_curves

run_random() {  # R
  R=$1
  for c in 0 1 2 3; do
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
      $PY scripts/random_sensing_curve.py --rank $R --chunk $c --nchunks 4 > $OUT/random_R${R}_chunk$c.out 2>&1 &
  done
}

run_qr() {  # R, budget = R
  R=$1
  for c in 0 1 2 3; do
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
      $PY scripts/sensing_depth_curve.py --rank $R --budget $R --chunk $c --nchunks 4 --threads 2 > $OUT/R${R}_chunk$c.out 2>&1 &
  done
}

for R in 40 80; do
  echo "start QR R$R and random R$R $(date)"
  run_qr $R
  run_random $R
  wait
  echo "done R$R $(date)"
done
echo "all done $(date)"
