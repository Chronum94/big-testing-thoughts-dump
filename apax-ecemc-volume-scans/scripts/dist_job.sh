#!/usr/bin/env bash
# predictions for one arm on test_md and test_gen; run in pueue group cpu (4 cores per worker); skips existing; fails loudly
set -euo pipefail
cd /home/chronum/scratch/ecemc; a=$1; w=${PUEUE_WORKER_ID:-0}; c0=$(( (w % 3) * 4 ))
export PYTHONPATH=/home/chronum/apax-wt/avgnbr JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
for t in md gen; do [ -s dist/${a}_$t.npz ] || taskset -c $c0-$((c0+3)) /home/chronum/miniconda3/envs/apaxenv/bin/python dist/predict.py $a $t; done
