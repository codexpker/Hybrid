#!/usr/bin/env bash
# Bound research workspace; activate the native-fraction Python environment first.
set -euo pipefail
export PYTHONPATH="${HYBRID_SRC:-$PWD/src}${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
prefix=hybrid_tsad.native_fraction.operating_
pids=()
wait_all() {
  local status=0 pid
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  pids=()
  return "$status"
}
arms=(adaptive time fourier interval)
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu python -m "${prefix}state" "${arms[$gpu]}" &
  pids+=("$!")
done
wait_all
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu python -m "${prefix}eval" "$gpu" 4 &
  pids+=("$!")
done
CUDA_VISIBLE_DEVICES=0 python -m "${prefix}probe" &
pids+=("$!")
wait_all
python -m "${prefix}report"
CUDA_VISIBLE_DEVICES=0 python -m "${prefix}level_check"
