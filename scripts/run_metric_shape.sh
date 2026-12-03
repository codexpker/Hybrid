#!/usr/bin/env bash
# Run in the bound native-fraction data workspace with the project Python active.
set -euo pipefail
export PYTHONPATH="${HYBRID_SRC:-$PWD/src}${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pkg=hybrid_tsad.native_fraction.metric_shape
pids=()
wait_all() {
  local status=0 pid
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  pids=()
  return "$status"
}
for gpu in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$gpu python -m "$pkg" "$((2025+gpu))" &
  pids+=("$!")
done
wait_all
python -m "${pkg}_eval" verify
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu python -m "${pkg}_eval" "$gpu" 4 &
  pids+=("$!")
done
CUDA_VISIBLE_DEVICES=0 python -m "${pkg}_probe" &
pids+=("$!")
wait_all
python -m "${pkg}_report"
