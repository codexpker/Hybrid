#!/usr/bin/env bash
# Run from the bound data workspace. Set HYBRID_SRC to the checkout's src directory.
set -euo pipefail
export PYTHONPATH="${HYBRID_SRC:-$PWD/src}${PYTHONPATH:+:$PYTHONPATH}"
seeds=(2025 2026 2027)
pids=()
wait_all() {
  local status=0 pid
  for pid in "${pids[@]}"; do
    wait "$pid" || status=1
  done
  pids=()
  return "$status"
}
for i in 0 1; do
  arm=endpoint
  if [[ "$i" == 1 ]]; then arm=time; fi
  CUDA_VISIBLE_DEVICES=$i python -m hybrid_tsad.native_fraction.relation_scale fit "$arm" "${seeds[@]}" &
  pids+=("$!")
done
wait_all
for gpu in 0 1 2 3; do
  (
    export CUDA_VISIBLE_DEVICES=$gpu
    for arm in endpoint time; do
      python -m hybrid_tsad.native_fraction.relation_scale public "$arm" "${seeds[@]}" "$gpu" 4
    done
  ) &
  pids+=("$!")
done
wait_all
python -m hybrid_tsad.native_fraction.relation_scale_diagnostics
python -m hybrid_tsad.native_fraction.relation_scale_publish
