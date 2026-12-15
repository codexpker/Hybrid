#!/bin/bash
set -eu
export PYTHONPATH=${PYTHONPATH:-src} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
m=hybrid_tsad.lag_masked.generic_structure
z=results/lag_masked_generic_structure_v1
run() { echo "$(date -Is) $*"; python -u -m "$m" "$@"; }
real() {
  local name=$1 seed=$2
  if [[ "$name" == Own || "$seed" != 2025 ]]; then run source real "$name" "$seed"; fi
  run generic real "$name" "$seed"
}
syn() {
  if [[ "$1" == Own ]]; then run source syn Own 2025; fi
  run generic syn "$1" 2025
}
export CUDA_VISIBLE_DEVICES=$1
case $1 in
0) real Time 2026;;
1) real Time 2027;;
2) real Own 2025; real Own 2027;;
3) real Own 2026; real Time 2025;;
4) export CUDA_VISIBLE_DEVICES=0; syn Own;;
5) export CUDA_VISIBLE_DEVICES=1; syn Time; syn FrFT;;
esac
echo "$(date -Is) finished"
