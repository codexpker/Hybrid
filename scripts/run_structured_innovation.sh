#!/usr/bin/env bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pkg=hybrid_tsad.native_fraction
out=results/structured_innovation
mkdir -p "$out"
workers=()
case "$1" in
chain)
    python -m "$pkg.structure_chain"
    python -m "$pkg.structure_controls" cross
    ;;
source)
    for i in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$i python -um "$pkg.structured_fit" "$i" >"$out/source$i.log" 2>&1 &
        workers+=("$!")
    done
    ;;
checks)
    python -m "$pkg.structure_controls" check
    python -m "$pkg.structure_transfer" conditional
    python -m "$pkg.structure_learning"
    python -m "$pkg.structure_identity" verify
    python -m "$pkg.structure_numerics"
    for i in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$i python -m "$pkg.structured_fit" "$i" fresh &
        workers+=("$!")
    done
    ;;
target)
    for i in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$i python -um "$pkg.structured_run" "$i" 4 >"$out/target$i.log" 2>&1 &
        workers+=("$!")
    done
    ;;
analysis)
    for i in 0 1 2; do
        CUDA_VISIBLE_DEVICES=$i python -um "$pkg.structured_report" "$((2025+i))" >"$out/adaptprobe$i.log" 2>&1 &
        workers+=("$!")
    done
    CUDA_VISIBLE_DEVICES=3 python -m "$pkg.structure_transfer" swat &
    workers+=("$!")
    python -m "$pkg.structured_report" collect
    python -m "$pkg.structure_identity" assets
    ;;
*) exit 2 ;;
esac
for pid in "${workers[@]}"; do wait "$pid"; done
