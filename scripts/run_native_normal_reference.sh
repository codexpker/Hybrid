#!/usr/bin/env bash
# Invoke inside the bound research workspace with the checkout's src on PYTHONPATH.
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=${PYTHON:-python}
pkg=hybrid_tsad.native_fraction
train() {
    local gpu=$1 variant=$2 domain=$3 init=$4
    CUDA_VISIBLE_DEVICES="$gpu" "$p" -m "$pkg.reference_model" "$domain" "$variant:2025:$init" "$variant:2026:$init" "$variant:2027:$init"
}
wait_all() {
    local failure=0
    for pid in "$@"; do wait "$pid" || failure=1; done
    return "$failure"
}
train 0 full source fresh & a=$!
train 1 protected source fresh & b=$!
train 2 time source fresh & c=$!
train 3 fourier source fresh & d=$!
wait_all "$a" "$b" "$c" "$d"
CUDA_VISIBLE_DEVICES=3 "$p" -m "$pkg.reference_model" source anchor:2025:fresh & a=$!
train 0 full PSM source & b=$!
train 1 full SWAT source & c=$!
train 2 full SMD source & d=$!
wait_all "$a" "$b" "$c" "$d"
"$p" -m "$pkg.reference_checks"
for stage in dev adapt; do
    pids=()
    for gpu in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="$gpu" "$p" -m "$pkg.reference_eval" "$stage" & pids+=("$!")
    done
    wait_all "${pids[@]}"
done
"$p" -m "$pkg.reference_eval" metrics
"$p" -m "$pkg.reference_publish"
"$p" -m "$pkg.reference_attribution" adapted
