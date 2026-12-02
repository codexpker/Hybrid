#!/usr/bin/env bash
# Run in the bound research workspace; PYTHONPATH must include the checkout's src.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=${PYTHON:-python}
pkg=hybrid_tsad.native_fraction
wait_all(){ local code=0; for child in "$@"; do wait "$child" || code=1; done; return "$code"; }
children=()
for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$gpu "$p" -m "$pkg.anchored_cross" "$gpu" & children+=("$!")
done
wait_all "${children[@]}"
"$p" -m "$pkg.anchored_checks"
arms=(endpoint history joint time)
children=()
for gpu in 0 1 2 3; do
    arm=${arms[$gpu]}
    (
        for seed in 2025 2026 2027; do
            CUDA_VISIBLE_DEVICES=$gpu "$p" -m "$pkg.anchored_model" "$arm:$seed:source:fresh"
            CUDA_VISIBLE_DEVICES=$gpu "$p" -m "$pkg.anchored_eval" "$arm:$seed:fresh"
        done
    ) & children+=("$!")
done
wait_all "${children[@]}"
children=()
for gpu in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$gpu "$p" -m "$pkg.anchored_eval" "endpoint:$((2025+gpu)):random" & children+=("$!")
done
CUDA_VISIBLE_DEVICES=3 "$p" -m "$pkg.anchored_probe"
wait_all "${children[@]}"
"$p" -m "$pkg.anchored_validate"
"$p" -m "$pkg.anchored_eval" metrics
"$p" -m "$pkg.anchored_publish"
