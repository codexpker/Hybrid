#!/usr/bin/env bash
# In the original data workspace, point PYTHONPATH at the checkout's src directory.
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
p=${PYTHON:-python}
pkg=hybrid_tsad.native_fraction
wait_all(){ local bad=0; for pid in "$@"; do wait "$pid" || bad=1; done; return "$bad"; }
fit(){ local gpu=$1 domain=$2 arm=$3 init=$4
    CUDA_VISIBLE_DEVICES=$gpu "$p" -m "$pkg.receiver_model" "$domain" "$arm:2025:$init" "$arm:2026:$init" "$arm:2027:$init"
}
"$p" -m "$pkg.receiver_diagnose"
CUDA_VISIBLE_DEVICES=0 "$p" -m "$pkg.receiver_model" source endpoint:2025:fresh & a=$!
CUDA_VISIBLE_DEVICES=1 "$p" -m "$pkg.receiver_model" source history:2025:fresh & b=$!
CUDA_VISIBLE_DEVICES=2 "$p" -m "$pkg.receiver_model" synthetic endpoint:2025:fresh & c=$!
CUDA_VISIBLE_DEVICES=3 "$p" -m "$pkg.receiver_model" synthetic history:2025:fresh & d=$!
wait_all "$a" "$b" "$c" "$d"
"$p" -m "$pkg.receiver_probe"
fit 0 source endpoint fresh & a=$!; fit 1 source history fresh & b=$!
fit 2 source time fresh & c=$!; fit 3 source fourier fresh & d=$!
wait_all "$a" "$b" "$c" "$d"
for domain in PSM SWAT SMD; do
    fit 0 "$domain" endpoint source & a=$!; fit 1 "$domain" endpoint fresh & b=$!; fit 2 "$domain" history source & c=$!
    wait_all "$a" "$b" "$c"
done
for stage in detect adapt budget; do
    jobs=()
    for gpu in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$gpu "$p" -m "$pkg.receiver_eval" "$stage" & jobs+=("$!"); done
    wait_all "${jobs[@]}"
done
"$p" -m "$pkg.receiver_probe" real
"$p" -m "$pkg.receiver_eval" metrics
"$p" -m "$pkg.receiver_publish"
