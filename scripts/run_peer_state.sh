#!/usr/bin/env bash
# Run from the author research root with weights, fixed plans and licensed inputs mounted.
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module=hybrid_tsad.native_fraction
stage=$1
logs=results/protected_peer_state/logs
mkdir -p "$logs"
case "$stage" in
source|target)
    entry=peer_state_source
    if [[ $stage == target ]]; then entry=peer_state_run; fi
    workers=()
    for gpu in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$gpu python -u -m "$module.$entry" "$gpu" 4 >"$logs/$stage$gpu" 2>&1 &
        workers+=("$!")
    done
    for pid in "${workers[@]}"; do wait "$pid"; done
    ;;
diagnostics)
    python -m "$module.peer_state_check"
    workers=()
    for gpu in 0 1 2; do
        (
            export CUDA_VISIBLE_DEVICES=$gpu
            python -m "$module.peer_state_context" "$((2025+gpu))"
            for init in source random; do
                python -m "$module.peer_state_probe" "$((2025+gpu))" "$init"
            done
        ) >"$logs/probe$gpu" 2>&1 &
        workers+=("$!")
    done
    for pid in "${workers[@]}"; do wait "$pid"; done
    ;;
metrics) python -u -m "$module.peer_state_collect" ;;
*) echo "Choose source, target, diagnostics or metrics." >&2; exit 2 ;;
esac
