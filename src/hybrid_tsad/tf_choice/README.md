# V12 Frozen path selection

[Research report](../../../docs/experiments/tf_choice_v12/REPORT.md) and [evaluation rules](../../../docs/experiments/tf_choice_v12/PROTOCOL.md). The public audit uses NumPy and pandas. From the repository root set PYTHONPATH to src and run python -m hybrid_tsad.tf_choice.audit. In a separate copy, --derive regenerates the derived tables. This comparison uses the archived V11 overall and mechanisms tables and the historical public comparison table.

## Authorized replay

Use a separate clean output namespace in a copy of the archive. Keep the original locked C-Z, V11 checkpoints, history caches and sealed scores, inputs, metrics implementations and permissions. Paths are relative to the archive root. Use the Linux CUDA environment recorded for V11 and set ATTR_DOC to the archived multiscale asset directory. The registered archive index is pinned by SHA-256. Do not delete or overwrite a completed run.

~~~bash
set -eu
umask 077
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export INDEPENDENT_SRC="$PWD/replica/src"
# Extract a clean copy of this commit's src/ tree into replica/ first.
v12() { python -u -m "hybrid_tsad.tf_choice.$1" "${@:2}"; }
workers() {
    pids=()
    for i in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$i v12 "$@" &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
}
v12 register
workers queue cache
workers queue train
v12 score freeze
workers score
v12 dispatch
v12 release
~~~

The scheduler takes per-task file leases. Restart only the affected queue when interrupted. Training checkpoints bind the input cache, frozen model, optimizer, state and trace. There is no sampling after initialization. Dispatch seals predictions, computes the offline derangement, starts separate outcome analysis processes, and runs an independent source checkout. Only successful outputs with a common seal may enter release.

## Single model

~~~bash
python -m hybrid_tsad.tf_choice.inference 2026 Context.Pair input.npy output.npy --valid valid.npy
~~~

Inputs are fixed-preprocessing FP32 windows [N, channels, 192] in their original channel slots. The optional Boolean observation mask has identical shape. Use a new output path. The inherited five history masks follow their channel slots. Logits are returned without thresholds or target adaptation. The independent implementation uses tf_adaptive.model.extract on the original frozen C once per window. The shared evaluation can reuse the archived F, L and C values, computing missing context exclusively from the original observations. Weights and raw scores remain in the authorized research archive.
