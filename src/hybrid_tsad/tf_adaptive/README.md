# Hybrid V11 · frozen TF evidence readout

Run from the project root. See [protocol](../../../docs/experiments/tf_adaptive_v11/PROTOCOL.md) and [results](../../../docs/experiments/tf_adaptive_v11/README.md). Use Python with NumPy and pandas for public verification. Use Matplotlib for plots.

~~~bash
export PYTHONPATH=src
python -m hybrid_tsad.tf_adaptive.audit
python -m hybrid_tsad.tf_adaptive.figures
~~~

The audit checks every exported base artifact against index.json, then rebuilds the summaries in memory. Use audit --derive to write the derived CSVs to a fresh copy. For a portable public archive use git archive from the published commit as described in FILES.md.

## Authorized research archive

Start from a separate clean archive root with immutable historical dependencies and a fresh results/tf_adaptive_v11 directory. Keep checkpoints, numeric windows, labels, author metrics and row-level scores under their existing access controls. Never reset a prior run to reproduce it. Use the existing fixed preprocessing, TEP and HAI sources, SKAB metadata, historical V3, V6, V7 and V9/V10 assets including the original lock, parent identities, V9 R1 and H1_R1 and score shards. Set ATTR_DOC to the archived V3 multiscale results. The final public package contains hashes and tables for verification. Fresh neural inference requires the private checkpoints.

The run used Linux, Python 3.12.13, PyTorch 2.12.0+cu130, NumPy 2.4.6, pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.7.2, GCC 13.3 and four A40s.

~~~bash
set -eu
umask 077
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export INDEPENDENT_SRC="$PWD/replica/src"
# Extract the same committed src/ tree in replica/ before starting dispatch.
v11() { python -u -m "hybrid_tsad.tf_adaptive.$1" "${@:2}"; }
four_workers() {
    pids=()
    for gpu in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$gpu v11 "$@" &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
}
v11 register
four_workers queue cache
for seed in 2025 2026 2027; do v11 check "$seed"; done
four_workers queue train
v11 score freeze
four_workers score
v11 dispatch
for seed in 2025 2026 2027; do v11 verification "$seed"; done
v11 release
v11 verify_archive
~~~

The queue takes a nonblocking file lease per task. After an interrupted worker exits, restart the affected queue. Completed receipts are skipped. The resume file binds the optimizer, step, RNG and code identities. Dispatch can start while scoring is still active. It waits for every score receipt, verifies the historical axes and source-only scores, seals all raw data, then generates the offline derangements. Only the evaluation processes access benchmark outcomes. The real, controlled, attribution and independent results must reference one common seal. The independent process runs from INDEPENDENT_SRC. A synthetic dense-event VUS cross-check is available via hybrid_tsad.tf_adaptive.reproduce.test_ranges() outside active evaluation.

## Independent score interface

~~~bash
python -m hybrid_tsad.tf_adaptive.inference 2026 Adaptive.11 input.npy output.npy --valid mask.npy
~~~

The input contains FP32 fixed-coordinate windows of shape [N, channels, 192]. The optional Boolean mask has the same shape. Nonfinite input positions are always missing. Supply a new output path. Add --off to skip the H1 correction. For the other source endpoints use the state names in plan.json. Only source weights are used. No target optimization or threshold adaptation is implemented here.
