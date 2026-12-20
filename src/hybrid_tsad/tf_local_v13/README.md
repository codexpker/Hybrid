# V13 Local response and persistent fault evidence

[Protocol](../../../docs/experiments/tf_local_v13/PROTOCOL.md) · [Results](../../../docs/experiments/tf_local_v13/REPORT.md) · [Artifact guide](../../../docs/experiments/tf_local_v13/FILES.md)

Run the portable aggregate audit from the project root with NumPy, pandas and Python. Use --derive in a separate copy to regenerate the supporting tables.

~~~bash
PYTHONPATH=src python -m hybrid_tsad.tf_local_v13.audit
~~~

## Authorized full replay

Use a clean copy of the research archive and a fresh results/tf_local_v13 directory. Preserve the original archive. The C-Z checkpoints, V11 FIT banks, V12 score bank, input and evaluation assets must have their registered relative locations and hashes. Use the Linux CUDA environment in the audit and the original ATTR_DOC location for the multiscale asset index. Extract a second clean copy of the same src tree under replica for independent reloading. A complete replay creates new timing receipts. Compare actual predictions and parameter identities.

~~~bash
set -eu
umask 077
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export INDEPENDENT_SRC="$PWD/replica/src"
v13() { python -u -m "hybrid_tsad.tf_local_v13.$1" "${@:2}"; }
workers() {
  pids=()
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$i v13 "$@" &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
}
v13 checks
v13 register
workers queue cache
workers queue train
v13 score freeze
workers score
v13 dispatch
v13 release
v13 event_sensitivity
v13 publish
~~~

The original release remains private. publish exports event ordinals in place of absolute starts and ends under results/tf_local_v13/public_export. Copy this export into the experiment documentation directory of a separate checkout before deriving the public tables.

The training queue also accepts unfinished cache tasks. Launching the two queues separately keeps all four training workers available as soon as the three caches are ready. The original run overlapped preparation and training using this dependency and restarted one idle worker. File leases protect completed jobs. Only rerun workers for incomplete tasks. Never overwrite sealed banks or change the configuration after registration. The dense VUS and independent score checks run in the independent checkout. Source-side augmentation and all training losses are in cache.py and train.py. The local module and minimal inference endpoint are in model.py. Receiver identities are applied only after full scoring for simulator analysis.

## Single model

~~~bash
python -m hybrid_tsad.tf_local_v13.inference 2026 Aligned.Keep input.npy output.npy --valid valid.npy
~~~

Use a new output path. Supply float32 windows [N, channels, 192] on the archive's fixed preprocessing scale, in the original channel slots. The optional Boolean observation mask matches the input shape. Historical visibility masks belong to their channel slots. The endpoint loads C-Z and its fixed scale from the existing archive and the selected local head. L and V12 selectors are unnecessary for this path. Output logits are strictly compared with the corresponding normal-source Q95 only when reporting thresholded alarms. No decision rule depends on the task, domain or receiver labels.
