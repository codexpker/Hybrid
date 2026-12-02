# Reproducing the integrated conditional score

Use the pinned research environment, official TimeRadar dependency and author workspace described in the [existing source and role manifest](../local_evidence/README.md). The Git repository contains code, fitted scalar maps and compact result evidence. The numerical target arrays, frozen representation weights, per-window training matrices and per-point score shards reside on the author experiment host. Access to those files is required for rescoring. Previous single-value disagreement banks cannot recover the new local coordinates.

**Readout.** Only the most recent 32 inverse-transformed positions enter a window's Gram matrix. Retain the symmetric second moment of ((1,T_1^*,T_2^*,H^*)) per receiver on unique training/support keys. This suffices for exact local mean squared residuals with any of the three fitted coefficients. Store only source replay moments of ((1,T_1^*,T_2^*)); the anchor penalizes changes in conditional means. During public/QUERY scoring compute all required outputs from the current chunk and release local features. Indices are right endpoints. The 100-point and 512-point input intervals start at index minus 99 and index minus 611, respectively. Source TEP uses the separate shorter history. Each bank has one public index and one isolated suffix index. Adapted scores only have entries on the suffix.

**Numerical checks.** The batch front end calls upstream chirp kernels with a distinct order per window. The original B1 call resets an isolated RNG for every window. For a fixed channel width this yields the same complementary ten-copy bit pattern; the batched implementation broadcasts those bits without mixing examples or advancing the training RNG. In the official-initial arm the trained project branches are absent and both residual injection and the order adjustment are identically zero. SWaT uses the original one-window history encoder to compute its memory and order. All tasks use the original stable CPU history fit for edge qualification. An initial batched fit selected a different edge on a near tie in SMD. The final pilots compare local mean, sample variance, historical innovation and full S to direct B1 on actual input windows. GPU implementations can differ slightly through floating-point operation order. Pilot receipts give absolute errors and throughput; complete banks are compared to the archived endpoint V separately. Each new AP and ROC-AUC is independently recomputed from sorted scores. VUS uses the existing fixed implementation with window size 100 and 250 thresholds.

**Execution.** From the author workspace root set PYTHONPATH to this checkout's src directory. Keep OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS at 1. The two prep processes can run concurrently on distinct GPUs. The queue reads their GNU time receipts and all registered pilot timings under the same results directory.

```sh
code=/path/to/Hybrid
export PYTHONPATH="$code/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=results/normal_agreement_target_v1
mkdir -p "$out/logs"
CUDA_VISIBLE_DEVICES=0 /usr/bin/time -f '%e' -o "$out/logs/source_full.time" python -m hybrid_tsad.normal_agreement_adapt full
CUDA_VISIBLE_DEVICES=1 /usr/bin/time -f '%e' -o "$out/logs/source_initial.time" python -m hybrid_tsad.normal_agreement_adapt initial
python "$code/scripts/run_normal_agreement_queue.py"
python "$code/scripts/evaluate_normal_agreement_queue.py"
/usr/bin/time -f '%e' -o "$out/logs/raw.cpu" env CUDA_VISIBLE_DEVICES='' python -m hybrid_tsad.normal_agreement_raw_probe
python "$code/scripts/summarize_agreement_support.py"
python "$code/scripts/archive_normal_agreement_results.py" . "$out/published"
```

For a single task, the normal_agreement_score module takes TASK, full/initial, and train/adapt/score; score additionally takes a zero-based shard number and shard count. Train extracts eligible inputs and adapt performs all fixed updates independently from the named source map. The metric evaluator reads score banks after endpoint sealing. Each task uses the archived support and replay plans from the previous full detector. For a fresh reproduction, use a separate experiment workspace with the immutable parent assets; preserve completed directories.

**Table reconstruction.** With Python 3 from the Git checkout, use the following command. It requires only the published per-machine result and support CSVs. Device SD and win/tie/loss counts refer to machine heterogeneity under the single development seed. Missing F for the other 18 machines has no entry.

```sh
python scripts/build_normal_agreement_results.py docs/experiments/normal_agreement_target
```
