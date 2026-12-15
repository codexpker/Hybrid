# Reproducing the selective mixed-target update

Use the authorized environment, original plans and checkpoints in [Time-G adaptation](../time_adapt/REPRODUCTION.md) and [the matched balancing study](../time_balance/REPRODUCTION.md). The public numerical export contains aggregate derivatives. The source data, per-window weights, target labels, full training states and inference package remain in the authorized workspace. No paper file is needed.

## GPU workflow

Run at the repository root, with the historical result roots mounted read-only. Start with a fresh results/lag_masked_time_selective_v1 directory. Existing files are never needed as staging space. The chunks below use barriers for clarity. In the reported run, each U4 started when its corresponding weight cache and GPU were available. Four GPU workers claimed score files by model and device as training finished. The offline aggregation requires all six endpoints.

```bash
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
m=hybrid_tsad.lag_masked.time_selective
z=results/lag_masked_time_selective_v1
mkdir "$z"
batch() {
  phase="$1"; shift
  gpu=0
  pids=""
  for index in "$@"; do
    CUDA_VISIBLE_DEVICES=$gpu python -um "$m" "$phase" "$index" >"$z/${phase}_$index.log" 2>&1 &
    pids="$pids $!"
    gpu=$((gpu+1))
  done
  for pid in $pids; do wait "$pid"; done
}
batch fit 2025 2026 2027
batch prepare 0 1 2 3
batch prepare 4 5
batch train 0 1 2 3
batch train 4 5
for phase in probe score post; do
  pids=""
  for gpu in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$gpu python -um "${m}_work" "$phase" >"$z/${phase}_gpu$gpu.log" 2>&1 &
    pids="$pids $!"
  done
  for pid in $pids; do wait "$pid"; done
done
python -um "${m}_collect" archive results audit
python -um "${m}_audit"
python -m "${m}_tables" "$z/tables"
python -m "${m}_report"
```

Job indices 0–2 are SMD, 3–5 PSM, in increasing seed order within each domain. The training code verifies the target stream, initial Z digest, corresponding frozen S, optimizer initialization, source-plan hashes and Generic configuration. A unit-weight gradient is checked against the historical entry point. The weighted update is checked against the sum of 16 individual native losses. Each four-window microbatch uses the prescribed masks. Scalar reliability is detached and applied to the complete original target window loss. No batch renormalization is performed. All 2,000 updates use the original global gradient clip. The normal source and Generic terms are unchanged.

The score queue uses the prior accelerated inference code, the input digest and both QUERY boundaries. The original full forward is checked at the start of each file. Evaluation reads the previous banks for paired event ranks without running their models. The post task computes diagnostic weights on every PSM QUERY endpoint using S only after training. The label-dependent commands are confined to the final analysis. The temporary audit.pkl is a local derivative of restricted data. Never load a pickle from an untrusted party.

## Reading the results

U4-specific metrics, banks, events, risk, training, weight calibration and optimizer probes have their own files. The combined all_tasks, by_seed, main, effects, paired, PSM and SMD tables reference the previous numerical export for all six earlier states. Run the last two modules without arguments to rebuild from the repository alone. The HTML includes an interpretation of this exact run, which should be checked separately if repeating the study.

weight_groups reports statistics by seed and machine. A clean window has 192 normal points. An overlap window has at least one labeled point. The endpoint group uses only the last label. Normal quartile cutoffs use repeated ADAPT exposures within each device. Motion denotes mean squared first differences. The upper error group uses the final quartile of full-window joint MSE under S. Here G is the reduction in that MSE. The corresponding QUERY risk table uses endpoint MSE under each state. In weight_separation the self_r, cross_r, view_r and w columns are AUCs for the negative component or weight. Matched AUC uses only comparisons within the same device, seed and normal-error bin. Bins use 5-percentile increments and the top bin includes the upper tail. Each stratum is weighted by its number of positive-negative pairs. Missing two-class comparisons are omitted from AUC only. No such strata change training. In PSM_post the clean and abnormal quartile summaries use cutoffs from full-footprint normal QUERY weights for description only. The reported event quantiles are averages of seed-specific quantiles.

## Independent inference

Extract Selective.zip in a clean directory. Verify the SHA-256 manifest. It includes Z, S and U4 for each seed, with one shared SMD U4 per seed. For input use float32 arrays shaped (batch,192,channels), in the original channel order with the original target normal scaling. Do not concatenate device histories. Run from the extracted directory with NumPy, torch and torch-frft.

```bash
sha256sum -c MANIFEST.sha256
export PYTHONPATH=src
python -m hybrid_tsad.lag_masked.correspondence_predict infer models/2025/PSM-U4.pt windows.npy scores.npy cpu
```

Column 0 is the original deployment score. Columns 1 and 2 are own and joint absolute residual diagnostics. U4 does not need a second model at deployment.

## Auditing the weight calculation outside the training environment

The same independent package includes the frozen estimator and source-only calibration files. This optional command uses S, not the U4 detector. It outputs the feature columns listed in the corresponding fit JSON, then the three reliability components and their combined weight.

```bash
PYTHONPATH=src python -m hybrid_tsad.lag_masked.time_selective_weight models/2025/S.pt fit2025.json windows.npy audit.npy cpu
```
