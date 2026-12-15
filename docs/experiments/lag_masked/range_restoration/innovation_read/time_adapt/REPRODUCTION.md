# Reproducing the two-domain comparison

Start with the [Time-G structure experiment](../generic_structure/REPRODUCTION.md) and its immutable private results. The input schedule SHA256 and model identities are listed in [inputs.json](inputs.json), [models.csv](models.csv) and [training.json](training.json). The new private output root is `results/lag_masked_time_adapt_v1`. Do not reuse an incomplete output directory without checking the per-job receipts and claim files.

## Environment and execution

Use the original authorized project environment at the repository root. The scripts need the previous Time checkpoints, auxiliary pairs, source records, normalized target arrays, native evaluation implementation, original plans, old score banks and the previous private Inference.zip for its independent scorer files. Training never joins evaluation labels. The training index order is PSM then SMD for each of the three seeds. Each job writes its schedule, curve, three Adam snapshots and a final checkpoint. Reported results always use the final checkpoint.

```bash
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
m=hybrid_tsad.lag_masked.time_adapt
z=results/lag_masked_time_adapt_v1
mkdir -p "$z"
for i in 0 1 2 3; do
  jobs=$i
  if [ "$i" = 0 ]; then jobs="0 4"; fi
  if [ "$i" = 2 ]; then jobs="2 5"; fi
  CUDA_VISIBLE_DEVICES=$i python -u -m "$m" $jobs > "$z/train$i.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=$i python -u -m "${m}_score" > "$z/score$i.log" 2>&1 &
done
for i in 1 3; do
  CUDA_VISIBLE_DEVICES=$i python -u -m "${m}_pollution" > "$z/poll$i.log" 2>&1 &
done
python -u -m "${m}_archive" wait > "$z/collect.log" 2>&1 &
wait
CUDA_VISIBLE_DEVICES=2 python -m "${m}_evaluate" exposures
python -m "${m}_tables" "$z/tables"
python -m "${m}_report"
```

Each scoring job waits for the corresponding U verification receipt. Shared source estimates reuse the earlier formal score and both residual rankings on the original QUERY slice. The older banks lack some squared errors and the decomposition of the official score. A single additional pass supplies these columns and a fixed ADAPT monitoring grid. Accelerated and full scores are checked with absolute and relative tolerances of 0.00002. The archived score is preserved after comparison. Window indices are zero-based test stream indices. Event ends are exclusive.

The controlled branch is released after its corresponding U is sealed. It checks the last five actual updates before replaying the five intervention levels on temporary copies. These states are never exported or used in the main comparison. The archive collects the complete QUERY metrics only after all six formal endpoints and all 261 banks are available. The table generator uses [the experiment protocol](PROTOCOL.md), existing FrFT QUERY values and earlier multi-seed paper results. No selection is based on the reported outcomes.

## Independent inference

Unpack the private TimeG.zip into a separate directory. Check MANIFEST.sha256. Input windows have shape [batch,192,channels], are standardized with the original training statistics and must not cross record boundaries. The original deployment score is the first output column. The last two columns are the diagnostic absolute errors after averaging predictions.

```bash
export PYTHONPATH=src
python -m hybrid_tsad.lag_masked.correspondence_predict infer models/2025/PSM-U.pt windows.npy scores.npy cpu
```

Use SMD-U.pt for the shared SMD model. Z.pt and S.pt are common to both domains within a training seed. The model type innovation_C denotes the temporal reader, distinct from the historical paper model. The [export manifest](weights.json) binds each compact model to its training checkpoint. Only aggregate results and metadata are tracked in Git. The label-free inference package, per-step optimizer states, private plans and numeric score arrays stay in the authorized environment.

## Equivalence and diagnostic interpretation

An initial PSM replay on the second seed failed a raw parameter comparison on the shared key bias. For each receiver and band this bias adds the same dot product to every permitted candidate logit. Softmax cancels this term in exact arithmetic. Roundoff in the gradient of this redundant parameter can affect Adam. Two repeat replays disagreed with the original bias by up to 0.0000201, while all other weights differed by at most 0.00000012 and probe scores by less than 0.00000008. No training parameter, score, mask or saved model changed. The replay check now reports the bias separately, verifies all other tensors, the logged last-step target, both source losses, gradient norm and scores on the same 16 windows from schedule row 160. See [equivalence.json](equivalence.json). Entries in [replays.csv](replays.csv) capture the maximum error including the shared bias on the intervention run. An independent replay can give a slightly different value.

The exposure summary uses the mean squared standardized input over all 192 samples and channels, before masking. For the 21 recorded updates per seed we compare this quantity to the pre-clipping norm of the total gradient, which includes source and ranking terms. We do not equate input energy with gradient share. The control samples unique eligible ADAPT ends per device, without replacement when possible. All comparisons share a fixed nested slot permutation. Its resampling seed is 843504. The intervention estimates replacement of actual windows, including differences in operating conditions.

The device-level covariates use endpoint signals for ADAPT windows and QUERY windows whose entire footprints are normal. The mean absolute off-diagonal within-window-population correlation describes association strength across these endpoints. Correlation shift averages absolute differences of the two correlation matrices, including the diagonal. Constant channels map to zero. Level and scale shifts average absolute changes of channel medians and standard deviations. Descriptive rank correlations have 28 machine-level observations, with no claim of independent training replicates. Per-event percentiles use all non-event points on the same QUERY. Point prevalence, footprint overlap and event counts have distinct denominators.
