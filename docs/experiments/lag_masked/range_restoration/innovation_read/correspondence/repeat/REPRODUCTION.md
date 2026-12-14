# Matching and reproduction

Parent d425e2ab01ad63cefb0e11cbf999aecf2c64193a. Use the existing authorized server inputs, model packages and environments documented in the [single-seed study](../REPRODUCTION.md). The new private root is `results/lag_masked_swap_repeat_v1`. Keep `results/lag_masked_innovation_v1`, `results/lag_masked_swap_v1`, original MMA warm models, all source schedules and target identities unchanged. Use a fresh repeat root for a new run. No supervised support or target labels enter a gradient or checkpoint decision.

## Server commands

Run from the repository root with the existing data hierarchy. The four workers claim independent jobs by creating exclusive files. The example below waits for each source model before starting the worker on its device. The other two workers pick up eligible jobs immediately. The same worker polls both seeds. A lock left after interruption requires inspecting the log and artifacts before releasing that specific claim. Never overwrite a completed run.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
m=hybrid_tsad.lag_masked.objective
z=results/lag_masked_swap_repeat_v1
mkdir -p "$z"
for i in 0 1; do
  seed=$((2026+i))
  (
    export CUDA_VISIBLE_DEVICES=$i
    python -u -m ${m}_source "$seed" > "$z/Z$seed.log" &&
    python -u -m ${m}_repeat worker "$i" > "$z/lane$i.log"
  ) &
done
for i in 2 3; do
  CUDA_VISIBLE_DEVICES=$i python -u -m ${m}_repeat worker "$i" > "$z/lane$i.log" &
done
wait
CUDA_VISIBLE_DEVICES=0 python -m ${m}_audit final
for seed in 2026 2027; do
  python -m ${m}_repeat evaluate "$seed"
done
python -m ${m}_audit outlier
```

The training and scoring paths still use the original D implementation. The source selector uses `innovation_train.select`, so the extra history MSE affects training only. We reused `range_confirmation.ConfirmationRun.verify_warm`. Model initialization is checked tensor by tensor against the matching backbone and a read module initialized with the actual model seed. The fixed CPU evaluation masks are separate from CUDA training masks. The audit compares schedule hashes, first normal losses, the first auxiliary losses between corresponding S/U, the mixed plan ID and the selected checkpoint. Calibration uses one immutable set of proxy indices and the same fixed Gaussian draw stream for all seeds. Each arm has its own gradient ratio. The model is in eval mode with gradients enabled, including the historical dropout RNG replay between microbatches.

Z and S cover the union of public and QUERY endpoints where available, using one forward per window. U covers PSM QUERY only. The 2025 public Base-S supplement and original QUERY bank remain distinct. Reused results are indexed by seed and score digest. New banks have 96-window batches padded only at the end, and SWaT is split into six contiguous shards. First, last, and periodic batches are checked against the unpruned full reconstruction. The evaluator requires matching input and checkpoint identities, valid file hashes, and aligned boundaries. It computes metrics once the scores have been saved. There is no tuning step after evaluation.

## Rebuild and inference

Set `z` to the private repeat root, and `old` to the private 2025 export root used by the [previous package](../REPRODUCTION.md), containing the seven real checkpoints in subdirectories with `final.pt`. These commands do not train models. Run in a checkout containing the parent correspondence results and the historical range-restoration confirmation, U and SKAB tables. The report also reads the result interpretation in this directory.

```bash
export PYTHONPATH=src
m=hybrid_tsad.lag_masked.objective
python -m ${m}_export "$z" "$old"
python -m ${m}_tables "$z"
python -m ${m}_html
```

The private archive `Inference.zip` has all 21 inference models, SHA256 manifest, original MMA provenance and minimal import tree. In an empty extraction directory, install PyTorch, NumPy, torch-frft and vendor dependencies. Use the original preprocessing, column order and float32 standardized windows of shape [N,192,C].

```bash
export PYTHONPATH=src
python -m hybrid_tsad.lag_masked.correspondence_predict infer models/2026/BaseU.pt windows.npy scores.npy cpu
```

Only column zero is the original formal endpoint score. The two following columns are absolute residual diagnostics from the own and joint paths. The CPU check in an isolated extraction used two eight-channel windows sampled by NumPy default_rng(123). For all 21 models the formal column agreed exactly with model.score, and the largest full versus last-patch discrepancy was below 2.39 × 10⁻⁷. Do not pool raw scores across seeds or use a test-label ROC point as a calibration threshold.

## Result files

- [Model and training plans](models.csv), [initial states](initial.csv), [first step](first.csv), [new source curves](source_curves.csv), [scales and weights](calibration.json), [inference mapping](weights.json), [score receipts](banks.csv), [timing](cost.csv).
- [Main table](main.csv), [seed results](absolute.csv), [original paper reference](paper_reference.csv), [reference summary](paper_summary.csv). Four shared reference metrics use original axes. The development detector adds interpolated TPR at 5% empirical FPR.
- [QUERY](query.csv), [all paired effects](query_effects.csv), [paired summary](query_summary.csv), [event rankings](events.csv), [rank contributions](attribution.csv), [contribution summary](attribution_summary.csv).
- [Public seed differences](public_effects.csv), [summary](public_summary.csv), [device/file scores](units.csv), [absolute dispersion across seeds](unit_absolute_summary.csv), [outlier check](outlier.csv), [paired device/file differences](paired_units.csv), [device/file dispersion across seeds](unit_summary.csv), [concentration](spread.csv), [all 28 machines](smd.csv).
- [All metric rows](metrics.csv), [all events](all_events.csv.gz), [source validation](source_holdout.csv). In metrics.csv the additional columns cut, fpr and tpr refer to a separate HAI-only source calibration procedure. The cutoff is the ceil(.95×511)-th order statistic from the same 510 normal windows as before, applied with strict exceedance. No rank comparison relies on matching these actual false alarm rates.
