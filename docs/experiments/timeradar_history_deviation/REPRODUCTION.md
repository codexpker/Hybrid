# Reproducing the integrated history experiment

The numerical contract was fixed before the new target rankings. Use the data workspace and installed TimeRadar environment described in the [source development contract](../timeradar_history_development/PROTOCOL.md). The reviewed protocol and the sole active schedule are linked from the [manuscript entry](../../../manuscript/next_generation_20261115/README.md). The source model and numerical features reside in researcher-controlled storage. A digest enables an identity check for someone who has the corresponding file.

## 1. Rebuild the published comparisons

From the checkout root with Python, matplotlib and the Python standard library:

```bash
python scripts/build_history_deviation_report.py docs/experiments/timeradar_history_deviation
```

This step reads full-precision metrics and intervention summaries. The matched public archive entries come from the fixed [source-budget entity table](../timeradar_history_source_budget/entity.csv). New-model AP and ROC-AUC are recomputed independently from indexed banks in the evaluator. The VUS results use the existing pinned RangeAUC_volume_opt implementation with windowSize=100 and thre=250. The review of VUS covers its inputs, axes and aggregation.

## 2. Refit target metrics or evaluate sealed banks

Set `WORKSPACE` to the root holding the source arrays, official weights, original plans, support windows and compatible external archives. Set `OUT` to the completed numerical run. Set `PYTHONPATH` to the absolute path of this checkout's `src` and use the project TimeRadar environment. To refit the small target metrics from frozen features, work on a copy of the run and invoke the evaluator:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -m hybrid_tsad.timeradar_history_deviation_eval "$WORKSPACE" "$OUT"
```

The evaluator verifies the identity of each feature shard, source replay indices, qualified support plans and overlap between the numerical TEST and QUERY arrays. It seals all target metrics and banks before opening target labels for evaluation. To reevaluate only existing scores, call `hybrid_tsad.timeradar_history_deviation_eval.evaluate(Path(WORKSPACE), Path(OUT))` from Python. The public external rows retain their archived context and training permissions. Historical F support metadata describe the original protocol. Only the input windows and sampling plan are inherited by the new F objective.

## 3. Train and score from the archived inputs

Use an empty writable output path with sufficient space. Bind the four authorized devices as in the existing project runner. All model features are computed once for each unique input within its arm and role. The CPU adaptation uses these frozen features for every scheduled optimizer update.

```bash
python scripts/run_timeradar_history_deviation.py "$WORKSPACE" "$OUT"
OMP_NUM_THREADS=1 python -m hybrid_tsad.timeradar_history_deviation_eval "$WORKSPACE" "$OUT"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python scripts/check_history_deviation_edits.py "$WORKSPACE" "$OUT"
```

The full and constant-history networks start from the same official weights and project seed. Copy-only Z reads the selected history model from `results/timeradar_history_development_v1/source/history`. The official-start F arm constructs the official model and the original seed-2025 history module. Both task-specific F inputs and their read-only sampling plans come from `results/timeradar_history_frozen_u_v1/{PSM,SWAT}/F_support_full_normal_block`. The reference source and replay plans are in `results/timeradar_history_development_v1/plans.npz`. PSM and SWaT retain their established data access and distribution conditions. No weights or raw SWaT observations are redistributed here.

The output contains source checkpoints, selection curves, per-shard feature identities, 64-dimensional target metric weights, score banks, source calibration and the fixed edit probe. The metric file combines arms only within the corresponding time axis. Synthetic edit labels cover the window, with no ground-truth assertion about a physical channel or causal lag.
