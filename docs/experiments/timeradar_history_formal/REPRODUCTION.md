# Reproduction and asset access

The formal evidence is frozen at [151850c](https://github.com/codexpker/Hybrid/tree/151850c9e463ca5a5c79e4e0c57f5b17c8b6a0fc). The [algorithm and evaluation contract](CONTRACT.md) binds each source fold, data role, budget, calibration and scoring rule. The [review package](../../../manuscript/next_generation_20261115/README.md) uses this evidence throughout.

## 1. Rebuild tables, figures and the review PDF from repository CSVs

From the checkout root with Python, pandas and matplotlib:

```bash
python scripts/build_history_review.py --output /path/to/empty-review-directory
```

Add `--pdf` with Pandoc 3.8 and Tectonic 0.17 on PATH. This is the same entry for the manuscript table regions, full four-metric tables, device-level pairs, architecture diagram, three paired AP plots and two review PDFs. The tabular source is [entity.csv](entity.csv) and the F population is [eligibility.csv](eligibility.csv). Absolute values use the 0–1 scale. Paired AP plots use percentage points. Device dispersion describes variation across SMD machines under one project training seed.

The entry rebuilds into the requested output directory. Generated manuscript table regions and figures can be copied back when publishing a paper revision. To verify the frozen evidence in a separate directory, compare the generated macro and paired tables with [macro.csv](macro.csv), [paired_entity.csv](paired_entity.csv) and [paired_summary.csv](paired_summary.csv). Compare CSV values numerically to allow differences in Python library text serialization.

## 2. Evaluate retained banks or reproduce scores from frozen states

The formal [bank manifest](bank_manifest.csv) binds 392 indexed score banks. The [first package](../timeradar_history_deviation/bank_manifest.csv) binds 24 additional development banks, whose compatible results are reused. The banks, numerical inputs and weights are held in the authorized research workspace. This checkout distributes identities and tabulated outputs. Access to the numerical archives is required for this level.

With the checkout's src directory on PYTHONPATH in the archived TimeRadar environment, use the existing bank evaluator. This example recomputes the pinned VUS metrics (windowSize=100, thre=250) and AP/ROC-AUC on one retained machine without fitting either stage. Set the environment variables WORKSPACE and FORMAL to the numerical workspace and the retained formal run.

```bash
CUDA_VISIBLE_DEVICES="" python - <<'PY'
from pathlib import Path
from os import environ
from hybrid_tsad.timeradar_history_formal_eval import evaluate_entity
from hybrid_tsad.timeradar_history_source_budget_metrics import csv_rows

workspace = Path(environ["WORKSPACE"])
formal = Path(environ["FORMAL"])
banks = csv_rows(formal / "bank_manifest.csv")
for row in evaluate_entity("machine-1-1", w=workspace, out=formal, banks=banks):
    print(row)
PY
```

The evaluation run independently checked AP and ROC-AUC for every new bank. The receipts check VUS inputs, axes and aggregation with the pinned VUS implementation. A second VUS implementation was outside that verification. [Formal review](review.json) · [Development review](../timeradar_history_deviation/review.json)

For frozen feature extraction, the module `hybrid_tsad.timeradar_history_formal` exposes `bind` and `extract`. The driver lists the exact jobs and precedes them with the fold, input and support checks. Use a new output directory, preserving the fit receipts with each selected source checkpoint in the same fold layout. Each child command has these positional arguments:

```text
python -m hybrid_tsad.timeradar_history_formal extract WORKSPACE OUT FOLD ARM TASK PART PARTS
```

The recorded formal shards enumerate arms and tasks in [features.csv](features.csv). The inherited copy-only checkpoint is loaded from the matching source root. Official-start uses the official weights and the initial project history path. Features store one V scalar and two 64-coordinate halves. Each score uses the retained source calibration and either a uniform metric or the saved `w` vector in the corresponding `metric.npz`. The fold-specific index plans and `coordinates` and `score` in the evaluator specify the reconstruction. Calling the full evaluation entry after extraction refits only the 64-logit metrics from the fixed support plans before scoring. The archived full run performed all necessary extraction and evaluation. This review rebuild uses the earlier completed numerical checks.

## 3. Rerun training with archived inputs and initializations

Required inputs include the official TimeRadar checkout and its hash-pinned pretrained file, PyTorch and CUDA environment, the public data with archived source/target scaling, normal FIT and SELECT roles, U replay plans, labeled F support footprints and their associated label and metric manifests. The shared TEP plus SMD development fold is in `results/timeradar_history_development_v1` under the data workspace. The SMD-excluded TEP plus HAI fold is in `results/timeradar_history_smd28_v1`. Qualified F supports are in `results/timeradar_history_paper_v1` and the two-domain frozen-U archive. The fixed weak edit bank uses `results/controlled_complementarity_20261121_v2` and its original scale records. The [development recipe and exact environment](../timeradar_history_deviation/REPRODUCTION.md), [runtime receipt](../timeradar_history_deviation/runtime.json) and [formal fold identity](fold.json) identify these dependencies.

Set OUT to a new research-run directory and DEV to the completed a8f1572 numerical development run containing its feature and score banks. Put the checkout's src directory on PYTHONPATH. The frozen run uses four GPU workers and the following entry points:

```bash
python scripts/run_history_formal.py "$WORKSPACE" "$OUT"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m hybrid_tsad.timeradar_history_formal_eval "$WORKSPACE" "$OUT" "$DEV" --workers 8
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 python scripts/check_formal_weak.py "$WORKSPACE" "$OUT" "$DEV"
```

The new-repository review verified reconstruction from CSV and checked the archive inventory. The original experiment executed the source fits, feature extraction, target fitting and scoring with these archived dependencies. A fresh cold start from raw public releases was outside the review rebuild. The inherited source plans, numerical preparation, official dependency and checkpoint are required inputs to the provided driver.

## Asset retention and the 30 November cleanup

| Asset | Retained status and dependency |
|---|---|
| Formal evidence | All per-entity summaries, selections, identities and hashes are tracked. Private formal score banks, 160 feature shards, four learned weights and 96 fitted target metric states remain in the research workspace, with a local retained copy of the numerical products. |
| Two-domain dependency | The 24 original score banks and two fitted source checkpoints are archived. The development features are present in shared memory and have a verified local retained copy. The persistent server development copy contains feature receipts. Restore the development arrays from the retained copy to reuse them when shared memory has been cleared. |
| Old TimesFM–LEFT experiments | 118 cached hidden-activation files were removed. The archive retains weights, inputs, plans, scores and hashes. The executed TimesFM hidden encoder and U cache entry exist at the frozen paths below. |
| Early TimeRadar few-shot repair runs | Three `raw_complex64.npy` files for MSL, PSM and SMD were removed. Retained recipes require the old encoder, original standardized values, exact window mapping and RNG state. The retained legacy run contains `evaluate_with_input_archive_v2.py`, `repair_event_archive.py` and the archive metadata. Legacy regeneration from these prerequisites has not been replayed or byte-verified after cleanup. |

The cleanup removed 121 regenerable activations, releasing about 159.334 GiB. The cleanup receipt compared SHA-256 for 2,622 retained files and verified that current TimeRadar paths and shared-memory workspaces were outside the removal set. The detailed path ledger, timestamps and retained hashes remain in the private cleanup archive. Replay of the archived extraction paths was outside this review. The current table/PDF build has no dependency on the removed files. [Cleanup summary](CLEANUP_20261130.json) · [Archived TimesFM feature encoder](https://github.com/codexpker/Hybrid/blob/151850c9e463ca5a5c79e4e0c57f5b17c8b6a0fc/docs/experiments/left_timesfm_hidden_20261126/executed_source/timesfm_hidden.py) · [Archived cache workflow](https://github.com/codexpker/Hybrid/blob/151850c9e463ca5a5c79e4e0c57f5b17c8b6a0fc/docs/experiments/left_timesfm_hidden_20261126/executed_source/u_timesfm_hidden.py)
