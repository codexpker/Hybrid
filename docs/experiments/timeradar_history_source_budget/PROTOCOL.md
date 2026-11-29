# Fixed 1,920-step source budget

The parent is [41e733bbf2907aa820afb173d16ba844501e8704](https://github.com/codexpker/Hybrid/tree/41e733bbf2907aa820afb173d16ba844501e8704). This experiment changes the source training budget only. The 240-step Z/U/F study and its F gradient revision remain versioned separately.

| Fold | Source trajectories | Evaluated targets |
| --- | --- | --- |
| TEP + SMD | Matched native, full history, own-variable history, fine-scale history | PSM and SWaT public Z |
| TEP + HAI, all SMD excluded | Matched native and full history | All 28 SMD machines in public Z |

The source FIT and normal SELECT arrays, variable order, complete-record windows, scaler and evaluation implementation are inherited. Recreate the original normal FIT random stream from seed 2025, verify the first 240 batches byte-for-byte, and keep drawing through the fixed step 1,920. Every batch has 16 windows per source. The source extension keeps the 32-window normal SELECT panel and the 40-step interval. The earliest lowest Copy MSE chooses the only score-generating checkpoint. The step-1,920 state is also retained.

The continuation gate verifies the selected weight equals step 240 in the archived optimizer checkpoint, per-parameter AdamW steps are 240, the optimizer groups and hyperparameters match, and the training and validation histories agree with their archived records. All six states were recoverable. The two ablation optimizer states were available in the previous run's retained shared-memory directory and are copied into the new durable run as `state.pt`. The continuation keeps optimizer moments and learning rate. Warmup applied to the original first 24 steps only. An unavailable state within a matched fold would require a full same-plan restart of that fold. [Sealed source plans and parent identities](budget_contract.json)

Public reporting preserves the original same-axis comparisons, timing permissions and per-machine SMD aggregation. All new weights receive new native endpoint variance scores. Older public/ablation rows and official or external baselines come from their recorded banks and metrics. Source-selected full and native Z scores may also be sliced to an isolated QUERY panel after checking equality of the entire required numeric input and time dependency. This panel compares different-budget Z checkpoints only.

The relative-shift and energy-matched amplitude probe uses the previous qualified input banks and exact score ticks, with the same native V. The postprocessor compares all expected probe keys against the archive. No endpoint selection, threshold fitting, normalization change or score fusion uses probe or public outcomes.

## Execution and artifacts

Reuse the TimeRadar environment and put repository source on PYTHONPATH. Prepare with `python -m hybrid_tsad.timeradar_history_source_budget prepare WORKSPACE OUTPUT`. Schedule the four-card execution with `python scripts/run_timeradar_history_source_budget.py WORKSPACE OUTPUT`. Rebuild metrics with `python -m hybrid_tsad.timeradar_history_source_budget_metrics WORKSPACE OUTPUT`. Render tables and SELECT curves with `python scripts/build_timeradar_history_source_budget.py EVIDENCE FIGURE.svg`.

The persistent study directory is `results/timeradar_history_source_budget_v1` on the research server, containing the two plans, archived step-240 checkpoints with optimizer states, six selected checkpoints, six terminal states, raw curves and score shards. Raw inputs and model weights remain access-controlled. The repository publishes the aggregate values, per-device comparisons, plot and artifact identities.
