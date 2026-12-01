# Regenerating the unified-source development run

The workspace is the numerically populated research root on the A40 server. Use a new output directory, the retained upstream TimeRadar environment and the historical data/role loaders. A full Git checkout contains the project loaders; licensed SWaT values, the upstream checkpoint, source arrays and the historical numerical plans require separate access. The compatible parent native endpoint and its checksummed plans are under results/timeradar_history_smd28_v1. Its official 240-step matched recipe and archived receipts remain available even when the fitted native weights are reused. Target numerical plans come from results/timeradar_history_development_v1, the full normal support block from results/timeradar_history_frozen_u_v1, and the existing native Z shards from results/timeradar_history_source_config_v1. Only the target index arrays are read from the older development plan. The composite plan copies source/select/replay exclusively from the TEP/HAI fold.

From the research workspace, overlay this revision's changed hybrid_tsad modules onto a copy of the previously used tmp/history_formal/src runtime. Set PYTHONPATH to that copy and use the envs/timeradar Python interpreter. The launcher has one normal entry:

```bash
python /path/to/checkout/scripts/run_unified_lag.py /home/a312/tsad_research /path/to/new-output
```

The launcher binds checkpoints, fits the source, trains native U and native F, queues sharded causal features once per candidate state and input, fits the small U/F adaptation states, and reads target labels after score sealing. Its attach option is specific to joining the initially dispatched training processes on their assigned GPUs. The numerical archives include model states, optimizer diagnostics, source and support plans, teacher-free features, stage-specific score banks with availability and history indices, and per-sample probe scores. Checksum verification permits reuse of completed shards. The archived feature/score hashes require access to the underlying files.

## Data and mechanism checks

The completed private run is under `results/unified_lag_dev_v1` in the numerical workspace. The `source`, `adapt`, `banks`, `features` and native domain folders contain the artifacts identified in the published manifests. Native U and F share frozen encoder tensors; the paired scorer runs the U model forward and checks the second decoder's reconstruction against an independent F forward on the first and last endpoint of each shared shard. Rebuild the published tables and summary figure with `python scripts/build_unified_lag_results.py docs/experiments/unified_lag --figure`. The diagnostic `scripts/localize_unified_probe.py PROBE_FOLDER` reads the existing simulation seeds and score bank and recomputes the known-pair contrast on CPU. It does not update or replace any deployment score.

PSM includes its 25 numerical channels. SWaT retains the 31 columns in the established mapping, in this order (raw names have surrounding spaces stripped for display only):

```text
FIT101 LIT101 P101 AIT201 AIT202 AIT203 FIT201 P203 P205 DPIT301 FIT301
LIT301 P301 P302 AIT401 AIT402 FIT401 LIT401 AIT501 AIT502 AIT503 AIT504
FIT501 FIT502 FIT503 FIT504 PIT501 PIT502 PIT503 FIT601 P602
```

The domain normal training-prefix scaler includes its normal validation portion. Window normalization in the backbone is off. Candidate and native inputs have the same normal scaler, endpoint masks and legal history eligibility. F gives one event on PSM (191 labeled points) or SWaT (940 points) and 512 normal labels per domain. The documented additional numerical history is unlabeled. An archive-defined 413 normal window endpoints per domain overlap within the normal support block.

In the mechanism bank each of 32 independent seeds per width generates AR(1) drivers (coefficient .78), followers displaced by four samples with additive Gaussian noise of SD .04, and a driver-mean channel if needed. Simulations are independent of source fitting, model selection and public evaluation. Each trace is 612 samples. Only its last 24 samples can change. The smooth envelope vanishes at its endpoints. Compare each edit with clean, and relative delay with an equal-energy common shift. An alternating single-channel edit changes local temporal structure, with an equal-energy smooth single-channel control; it is not a pure change of self-lag. The weak pulse uses amplitude .1 on a single driver. Its common-change control applies the same envelope to all variables with amplitude .1/sqrt(C), matching total input edit energy exactly. AUC uses all scores within width/model; the paired mean and wins preserve simulation identities. The native control, official-start project model and trained model all receive the same traces.

The evaluator checks new AP and ROC-AUC against the existing independent rank calculation. VUS uses the archived implementation and parameters. External cold-start data acquisition and a second VUS implementation are outside this run. SMD is held out from all project source learning; historical target development exposure remains.
