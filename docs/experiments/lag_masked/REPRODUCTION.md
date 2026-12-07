# Reproduction layers and current execution

The source package is hybrid_tsad.lag_masked; commands are shared across modes and targets. It requires the existing lawful author workspace with its private source records, numeric target bindings and original role/support plans. None are redistributed. Existing PyTorch2.12.0/CUDA13.0/torch-frft0.8.1 environment is warm-reused without rebuilding.

## Necessary witnesses

~~~sh
python -m hybrid_tsad.lag_masked checks
~~~

Actual CUDA checks use legal TEP/HAI batches and all30 input/plan bindings. checks.json records isolation, endpoint transforms, no-candidate fallback, parameter count invariance, zero residual branch, variable/mask permutation and later real gradients/updates. official_equivalence.json records direct original-detector comparisons under identical parameters/masks, plus the upstream unused-annotation import shim.

The witness does not modify any formal trajectory. Checks are not detection evidence.

## Fixed training DAG

~~~sh
# Run four independent workers with distinct visible CUDA devices:
CUDA_VISIBLE_DEVICES=0 python -m hybrid_tsad.lag_masked worker --worker 0
CUDA_VISIBLE_DEVICES=1 python -m hybrid_tsad.lag_masked worker --worker 1
CUDA_VISIBLE_DEVICES=2 python -m hybrid_tsad.lag_masked worker --worker 2
CUDA_VISIBLE_DEVICES=3 python -m hybrid_tsad.lag_masked worker --worker 3
~~~

The queue manifest is materialized before execution. Source jobs take precedence. Exclusive claims avoid duplicate writes. Completion is determined by verified output receipts, never by target performance. A failed job preserves its traceback and checkpoint; clear only its explicit failed marker after fixing the actual error, then resume the documented job. Never relabel failed/missing jobs complete.

Individual shared APIs are available for recovery:

~~~sh
python -m hybrid_tsad.lag_masked source --seed 2025 --arm base --stage warm
python -m hybrid_tsad.lag_masked source --seed 2025 --arm full
python -m hybrid_tsad.lag_masked adapt --seed 2025 --arm full --mode U --task PSM
python -m hybrid_tsad.lag_masked score --seed 2025 --arm full --stage U --task PSM
python -m hybrid_tsad.lag_masked mechanism --seed 2025 --arm full --stage Z
~~~

Source checkpoint state includes model, optimizer and step; target checkpoints likewise. Random training masks/dropout seeds are deterministic functions of seed, step, domain and microbatch; fixed plans are hashed. A continuation loads saved Adam moments and actual step rather than starting a fresh partial trajectory. Formal U/S initialization always uses fresh Adam at Z, as required.

Large intermediates are not cached. Full-network representations are recomputed with gradients. Only necessary weights, normal/source schedules, final scalar score banks, curves and mechanism variable-level evidence are persisted. Current input bindings remain in the previously authorized asset locations.

## Sealed-bank metrics and tables

~~~sh
python -m hybrid_tsad.lag_masked collect
python scripts/build_lag_masked.py --root docs/experiments/lag_masked
~~~

collect reads labels only after score-bank receipts exist and scores are hashed. It reuses the existing independent AP/ROC witness and fixed VUS implementation. Training/scheduling modules do not import labels. Public and isolated QUERY panel endpoints and denominator checks are explicit. Compatible external results have identical endpoint and positive-count assertions;4c bank SHA and numeric input SHA are verified before metric reuse. No mismatched-axis metric is copied without qualification.

The lightweight builder needs only the published full-precision CSVs, pandas, tabulate, Jinja2 and matplotlib. It creates Markdown/LaTeX tables with seed statistics only when available. SMD macro cells areNA until all28 relevant devices are present (10 in the qualified-F cohort). Partial progress remains in the scope table.

## Required mechanism scope

All source main versions and first-seed structural controls use the original and resampled full192-point banks. First-seed base/full additionally compare PSM/SWaT U, sharedS, eventF, normal support and scratchF. Source-only mapping interventions do not become separate training candidates. Adaptation mechanism checks are deliberately limited to the two development domains, avoiding an ablation-by-every-target Cartesian product.

Generator receiver identity is used solely for labeled local diagnostic columns. The system always averages all variables. The original eight-point0.35sigma edit is unchanged. Earlier publication time120 isNA underW192; existing shorter-window results remain archived.

## Scientific and runtime status

Use execution_scope.csv, status.json, source_models.csv, adapted_models.csv and identities.csv as actual progress evidence. Planned jobs are not results. Per-job elapsed time includes its selection and checkpoint/score overhead; the sum of completed jobs is not total four-GPU wall time. Launch/check/debug time is recorded separately when available. No old24-hour cap is applied.

A completely cold reproduction from external raw data has not been rerun for this new package. Runtime checks and training use the retained lawful canonical arrays and source readers; data acquisition and all historical preprocessing audits are not repeated.

W192 support qualification: see [SUPPORT_W192.md](SUPPORT_W192.md). Normal-copy sampling is adjusted within the SAME512 labeled points so the entire reconstructed192-point window is normal. Ranking event/negative endpoints and weights are preserved. Numeric history availability alone is not a normal label.

Scheduling receipt (2026-12-05): a bounded claim deferral interleaved the first base S and PSM U while other workers continued structural Z. It deferred201 not-yet-claimed Z/control jobs for30.6 seconds, then removed every temporary claim. No weights, masks, indices, loss or checkpoint policy changed; no target metric was consulted. The fixed dependency DAG remains mandatory.

The subsequent priority reload preserved the identical job-ID-to-definition mapping (2109 entries). An all-worker idle wait timed out after604.75 seconds because a long SWaT score was still active; it removed all temporary claims and did not interrupt that score. Three workers were then stopped individually only when idle and restarted with the revised priority. This maintenance waiting is overhead, excluded from completed-job compute totals; those totals must not be described as complete allocated process time. All three seed-specific adaptation replay plans were materialized before subsequent concurrent use. Atomic schedule publication prevents a cold worker from reading a partially written ZIP; it does not change any existing plan.

Cost reporting separates completed-job seconds from each worker-slot elapsed envelope (including idle/reload gaps). The envelope is a conservative reservation measure, not exact process billing. CPU collection wall time is appended separately; main-process CPU time does not include metric subprocesses or calls before instrumentation. Mechanism compact tables first average the declared lag/noise strata within each model seed; their dispersion is across model seeds only. Every original stratum remains in the full CSV, and platform versus response records are explicitly distinguished.

code_lineage.json separates broad package fingerprints from unchanged model computations: model/vendor AST matches the original implementation, and the target engine matches the contract committed before any adaptation. Broad hashes are retained as executed rather than overwritten. footprint_W192.csv checks all30 U/QUERY raw footprints are disjoint and public windows are numerically available; source-normal labels are not inferred from earlier numeric context. Standalone source-mean calibration and the two fixed mechanism interventions are in auxiliary_compute.csv; do not count them as additional source training. Early check/profiler launch overhead was not fully metered and is not silently represented by completed-job totals.

Read-only mechanism controls can be rebuilt with the following Python calls (same selected source weights and fixed banks):

~~~python
from hybrid_tsad.lag_masked.mechanism import run
from hybrid_tsad.lag_masked.queue import source_mean
run(2025, "full", intervention={"alpha_override": source_mean(2025)})
run(2025, "full", intervention={"break_kv": True})
~~~

The structural paper table uses seed2025 for every row, including its base/full references, matching the first-seed trained ablations. The main public and adaptation tables summarize only complete device cohorts per seed; their explicitly paired CSVs avoid comparing different available seed sets during execution.

F initialization-control correction: source-initialized F calibrated MAD on Source.panel(FIT,128/domain), while the first two random-initialization F runs used64/domain. Both used legal source FIT, but their finite calibration panels were not identical. Random F is now fixed to the SAME128/domain panel (248 actual windows:120 TEP+128 HAI), chosen to match the already frozen source-initialization rule, not target performance. The two panel64 endpoints, banks and mechanisms are retained under the private archive with relocation metadata and separate public archived metrics. Their formal counterparts are retrained240 steps; old weights are not relabeled by rescoring. Other objectives, source scales, weights, preprocessing and modes are unchanged.

Metadata clarification: the raw engine receipt key target_labels_read was misnamed; it was intended to mean QUERY labels. F explicitly uses event/normal support, and N uses known-normal FIT. Original receipts are retained. The published adaptation ledger preserves that raw bit as legacy_target_labels_read_field and separately states QUERY exclusion, normal-target permission, and event-support usage. This reporting correction changes no objective, weight or score. Fixed F qualification metadata may be inspected by the common input binding; it does not alter U indices, losses or weights.


Optional CPU finalization is part of this fixed run, not another experiment:

~~~sh
python -m hybrid_tsad.lag_masked.finalize --builder scripts/build_lag_masked.py
~~~

It waits for all declared outputs and all four worker-completion markers, serializes sealed-bank collection with filelock, and builds CSV/Markdown/LaTeX/plots. It never launches training or selects another candidate. delivery_ready.json means computed artifacts exist; it expressly does not judge method validity. An expired watch interval cancels no GPU job. The current author workspace uses a copied builder at tmp/lag_masked_build.py.

Role-level W192 check: the canonical input preparation delegates to local_evidence_target.roles, which already asserts every U endpoint minus611 is at or after its U-role start, and the endpoint is before its role stop. Therefore each complete192-point U reconstruction target is a subset of an already authorized612-point U footprint, not new supervision outside U-FIT. The retained common QUERY starts also came from those larger-footprint bindings. The numerical/disjointness CSV complements this role argument. F normal labels are different: only the annotated512 block is certified normal, so its full192 reconstruction targets require the separate support resampling already documented.

CSV schema correction: a valid opaque bank SHA beginning with80e triggered a native crash during automatic numeric type inference in this environment. Both default and Python CSV engines reached that inference path; stdlib strict CSV parsing validated the file. Reporting now declares identity/hash columns as strings, preserving leading zeros. The affected bank SHA was verified and AP/ROC recomputed from its sealed raw scores with zero error. No score, weight, environment or metric definition changed; parser_schema_check.json records this witness. The CPU finalizer reloads the current reporting module at completion so later reporting repairs do not require restarting GPU workers.

Clean-directory replay after the explicit identity-string reader change is in csv_rebuild_check.json:42 Markdown/LaTeX files rebuilt from the public CSVs match byte-for-byte. No weights, raw arrays or score forward passes are involved in that check. The current incomplete snapshot must not be mistaken for the completed fixed matrix.

The December6 collector exports endpoint_progress.csv grouped by seed/arm/job/mode (the planned counts sum to2109). remaining_projection.json uses matched observed job medians, with documented N/U and scoring fallbacks; it is not a stopping rule or confidence interval. status.json includes an observation epoch. The reporting change has no model/forward/optimizer effect; no GPU worker reload is needed. Finalization reloads the reporting module before collecting all sealed banks. N contrasts remain permission-separated and cannot choose U parameters or identify anomaly contamination by themselves.

## Completed evidence freeze: 7 December 2026

All2109 registered outputs are complete and four worker-done receipts exist; no failed or pending tasks remain. Raw delivery completion is2026-12-07 00:32 Asia/Shanghai. completion_check.json reconciles the existing curves, parent bindings,762 endpoints,1296 sealed banks and2016 metric rows without redoing model/score audits. New read-only exports normal_diagnostic_entity.csv (720 FIT/SELECT rows from existing diagnostics) and smd_device_seed_mean.csv/smd_gain_distribution.csv preserve the actual device and training-seed axes. The N diagnostic uses the fixed first mask pair; its normalized MSE is not the deployed five-pair score or a false-positive rate.

Cost coverage:2105 main worker timing records cover2109 completed outputs; four selected-check outputs were produced before their queue claims and have no timing marker. Do not invent durations or rerun them just to fill accounting. Seven archived implementation-correction timing records remain charged, not counted as formal model endpoints. Completed jobs total124.575641 process-hours, plus104.224 known auxiliary seconds; worker-slot envelopes total126.285376 hours and are not exact billing. Early unmetered checks/launches remain disclosed in cost_coverage.json.

The result-to-claim trace records a fresh same-family review with provisional assurance, not an independent integrity audit. Canonical raw-CSV numeric matching failed closed at comma boundaries; exact csv.DictReader cells and source SHA were retained in a JSON companion, on which all24 evidence cells verified. This changed no metrics. User's fixed-scope boundary overrides any skill auto-supplement/pivot action: this completed package launches no further experiments.

The final modified reporting entry was rebuilt once in a clean CSV-only directory:52 Markdown/LaTeX artifacts match byte-for-byte (final_rebuild_check.json), and device-mean macro differences match the existing seed-macro differences. This checks the new publication layer, not a repeat model audit. Final adaptation_pairs.png and smd_public_query.png were visually inspected; the AP-only figure does not suppress the four-metric tables.

Text checksum portability: Git normalizes these tracked text files to LF, while the Windows publication host may hold CRLF. final_evidence_freeze.json, final_rebuild_check.json and the review trace retain original raw-byte checksums and provide additional normalized-LF checksums. Use the LF versions to verify a Linux/git checkout. CSV cells are unchanged; binary model and score-bank SHA values are never newline-normalized. The clean-build byte equality is a same-host test, not a cross-OS byte guarantee.
