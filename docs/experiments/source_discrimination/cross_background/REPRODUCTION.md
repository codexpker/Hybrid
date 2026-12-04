# Reproducing the fixed cross-background development package

## Three levels and asset boundaries

1. Published full-precision CSV to Markdown/LaTeX and figures: run the two shared build scripts below. No weights or raw data are needed. A clean-directory rebuild is checked separately.
2. Scores to metrics: the sealed private banks use the original task panels and input identities. AP/ROC are independently checked; VUS uses the inherited pinned implementation (windows 0–100, 250 thresholds). Weight-based rescoring additionally needs the new selected/final checkpoints, legal normalized input arrays and existing bindings.
3. Training: additionally needs the lawful TEP/HAI source records and archived initial teacher/parent chain, original source_pool.pt and target plans. This round does not claim a complete cold start of that historical chain. Raw windows, checkpoints, score arrays, teacher matrices and third-party papers are not committed.

The old source pool SHA256 and new data/plan identities are in prepared.json. Qualified teacher footprints are216 points, inside a single normal record and role; the final72 observations are the classified input. FIT and SELECT retain the existing disjoint role assignments and historical development exposure. TEP/HAI FIT qualified counts are3823/4076; SELECT counts122/128. G and R reuse exactly the same qualifying original IDs. No target labels determine these masks.

## Executable API

Use the existing author environment (PyTorch2.12.0, CUDA13.0, torch-frft0.8.1, NumPy2.4.6, pandas2.3.3, SciPy1.15.3), the configured research working directory and repository src on PYTHONPATH. Four A40s were actually used; NVML still has a driver/library mismatch, which does not prevent CUDA computation.

~~~sh
python -m hybrid_tsad.native_fraction.source_discrimination cross-prepare
python -m hybrid_tsad.native_fraction.source_discrimination cross-check
CUDA_VISIBLE_DEVICES=0 python -m hybrid_tsad.native_fraction.source_discrimination cross-train R source
CUDA_VISIBLE_DEVICES=1 python -m hybrid_tsad.native_fraction.source_discrimination cross-train G source
# After BOTH source fits finish, queue workers0..3 concurrently on separate GPUs:
CUDA_VISIBLE_DEVICES=0 python -m hybrid_tsad.native_fraction.source_discrimination cross-queue 0
CUDA_VISIBLE_DEVICES=1 python -m hybrid_tsad.native_fraction.source_discrimination cross-queue 1
CUDA_VISIBLE_DEVICES=2 python -m hybrid_tsad.native_fraction.source_discrimination cross-queue 2
CUDA_VISIBLE_DEVICES=3 python -m hybrid_tsad.native_fraction.source_discrimination cross-queue 3
# After workers complete:
python -m hybrid_tsad.native_fraction.source_discrimination cross-verify
python -m hybrid_tsad.native_fraction.source_discrimination cross-collect
python -m hybrid_tsad.native_fraction.source_discrimination cross-posthoc
~~~

Queue0/1 run PSM/SWaT U respectively, with both R/G; queue2/3 run the separate shared S, mechanism panels and disjoint SMD scoring partitions. No SMD adaptation or F is invoked. The classifier is model-only cross_background.py, while orchestration extends the existing source_discrimination API. There is no new standalone experiment driver.

Models live under results/source_discrimination/cross_background/models/{R,G}/{source,S,U_PSM,U_SWAT}. Source Z loads source/selected.pt, not final.pt. Each continuation initial.pt is tensor-identical to its own source selected state, uses fresh AdamW and ends at step2000. Source R selects880 and G960. Source final and selected risk rows are explicitly labeled. manifest.csv retains each checkpoint identity and actual cost; weights remain private.

~~~sh
python scripts/build_source_discrimination.py
python scripts/plot_source_discrimination.py
~~~

New tables and figures go into this directory. Original tables/banks keep their identities. CSV values are 0–1 metrics; deltas are raw differences, with percentage points obtained only by multiplying by100. New runs have one training seed and no sample seed SD. SMD macro metrics average all28 per-machine metrics; device spread is labeled separately. Public and QUERY axes are not interchangeable. QUERY tails outside the public crop are computed on their own legal original endpoints, never zero-filled.

## Necessary execution checks and corrections

engineering.json records12,724 real parameters, all source-gradient groups, actual score updates, temporal gradients through the shared history/block maps and fractional encoder, separate H/Y input tests, and a new-logit/old-NLL rank correlation of−0.0382 on the fixed initial panel. No old scalar NLL is a detector input.

verification.json checks exact R/G source initialization, earliest SOURCE SELECT rule, identical source continuation plan, fresh continuation initialization, loss formulas, non-target S and actual parameter changes. Batched/B1 score maximum error is4.77e−7. There is no conditional predictor in the new model, so the old receiver-conditional hidden-truth test is not silently presented as applying to this detector; all of the completed Y is permitted in its discriminative score. H-only and Y-only temporal encoders remain strictly separated.

negative_audit.csv checks all2000 target batches/domain:32,000/32,000 rows have at least one valid negative. Nonoverlap means full72-point footprints, and exact duplicate raw windows at distinct endpoints are excluded by SHA256. Average directed negatives/batch are237.986 for PSM and239.609 for SWaT. Target time-only counterfactual updates change the real deployment logit; their detached diagnostic copies never overwrite formal training.

G's actual rounded input perturbations match support exactly; maximum total-energy relative error is1.83e−6 after float32 addition. This is not per-coordinate/per-variable energy or waveform matching. The common support remains teacher-informed, so R/G is not a pure causal-semantics intervention.

All60 score banks were sealed before label-side interpretation. entity.csv holds128 metric rows and independent AP/ROC discrepancy below1e−10. Posthoc distributions distinguish endpoint normal, current8 normal and complete72-footprint normal; system event labels do not identify faulty variables.

The author's pandas parser segfaulted while inferring types from already-written metric CSVs. A clean-process faulthandler localized this to CSV type inference, after all metric banks existed. Collection now uses standard-library CSV reading/writing to retain exact field strings, avoids CUDA forks, and succeeds from a clean process. No model, bank or metric was changed, and no training was repeated for this correction. The local table builder reads and rebuilds the same full-precision CSV successfully.

## Cost accounting

cost.json gives643.73 measured GPU-process seconds,0.178814 A40 process hours, including launch overhead inferred from log creation and completion receipts for source fits, four workers, the first check and verification. Worker time includes training, source validation, mechanism scoring, input loading and public/QUERY scoring. These are NOT added again from manifest.csv, which would double count. Source fitting itself took28.40/31.04 seconds; target U took75.33–82.20 seconds; S took56.16/59.05 seconds within their encompassing workers.

Raw-pool preparation and the first selected-source audit were not independently timed. CPU label metrics, posthoc analysis and repeated parser-failure investigation are separate and not represented as GPU training. Hence0.178814 is the measured scheduled GPU segment, not a fictitiously exact all-overhead total. The initial actual update benchmark was0.03057 seconds/step. Per-endpoint peak tensor allocation is in manifest.csv (at most0.95GB for training); the broader engineering check peaked at1.05GB. These are torch allocations, not NVML total process memory.

The fixed package is complete. SMD U/F, dual-domain F, coordinate controls, extra seeds and any new loss searches were not executed. Current results do not establish stable anomaly-detection or contamination-robustness claims.
