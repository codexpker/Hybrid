# Supplement execution and evidence access

This appendix belongs to the source-only P/C intervention. It does not replace the original [experiment access and reproduction](REPRODUCTION.md).

## Author execution

Reuse the unchanged author environment and the archived raw source pool, protected/peer initialization and role bindings. [Recorded versions](dose/environment.json). The NVML driver/library mismatch remains a reporting limitation; actual A40 CUDA forward/backward and optimization ran. No environment rebuild, new foundation weights, data download or target training was performed.

From the research root with src on PYTHONPATH:

~~~sh
python -m hybrid_tsad.native_fraction.source_discrimination dose-calibrate
python -m hybrid_tsad.native_fraction.source_discrimination dose-fit P
python -m hybrid_tsad.native_fraction.source_discrimination dose-fit C
python -m hybrid_tsad.native_fraction.source_discrimination dose-interventions P
python -m hybrid_tsad.native_fraction.source_discrimination dose-interventions C
~~~

Calibration is once-only and refuses to overwrite an existing calibration.json. Both fits likewise preserve completed receipts. Independent fits used separate available GPUs. Source-window and proxy caches are unchanged raw inputs; all trained features are recomputed.

For every STATE below, run both commands:

~~~sh
python -m hybrid_tsad.native_fraction.source_discrimination dose-source STATE
python -m hybrid_tsad.native_fraction.source_discrimination dose-mechanism STATE
~~~

STATE is initial, A_880, A_960, B_880, B_960, G_880, G_960, P_880, P_960, P_selected, C_880, C_960 or C_selected. A/B/G's archived selected endpoints are their actual step880, and final is step960. All weights are loaded under their original identity. P_selected is tensor-identical to P960, and C_selected to C880. Selected copies remain explicitly named in outputs; their additional diagnostic forward costs are included rather than hidden.

~~~sh
python -m hybrid_tsad.native_fraction.source_discrimination dose-collect
python scripts/build_source_discrimination.py
python scripts/plot_source_discrimination.py
~~~

Do NOT invoke the old queue/adapt commands for this supplement. No new U/F is part of it.

The pretraining contract records the original launch-code and calibration hashes. Later changes add source diagnostics, aggregation and table construction; the inherited model, original functions and P/C fit mathematics are not changed. [Unchanged inherited definitions and final module identity](dose/code_identity.json) · [Pretraining record](dose/pretraining_contract.json) · [Once-only calibration and all batch indices](dose/calibration.json) · [Function-group gradients](dose/calibration_gradients.csv)

## Checks actually performed

The archived source pool SHA remains unchanged. New P/C initial tensors exactly equal the declared working parent. P/C use the same 7,407 effective pair presentations as old B. Complete model/Adam snapshots before attempts 1,81,481,881 remain in the private author archive. Historical B Adam moments were not available and were not fabricated.

Independent CPU rank-sum AUC and pair summaries were recomputed from the new numerical score banks. The maximum discrepancy is below 1e-10, and selected/fixed checkpoint equality is checked by actual tensor comparison. The original 180 U receipts are still present and unchanged by these source-only functions. [Numerical check](dose/numerical_check.json) · [Checkpoint identities](dose/artifact_check.json) · [Fit manifests](dose/source_manifest.csv) · [Actual update traces](dose/training_trace.csv)

In two empty temporary directories, the published CSV inputs and build scripts reproduced all 59 current output files byte-for-byte, including 19 supplement table/figure outputs. The original 40 outputs remain unchanged. [Clean rebuild receipt](dose/rebuild_check.json)

The old input-isolation, initial forward-equivalence and graph checks are reused. There is no new architecture/input/score path requiring an expanded historical engineering matrix. The local conditional calculation is the existing analytic receiver conditional from the same joint mixture, distinct from the structural-innovation marginal and system score.

## Three access levels

1. Tables and figures rebuild from the published full-precision CSV. P/C source curves, all pair distributions, local and system strata, actual updates and costs are included. One training seed does not define sample training-seed SD; repeated source windows and generated records are not additional training seeds.
2. Rechecking score banks or recomputing from weights requires author-held bank/checkpoint files, original initialization chain, data and lawful preprocessing permissions. The published hashes locate the exact retained files; they do not make those files publicly accessible.
3. Repeating the fits needs the same normal source records and fixed source_pool.pt, role extraction and archive initialization. This round actually executes P/C and the listed checks; it does not execute a complete cold start of the historical working-parent training chain.

Private new artifacts live under results/source_discrimination/dose/. models/P and models/C hold initial/fixed/selected/final checkpoints and saved optimizer states. evaluation/STATE holds score-bank NPZ, source summaries, mechanism outputs and timing receipts. No raw records, weights or server credentials are committed. The source teacher and pool remain at their original parent path.

## Incremental cost

The new receipt stages total about 0.1828 A40 process-hours: once-only calibration, both new fits, saved-state counterfactuals and source/mechanism diagnostic forwards. CPU collection, transfer, plotting, compile/lint and miscellaneous process/import overhead are not fully separately timed, so this is a measured-stage subtotal. It excludes all old experiment cost and does not double-add overlapping worker lifetime. [Stage costs](dose/cost.csv)

This supplement terminates after its source evidence and decision. C880 is sealed with the individual-source risk caveat, not a claim of real target benefit. No new target scores, U/F, seeds or coordinate experiments are generated.
