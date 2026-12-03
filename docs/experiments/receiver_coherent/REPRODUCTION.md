# Reproducing the same-state receiver study

## Rebuild from published metrics

From the checkout root, run `python scripts/build_coherent_state.py` with Python, NumPy, pandas, tabulate and Jinja2. Input files include full-precision per-entity metrics, target update receipts, fixed controlled panels, per-receiver traces and the normal diagnostics in this directory. The public baselines and F eligibility manifest are read from their original archive locations. [Source-specific protocol](METHOD.md) · [Previous receiver](../receiver_response/RESULTS.md)

The script checks exact support eligibility, completed update counts, matching endpoint bounds and positive counts, paired seed identities and device denominators. It writes CSV, Markdown and LaTeX from the same inputs. AP differences are in raw units. SMD first averages inside each source seed over 28 devices for public and mixed evaluation, or over the same ten devices for F and every paired F-panel control. Sample SD is then taken over the three network seeds. The device concentration table averages paired differences over seeds within device before counting wins, computing the median and measuring the positive gain share of the largest devices.

## Recompute from banks

Under the bound research workspace, `results/receiver_coherent/banks/<task>/<run>/scores.npz` contains each new bank with its matching receipt. See [input, parent and score identities](banks.csv). The archived label-side implementation computes all four metrics and independently verifies AP and ROC-AUC. VUS uses the established implementation. After generating or restoring the banks, run the following in that workspace with this checkout's `src` on `PYTHONPATH`.

```bash
python -c 'from hybrid_tsad.native_fraction.operating_report import main; from hybrid_tsad.native_fraction.operating_state import COHERENT_OUT; main(False,COHERENT_OUT,576)'
```

The evaluator reuses existing per-bank metric files after checking their recorded score-bank identity. Regeneration in an empty metrics staging area uses the same evaluator. Network weights, provider data and per-time target scores require access to the author workspace. The Git archive contains result rows and their identities.

## Refit and evaluate with the bound data

The existing [receiver input instructions](../receiver_conditional/REPRODUCTION.md) describe the source and target roles, input preparation and environment. Use the archived TEP FaultFree and HAI 21.03 records, lawful target preprocessing, original endpoint indices and support/replay plans. Keep `results/native_fraction_v1/inputs` and dependencies of the original receiver loader available. The preceding three weights under `results/receiver_response/models` support the fixed-weight attribution. Old score archives remain independent. No extra source or target labels are required by the new learner.

```bash
export HYBRID_SRC=/path/to/checkout/src
bash /path/to/checkout/scripts/run_coherent_state.sh
```

The wrapper coordinates the six matched source variants over four devices. The actual execution also allowed evaluation workers to consume completed parents while other source runs continued. Only the full architecture enters target adaptation. The source weight, calibration, update vector, input and plan IDs in each receipt distinguish source and random initialization. The replay and robust arms have exactly the same target/source exposure and full update budget. F and U start independently at their respective parent. Eighteen SMD devices lack the previously required F support. They contribute to Z/U only.

## Measured costs and checks

The 18 source fits took a summed 1,967.47 process-seconds (0.547 A40 process-hours). The 576 target jobs took 1,629.14 seconds (0.453 process-hours), including 0.174 hours through preparation and target optimization and 0.278 hours thereafter for scoring, normal diagnostics and output. These jobs produced 360 mixed and 108 F-family updates. The selected full parents were steps 1,920, 1,600 and 1,920. The label-side evaluator's 981.02 seconds include concurrent waiting, and its largest independent AP/ROC discrepancy was 3.34e−16 or less. The separate disjoint normal diagnostic took 81.00 seconds. Separate trace times are in the manifests. Controlled-panel elapsed time includes waiting for checkpoints. Auxiliary execution lacked a single aggregate GPU meter, so adding all wall-clock timers would overstate total accelerator use. [Costs](cost.json) · [Full trajectory and checkpoint receipts](sources.json) · [Normal diagnostic timing](normal_receipt.json)

The three selected networks passed hidden-target, history-offset, null-fallback and normal-substitution checks. Hidden truth changed the recipient forecast and precision by zero. The largest reference change from a constant historical receiver shift was 2.99e−7, and the largest tested normal-substitution discrepancy was 8.95e−8. Direct and cached likelihood, score and gradient checks cover Gaussian and robust objectives. An additional 522 fitted-parent task/mode/seed checks visited the first, middle and last QUERY endpoints. The maximum normalized direct-versus-bank score discrepancy was 1.52e−6, and the maximum normalized direct-versus-cache gradient discrepancy was 7.30e−6. The isolated table rebuild produced 21 byte-identical files. [Weight checks](checks.json) · [Endpoint checks](endpoint_checks.csv) · [Clean rebuild](rebuild.json)

## Local calculation and diagnostics

All-view traces are generated by `coherent_trace.py` and postprocessed by `coherent_account.py`. Numeric NPZ files at `results/receiver_coherent/traces/{response_adaptive,coherent_full}` retain the full eight-component residual, mean, centered own- and peer-response vectors and physical precision matrix for **every channel**. Git includes the all-channel long-form summaries, matched substitutions, and the full-array manifests. Synthetic roles and affected-channel identities are attached on the evaluator side. Endpoint 191 measures a sustained platform; endpoint 120 retains the transition history. The delay and 0.35σ controls keep their original timing and intensity.

`platform_accounting.csv` measures signed changes along the observed edit and separates origin from the remaining state contribution. The per-channel files carry unaligned deltas and top-set IDs. `affected_topset.csv` reports admission rate, contribution conditional on admission and unconditional contributions from the affected and remaining receivers. Zero eligible hits yield an unavailable conditional mean. The clean-precision intervention holds the physical precision for each channel and record at its clean value. The sender-level substitution changes the numerator at fixed network weights, state and edge coefficients. The matched source retraining arms in Table 3 answer a separate comparison.

Source normal comparability windows exclude the complete footprints of the windows used by the normal SOURCE SELECT loss. All five 500-point TEP SELECT runs have zero remaining consecutive 72-point windows disjoint from the selection footprints. TEP is unavailable in this independent source diagnostic. HAI has 218,053 eligible overlapping starts in its 226,801-point SELECT record; the diagnostic retains 96 nonoverlapping windows. It tests disjoint windows within the same source record, not independent plants. The target normal SELECT panel is diagnostic only. Its scores have no guaranteed false-alarm interpretation. The archived [endpoint checks](endpoint_checks.csv) compare direct and cached deployment values and update gradients at three fixed QUERY locations per task with actual fitted target vectors and Z. No target labels are accessed in these checks. The eight-dimensional physical arrays can be regenerated or located using the [old](trace_response_adaptive.json) and [new](trace_coherent_full.json) manifests. Source/target model fitting, scoring and within-bank rank checks were executed with the existing bound data. A fresh download and retraining on an independently provisioned system were outside this execution. [Source receipts](sources.json) · [Timing and metric verification](cost.json) · [Per-receiver normal energies](normal_receivers.csv.gz)
