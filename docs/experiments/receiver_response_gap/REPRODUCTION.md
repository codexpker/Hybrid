# Reproducing the source-supported response study

## Published inputs and table reconstruction

From the repository root run `python scripts/build_response_gap.py` with Python, NumPy, pandas, matplotlib, Jinja2 and tabulate. The gap figure alone can be built with `--gap-only`. The table builder checks three seeds, the original panel limits and positive counts, exposure budgets and eligibility before pairing methods. SMD public and mixed metrics are means over 28 entity results within a seed. F and its Z/U comparisons average the previously eligible ten; the other eighteen have no F result. Uncertainty in the paper tables is the sample SD over the three matched network seeds. [Absolute tables](TABLES.md) · [Machine-level comparisons](paired_entities.csv)

## Archived conditional receiver and attribution

Restore the three selected source parents from each required [predictive-increment arm](../receiver_increment/REPRODUCTION.md). Keep the author's existing processed inputs, source arrays, bank receipts, label-side evaluation implementation and fixed target exposure plans in the bound research workspace. The source weights, raw observations and time-level score banks require access to that workspace. Git contains code, identities and metric rows. Post-hoc CSVs contain aggregate event/interval or variable summaries, without raw industrial sensor observations.

Set `HYBRID_SRC` to the checked-out `src` directory and run the shell entry point from the bound data root. Phases can be run independently. For example:

```bash
export HYBRID_SRC=/path/to/checkout/src
bash /path/to/checkout/scripts/run_response_gap.sh attribution
bash /path/to/checkout/scripts/run_response_gap.sh fit
bash /path/to/checkout/scripts/run_response_gap.sh evaluate
bash /path/to/checkout/scripts/run_response_gap.sh diagnostics
```

The first phase recomputes the cross and response-quadratic terms directly. Those terms were checked against the full energy difference. The exact archived scalars are used for both endpoint rankings. Float32 direct matrix multiplication and the archived cached quadratic can differ slightly at individual samples. During the initial attribution run an overly strict elementwise tolerance failed; the corrected implementation checks the relative discrepancy distribution and uses the sealed scores for ranking. Earlier rows were reconciled to this same procedure. For each contiguous interval, completeness is checked against labels immediately outside the public panel. Boundary-clipped periods are preserved and explicitly marked. Thresholds on archived ranks used for retrospective descriptions do not change any detector.

## Fitting, bank checks and evaluation

`response_envelope.py` samples complete windows from the specified source quarters. It stores the selected parent identity, empirical radius, fitted physical dispersion, diagnostic normal SELECT NLL and elapsed time for each parent. The matched unconstrained arm uses an inactive numerical radius and identical fitting permissions. For random F, initialization and fitted normal values belong to that random parent alone. All 32 normal statistical samples per window are shared across coordinate-model comparisons by a fixed independent stream.

Before target training the corrected implementation verifies that hidden receiver values leave the state's predicted mean, precision, order and routing unchanged, and that a uniform receiver historical shift does not redefine its level. Direct and cached Gaussian, robust and deployment-score gradients are compared at zero and nonzero update vectors. Full training of the neural backbones is inherited. The new source stages, all target updates, fresh scores, their independent AP/ROC checks and fixed- and new-record probes were executed. VUS uses the archived implementation. Cold reconstruction of the provider datasets was outside this run.

The archived streaming diagnostics cover 90 parent–task combinations. The evaluator compared 396 score banks with their registered model and input identities. It independently recomputed AP and ROC-AUC with maximum discrepancy 3.33e−16. Checks at 522 fitted task/mode/seed combinations (three fixed QUERY locations apiece) found maximum normalized bank-score and direct-versus-cached gradient differences of 1.92e−6 and 6.54e−6. The isolated table/figure build reproduced 21 outputs byte for byte. [Clean rebuild](rebuild.json)

Closed-form source fitting took a summed 46.58 seconds on project parents plus 8.62 seconds on the three random F parents. The 396 target jobs used 987.25 summed process-seconds for preparation and updating and 999.26 for subsequent scoring, diagnostics and output. Together these source and target phases took 0.567 A40 process-hours. The two controlled-bank timers were 33.96 and 20.65 seconds including waits. The CPU evaluator ran concurrently for 606.83 seconds including waits. Adding it to accelerator time would double-count wall time. Attribution, startup, retries and ancillary checks were not all separately timed; the source-and-target subtotal is not a measurement of the entire work package. [Random-parent source fits](random_source_fits.json)

The four GPU workers share the same method and differ only in task scheduling. The CPU metric evaluator may follow the jobs or process the sealed receipts afterward. Output directories are separate from every previous version. Feature extraction is streamed; only original-author assets and necessary summary files are retained. [Source receipts](sources.json) · [Fresh target banks](banks.csv) · [Update budgets](updates.csv) · [Deployment gradient checks](endpoint_checks.csv) · [Measured times](cost.json)
