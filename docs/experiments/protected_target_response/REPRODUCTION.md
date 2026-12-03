# Reproduce the target-permission comparison

## Tables and figures

From the repository root run the following on the committed summary files.

```bash
python scripts/build_target_response.py
python scripts/build_target_response_diagnostics.py
```

[Public Z](public.csv) is copied in value from the predecessor. [Target results](target.csv), [seed- and device-level paired changes](paired_entity.csv), [SMD dispersion](smd_spread.csv) and [mechanism results](mechanism_summary.csv) are built from full-precision rows. Each SMD mean first gives equal weight to the devices for a given seed. SD is the sample standard deviation across the three matched seeds. The ten eligible devices have an explicit panel including their own Z, U and N. The other eighteen retain the established unavailable F status. Joint mechanism panels preserve the original generator draws, equal weighting over six lag/noise cells for delay and weak change, and the original early/late platform endpoints. Source Z in these panels denotes the shared source weights. Random-parent controls have their own initial and adapted probe rows in the detail file. The source public and controlled targets have prior development exposure.

## Running from weights

Use the same private author workspace, environment and archived assets as the [preceding run](../normal_evidence/REPRODUCTION.md). The new jobs require protected source/random parents, the preceding calibration-only receipts, their source calibration bank, the original TEP/HAI and target numeric data, and the sealed normal/support/mixed plans. Per-device normal training and diagnostic inputs are obtained from the same verified target normal arrays and scaler. On SMD, FIT uses the original first 60% of the normal record, SELECT the next 20%, with each 72-point footprint internal to its own role. Control coefficients start at zero independently, never at an older adapted endpoint. No source or public Z model was retrained. A full cold start from raw public data was not repeated.

```bash
mod=hybrid_tsad.native_fraction
python -m "$mod.target_response_check"
for j in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$j python -m "$mod.target_response_run" "$j" 4 & done
wait
python -m "$mod.target_response_collect"
python -m "$mod.target_response_probe"
python -m "$mod.target_response_coverage"
for j in 0 1; do CUDA_VISIBLE_DEVICES=$j python -m "$mod.target_response_context" "$j" 2 & done
wait
python -m "$mod.target_response_artifacts"
```

Only conditional UPDATE permissions change. At zero, scores on real normal source arrays agree exactly with the archived scoring function. Cached energy, score and gradient checks use the same full conditioned mean and source precision as the independent window computation. The direct and expanded robust gradients are tested on real TEP and HAI windows across all three source seeds. The cached quadratic includes sender-centering changes as well as gain changes. [Source numerical checks](checks.csv) · [Adapted reference-shift checks](reference_check.csv)

New U, ordinary replay, N, event F, normal-support and random F score banks and endpoint parameters are stored under the author workspace's `results/protected_target_response/banks/<task>/<seed>_<initialization>`. The receipt's target coordinates together with its parent hash specify the endpoint. AP/ROC-AUC are independently double-checked. VUS uses the pinned archived implementation. Private intermediate arrays and traces are not necessary to rebuild the paper tables. [Bank, plan, parent and trace identities](asset_identity.csv) · [Endpoint metrics](entity.csv)

The timers in [cost.csv](cost.csv) total 0.4162 A40 process-hours for target job preparation, adaptation, trajectory reconstruction and QUERY scoring. The work used four A40s. This timed subtotal excludes the separate source checks, controlled scoring, context analysis, normal-response attribution and CPU statistics. It is not an all-in accelerator bill.

## Influence weights and temporal diagnostics

The older run archived terminal coordinates and sampled gradient summaries. Its complete 2,000-step robust trajectory was reconstructed for attribution only. All archived endpoint coordinates were verified. At the 21 logged steps per device/seed, reconstructed mean weights differed by at most 6.0e−8 and weighted target-gradient norms by at most 2.9e−6. New official endpoints always come from new training. Each private exposure trace records step, scheduled absolute endpoint, pre-update coordinates, loss, influence and all per-window gradient coordinates. Cosine directions compare each loss gradient with the unweighted target gradient mean and the actual pre/post-Adam descent step. Direction statistics for a zero vector use the cosine implementation's zero convention. Magnitudes describe contributions to the target loss; Adam steps also depend on replay, regularization and prior moments. [Reconstruction](legacy_replay_checks.csv) · [Strata by seed and device](influence.csv)

The footprint classification uses the original task's test-record coordinate system and verified label arrays on the label side. The four disjoint classes are current-block event, history-only event, complete footprint event-free, and unknown. No receiver failure label is inferred. The main descriptive threshold is influence at most 0.5. Totals count repeated U-FIT exposures. A row with zero exposures has an undefined conditional mean. [Gradient strata](gradient_strata.csv) · [Paired detection effects by device](device_objective_effects.csv)

AIT201 is the verified retained SWaT column 3. All other tasks use their fixed first column for this limited trajectory diagnostic. The level-range check uses every distinct planned U endpoint and regularly spaced QUERY endpoints. Conditional predictability diagnostics use chronological halves of U and at most 512 disjoint footprints per half. Raw peer means and short trends use only the preceding history; the own-history covariates retain centered shape and variation. The same ridge penalty (0.01 after scaling covariates on the first half) is used for each diagnostic readout. The early-U block response supplies numerical regression targets and has mixed permissions. These regressions do not enter any learner, score bank or model selection.

Within QUERY, align to the largest absolute change between adjacent 64-point average levels on a fixed eight-step grid, requiring an event-clear interval from 144 points before to 143 after. This is descriptive selection using sealed labels. Inspect every endpoint from −64 through +64 around this change, alongside the systematic whole-QUERY grid. [Coverage of the entire scheduled U plan](fit_coverage.csv) · [Predictions and context distances](context_by_task.csv.gz) · [Eight-endpoint summaries of the continuous trajectories](transition_curves.csv.gz). The nearest-context metric compares feature distance to the early training anchors with the held-U 95th percentile. It describes coverage of those sampled covariates. It is not a target selection threshold. An event-clear footprint and a recorded pump or actuator value do not establish a verified commanded change.
