# Reproduction, identities and costs

## Rebuild the paper tables

From the repository root run:

```bash
python scripts/build_normal_evidence.py
```

The build reads the published entity metrics, existing public baseline table, archived F eligibility, controlled records' system AUC summaries and actual scheduled gradient measurements. It emits full-precision CSV, Markdown, LaTeX and the two-panel figure. Per-machine differences are in [paired_entity.csv](paired_entity.csv). First average machines within a seed, then report the mean and sample SD over the three matched seeds. Single-run external comparisons have missing SD. SMD's 18 ineligible F entries are unavailable and excluded from all paired F denominators.

## Sealed public and QUERY scores

The source parents and permissions are those of the [protected model at 0ec2d23](../trajectory_recovery/REPRODUCTION.md). FP64 attribution banks contain the posterior total energy, joint NLL and local ratio under the same weights. The exact posterior identity and sum of receiver contributions are checked in every forward. Floating-point order matters for nearly tied local ratios. Keep the archived public FP32 result as the official historical comparison. Its SWaT AP is 0.15805; the FP64 intervention gives 0.15793. The normal likelihood has the same mathematical definition in both paths.

The public Z rows reuse the byte-identical archived normal-NLL scores. QUERY Z reuses 2,514,435 compatible public seed-endpoints and evaluates the additional 7,956 endpoints under their legal footprints. [Canonical Z receipt](z_reuse.json) · [FP32/FP64 check](z_precision_check.csv). The archive's previous U/F scores are never used as new target endpoints. The private per-bank receipt records the immutable input, parent digest, SHA-256 of the scores and target parameters. [Published metrics and bank identities](published_entity.csv) · [New endpoint parameters](endpoints.csv)

The archived learner environment needs the authorized datasets, preprocessing manifests, archived protected and random parent states, lawful U/F plans, source normal groups and the pinned VUS evaluator. These large and access-controlled assets reside on the author host. The following commands were exercised there with the project package on PYTHONPATH and the author workspace as working directory. Each GPU shard accepts its zero-based index and shard count. On a single visible GPU replace each shard loop with arguments 0 1. Run the two GPU stages separately; the normal-evidence learner checks its parent and consumes the completed decomposition for Z identity.

```bash
mod=hybrid_tsad.native_fraction
python -m "$mod.evidence_parts" probe
for j in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$j python -m "$mod.evidence_parts" "$j" 4 & done
wait
python -m "$mod.evidence_panels"
for j in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$j python -m "$mod.normal_evidence" "$j" 4 & done
wait
for j in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$j python -m "$mod.normal_evidence_z" "$j" 4 & done
wait
python -m "$mod.normal_evidence_collect"
python -m "$mod.normal_evidence_verify"
python -m "$mod.evidence_snapshots"
python -m "$mod.evidence_report"
```

The label-side evaluator independently verifies AP and ROC-AUC against the existing second implementation and reruns the pinned VUS implementation. VUS has no independent second implementation here. The post-hoc panel module reads QUERY labels only for descriptive strata after fixing the sampling grid. The learner imports no target labels. Direct versus cached normal likelihood and robust-gradient discrepancies on real source windows are below (4	imes10^{-7}) and (3	imes10^{-8}), respectively. [Numerical verification](numeric_checks.csv) · [Posterior decomposition](decomposition_checks.csv)

## Sensor and source provenance

The SWaT 31-channel preprocessing mapping, scaler order and raw matrix digest were checked against the actual preprocessing script and loader. AIT201 is original column 5 and retained column 3, both zero-based. Its raw-unit conversion is 4.78711 per model unit; the official density is in the original model preprocessing coordinates. Private systematic snapshots include signed eight-point residuals, full inherited (8	imes8) precisions, both mode multipliers and energies, both posteriors and receiver contributions. Raw-unit residual and precision transformations preserve quadratic energy. Only summary statistics and snapshot identities are committed. [Channel mapping](swat_units.csv) · [Private asset hashes](snapshot_identity.csv)

Source diagnostics cover both normal source groups. HAI uses 1,024 nonoverlapping normal SELECT footprints that are also disjoint from the 64 specific windows used to select the source noise checkpoint. These records are independent of source FIT; they are not a separately collected external dataset. The five 500-point TEP SELECT runs have no eligible 72-point interval disjoint from all checkpoint-selection windows. Their 30 nonoverlapping diagnostic windows therefore carry the explicit SELECT-overlap label. SWaT diagnostic SELECT uses 1,024 nonoverlapping windows. U-FIT uses 4,096 evenly spaced distinct planned endpoints without reading their labels. For QUERY an outcome-independent grid of 8,192 endpoints yields 7,027 endpoint-normal, 7,024 block-normal, 6,989 footprint-normal and 1,165 event-labeled endpoints. These three normal sets are nested. Full-panel score distributions also report the denominators for every endpoint. Only source FIT supplies the robust transition and ranking scale.

## Resource use

[Per-job timers](cost.csv) sum to 0.14959 A40 process-hours for preparing target features, adapting and scoring the new endpoints; 0.05849 of this was preparation and updates, and 0.09110 the remaining scoring and output. These totals include the three fresh random parents' eligible tasks, and exclude source pretraining, since all parents were reused. For the fixed-weight public/QUERY comparison the four worker elapsed intervals from launch to final receipt were 105, 96, 57 and 86 seconds, about 0.096 process-hours including the mechanism bank on worker 0. Benchmark workers overlapped in wall time. The four canonical-Z reuse and label-evaluation workers occupied about 35 process-seconds combined, including CPU work. Auxiliary sensor-panel, snapshot, check and CPU reporting tasks were executed separately; their GPU-kernel time was not individually instrumented. An initial TEP footprint-disjoint diagnostic attempt stopped on an empty valid set and was rerun with explicit overlap reporting. These figures do not imply that the component timings are an exact all-inclusive accelerator bill.

## Interpretation

The prior receiver reference remains available, including its three-seed SMD advantage over its own same-precision, self-only prediction on all four metrics. The present NLL comparison isolates a system readout on protected weights. The controlled no-peer contrast identifies a contribution of peers to delay detection under the new readout; this work does not isolate a new real-data peer effect, a new FRFT effect, or a causal identification of a physical SWaT fault.
