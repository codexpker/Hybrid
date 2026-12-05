# Frozen implementation and execution plan — 2026-12-05

This is one new complete candidate, not an upgrade in identity of the archived covariance/readability/R/G/C880 models. It is not yet validated for detection.

## Fixed workload before queuing

Sources:
- three seeds2025/2026/2027: base warm4000, matched base extension4000 and full candidate4000;
- seed2025 only: alpha0, alpha1, self-variable and zero-lag extensions4000;
- total13 source-phase jobs,52,000 updates. Every extension starts from its own seed's same base-warm normal SELECT selected point, even if that point is0.

Main base/full models at three seeds:
- Z:30 targets each; no target training.
- U:180 endpoints,2000 updates each.
- S:6 shared source-only endpoints,2000 updates each.
- N and matched scratch-N:180 each,2000 updates each; separate known-normal permission.
- F, normal support and scratch-F:72 each,240 updates each. Twelve qualified tasks per seed/model, includingPSM/SWaT and the original SMD10. Remaining18 SMD tasks retainNA.
- structural source arms: public/QUERY Z only, first seed; no Cartesian product of ablation U/F.
- two same-weight read interventions:30 targets each, seed2025, after source-selected alpha mean is fixed.

The first development package is seed2025, with source jobs for mandatory repetitions allowed to run independently. All source jobs take precedence over inference; four workers then consume the dependency DAG. The manifest contains readiness dependencies, declared endpoint outputs and exclusive claims. No AP/AUC gate exists in this queue.

## Throughput and time estimate

Measured on an actual A40 with real TEP52/HAI79 input batches, float32, micro4:
- base full training microbatch:0.0191/0.0208seconds;
- candidate:0.0297/0.0290seconds;
- base five-pair scoring:0.00505/0.00479seconds per window at micro4;
- candidate:0.00875/0.00888seconds per window at micro4.

A source update uses four microbatches per domain: approximately0.159seconds base or0.235seconds candidate before SELECT, persistence and launch overhead. The thirteen source phases are approximately2.9 process-hours plus selection and I/O; not a resource limit.

At these rates, main adaptation is about24–40process-hours, F-family about8–15process-hours including differentiable five-pair ranking, and all inference/control extraction approximately20–45process-hours at the conservative micro4 rate. Larger safe inference batches will be measured rather than assumed to give linear acceleration. The full fixed package is therefore provisionally55–105 A40 process-hours, about14–27 four-card hours plus CPU VUS and scheduling overhead. This estimate includes source training, adaptation and feature/score extraction; actual wall/process time is recorded per job. It is not a completion claim and will be revised only from observed throughput, not target metrics.

## Data, plans and selection

Use existing source normal records with complete192-point footprints. No concatenation across records or roles. Each source step samples16 windows per domain; plans are materialized, hashed and shared across extension arms. Normal SELECT uses a frozen stratified panel spanning every record, both source domains equally weighted, fixed paired masks, every200updates including0. Select lowest exact combined normal objective; earliest tie. No warmup or scheduler is introduced in this source protocol.

Target U uses the pre-existing2000×16 exposure plans, preserving their original absolute endpoints. Replay plans use8 windows/domain/step and are identical between corresponding U/S/F/N within each seed. S removes only the target coefficient1 term. Final2000 is evaluated. F240 uses the established normal/event/negative plans and event weighting. No QUERY label is imported by the model, training, qualification or scheduling modules.

All30 stored numeric arrays and plan hashes are checked. The first eligible stored endpoints are at least611 points after numeric origin, so192-point physical availability does not trim the existing public/QUERY axes. Original role boundaries and support labels are inherited, not expanded by numeric availability. SMD QUERY tails not present on the public common axis are independently scored. An explicit qualification manifest lists the original12 eligible tasks; no replacements.

Source/target global preprocessing is inherited, including any explicitly authorized target normal scaler statistics. Current-window instance normalization is off. N is distinct from source-Z/U and cannot be used to select their models.

## Upstream differences and engineering checks

The fixed upstream detector imports a nonexistent PatchDetectorAttentionConfig through an unused attention module. The numerical witness aliases that unused annotation solely to import the original common_channel contrast detector; no attention encoder is constructed. The packaged implementation imports only the actually used complete contrast encoder and retains its exact state keys and computations. With identical parameters/masks, original reconstruction and contrast loss agree exactly; total objective differs by1.20e-7 due floating arithmetic evaluation order.

Fixed five mask pairs replace upstream's unsealed random test repetitions. Scores are averaged per pair, not computed after averaging reconstructions; cosine is explicit rather than the upstream epsilon-normalized dot product. Endpoint-only publishing replaces overlapping-window sequence reconstruction. The no-RevIN common_channel architecture and native contrastive objective are otherwise retained. None of these project choices is an exact official-paper benchmark reproduction.

Input-isolation tests are view-specific: perturbing that view's hidden raw values leaves its predictions/alpha/weights unchanged. The complementary view may legitimately see those values, but cannot feed this view. Jointly permuting variables and their masks is the equivariance test. The regular fixed mask plan is indexed by input columns and its jointly permuted realization is used for that test.

Runtime records distinguish zero-initial Wo upstream-zero first gradients from later nonzero alpha/K/V gradients and actual parameter changes. Dynamic alpha remains trainable in full/self/lag0; fixed alpha controls use matched training. No OOB candidate or all-invisible candidate participates; all-invisible read is exactlyzero.

## Mechanisms and reporting

Keep existing full192-point generated records, strengths and identities. Their endpoint191 is valid for this model. Earlier endpoint120 of a192-point record has insufficient192-point footprint and isNA here; old72-point-model results stay archived and are not reassigned. Do not prepend fabricated history to call it the same bank.

All public comparisons re-slice compatible archived banks to exact endpoint intersections and report those axes. Four metrics use existing independent AP/ROC cross-check and fixed VUS code. SMD: device metrics first, equal device means; sampleSD across model seeds only when all three exist. Device dispersion is separate. No partial device set is reported asSMD28.

The masked generator and whole model remain differentiable. No frozen feature cache is used for trainable paths. No new score mixture, synthetic anomaly objective, robust reweighting, background density, teacher or externally pretrained model enters this candidate.

Self control detail: only self-variable candidates are permitted, and its alpha context uses that variable's own visible encoder state rather than the cross-variable mean. Thus peer information cannot return through order selection. Within a self read all candidates still use the same coordinate. The zero-lag control removes only explicit lag candidates; the original complete temporal Mixer is retained.

W192 support qualification: see [SUPPORT_W192.md](SUPPORT_W192.md). Normal-copy sampling is adjusted within the SAME512 labeled points so the entire reconstructed192-point window is normal. Ranking event/negative endpoints and weights are preserved. Numeric history availability alone is not a normal label.

Scheduling detail (before any target run): after source phases, give source mechanisms and frozen-Z/read controls priority, then first-seed U/S/F-family, matched repeated U/S/F-family, and finally the separately permissioned N/scratch-N diagnostics. All declared jobs remain mandatory; this order prioritizes the complete detector and its primary target learning, not an observed metric.

Constructor provenance: the upstream PatchContrastDetector constructs unused ordinary encoders before replacing them with the actual contrast encoder. The package constructs the actually used complete contrast encoder once. This avoids unused initialization work but changes the raw seeded constructor RNG stream relative to running that official wrapper unchanged. Same-state numerical equivalence is verified; an identical official seeded training trajectory is not claimed.

Observed scheduling update on December5: the explicit2109-job set and all outputs/dependencies remain identical. After source completion, paired PSM/SWaT U/S/F-family jobs of seed2025 are interleaved before remaining structural/repeated Z, followed by all SMD tasks, all matched repeats and N diagnostics. Three idle workers were reloaded only after finishing their current jobs; the long active SWaT structural score was preserved on its worker. This changes readiness order only and does not condition execution on any detection metric.

The two explicitly requested same-weight readout controls (source-SELECT mean alpha and broken K/V correspondence) also use the frozen mechanism records. They add two read-only diagnostic score jobs, no learned model, input permission or candidate. They are logged as auxiliary mechanism controls, outside the2109 main-job DAG, with their measured process time separately retained.
