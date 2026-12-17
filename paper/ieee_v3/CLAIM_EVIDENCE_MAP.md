# Claim and evidence map

Freeze [cd23ca2](https://github.com/codexpker/Hybrid/tree/cd23ca268f1bb430b8540cef08d6b6c2652ced30). File names below refer to the [local numerical snapshot](data/). [Source index](data/sources.csv) gives the repository path and LF-normalized input digest or derivation. The [registry](data/external_registry.csv) expands every source from the common repository root docs/experiments/lag_masked/ and records access, timing, entity, repetition, scores and available hashes. Missing checkpoint entries remain empty.

## Detector and experiments

| Claim and location | Comparison and observation | Permission and limits | Primary files |
|---|---|---|---|
| Overall position, V, II–IV and S1–S2 | DN-Read AP 0.49498 / 0.71859 / 0.49109 on PSM / SWaT / SMD. LEFT and PCA exceed it on PSM AP. TimeRadar exceeds it on SWaT AP. CATCH exceeds it on SMD ROC-AUC and VUS-ROC. DN-Read leads CATCH on SMD AP and VUS-PR. | Frozen source weights still use normal target scaling. Block methods observe a longer time range before release. Intersection drops 1,344 SWaT times only. | external.csv, external_registry.csv, axes.csv, main.csv |
| Reader contribution, VI, V and S3 | Time-G minus independently trained Own-G. AP gains 0.05743 / 0.00155 / 0.01585 / 0.01620 in the above order plus SKAB. | Common-mask parent family. Whole read path including its capacity. FrFT-G tests coordinates within this family. | arch_absolute.csv, chain.csv, generic_paired.csv |
| Access, Fig. 3 and VII | Open minus Time-G. Timing AUC 0.5506 to 0.6066. PSM and SKAB AP fall. | Identical weights. Sender observations available at release, receiver excluded. | chain.csv, parent_ap_intervals.csv, mechanism.csv |
| Function preservation and detection, III–VI | DN-Read minus DN-All. AP +0.01208 / +0.00130 / +0.00697 / −0.01402. Repeated directions for each of these four differences. | Same parent, open inputs and source loss. Fixed receiver and embedding guarantee only the own function under identical inputs and execution. | parent_parameters.csv, parent_preservation.csv, parent_lambdas.csv, primary.csv, by_seed.csv, chain.csv |
| Auxiliary input, VI and S3–S9 | DN-Read minus Clean-Read. AP +0.00343 / +0.00116 / −0.00286 / −0.00371. 18 of 28 SMD machines improve despite the negative mean. | Same targets and fixed dose. Source holdout recovery is strongest on the edited channel. | holdout.csv, by_file.csv, device_summary.csv, ap_intervals.csv |
| Event interpretation, Fig. 4 | Longest PSM query event, largest negative SMD query AP contribution and largest negative SKAB contribution for DN-Read versus Clean-Read. Displayed on the public axes. | Fixed cases. Own and joint residual ranks use a common diagnostic. The deployed score also changes the reduction and includes patch distance. | cases.csv, event_summary.csv, v3_traces.csv, extract_curves.py |
| Timing and weak shift, Fig. 5 and S10–S11 | DN-Read timing AUC 0.8500 local and 0.6231 system. Weak shift 0.5081 and 0.5020. DN-All has higher timing AUC. | Real-source weights. Only local diagnostics know the receiver. Resampling unit is the background. | mechanism.csv, mechanism_seed.csv, background_intervals.csv, noise.csv |
| Further learning, VIII and S12–S15 | PSM / SMD query AP U minus S −0.00666 / −0.00296. NREF minus U +0.00241 / +0.00081. | S controls source exposure. U sees mixed unlabelled windows. Only NREF uses target labels for replacement. The query overlaps public times. | target_main.csv, target_paired.csv, target_risk.csv, target_by_record.csv, target_coverage.csv, u_paired.csv |

Sample SD describes three training repetitions. Paired intervals condition on models and entities. Machine means precede the SMD summary. SKAB averages 34 eligible segments within 33 files, then across files. Effects use unrounded values. The older raw reader, Time-G parent and frozen DN-Read represent different predictors.

## Inheritance and nearest comparisons

The [archived reading matrix](https://github.com/codexpker/Hybrid/blob/cd23ca268f1bb430b8540cef08d6b6c2652ced30/docs/experiments/lag_masked/range_restoration/innovation_read/relation_evidence/MATRIX.md) describes an earlier independent-score experiment in its final row. The mapping for this paper follows.

| Literature and use in §II | Operation in this paper |
|---|---|
| MMA, masking, channel encoder, patch objective, shared head and score components | Keep the backbone and two deviations. Add a past reference and lagged nonself read, open the sender stream, then constrain updates to the reader. No dynamic filtering. |
| GDN, Autoformer, CoLDM, sensor dependence and shifts | Index each candidate jointly by sender and sample offset. Estimate support on visible prefix pairs separately from candidate availability. CoLDM comparison limited to reported priors. |
| CARMA §§3.2–4.1, Eqs. 6–11, correlation supervision. CLOSURE §§3.2–4, Eqs. 7–10, independent conditional evidence | Peer information changes one prediction. No extra relation label or independent score is required. |
| CATCH, LEFT, TimeRadar, DCFAD, representation choices | Extract in sample time before changing basis. Time coordinates in DN-Read. Fig. 1 contrasts contexts, Fig. 4 links rankings to events. DCFAD interpretation limited to the archived implementation and description. |
| NegCo and RiAD, calibration and augmentation under contamination. PLDA, difficult observations. DACAD, labeled source transfer | Retain the abstract-level scope where full text was unavailable. Normal-only sources support artificial perturbation and restoration. U tests ordinary reconstruction. Only NREF has target labels during sample replacement. |

These comparisons motivate the questions. Empirical support for restricting the update comes from the paired DN-All comparison.
