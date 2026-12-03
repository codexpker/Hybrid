# Reproducing the joint trajectory study

## Published results

From the repository root, run `python scripts/build_joint_trajectory.py` with NumPy, pandas, tabulate and Jinja2. This rebuilds CSV, Markdown and LaTeX from sealed [entity metrics](entity.csv), [mechanism metrics](probe.csv), and the archived receiver public table and eligibility list, and the external [time/permission manifest](../timeradar_history_paper/public_entity.csv). The builder checks time axes, positive counts, seed pairing and denominators. [Absolute tables](TABLES.md) · [Per-seed differences](paired_seeds.csv) · [All device pairs](paired_entities.csv) · [Device distribution](device_distribution.csv) · [SMD F eligibility](../receiver_response_gap/support_eligibility.csv)

An SMD result first averages eligible machines inside one matched network seed; the reported SD is the sample SD across 2025, 2026 and 2027. The 18 ineligible devices have NA F. Source, normal-prefix and target-normal training rights differ. The project detectors release the score only after the eight-point block arrives. The archived LEFT and CATCH current-window scores are retrospective; the public table preserves their historical common-axis interpretation. Blank seed dispersion denotes one archived result.

## Re-evaluating scores

Each private score bank has one finite scalar per authorized endpoint on the public or QUERY panel. Bank identities, task and parent are in [banks.csv](banks.csv); the per-entity table records first/last indices and positive counts. The independent label-side collector uses the existing rank cross-check and pinned VUS implementation. The four public metrics are AP, ROC-AUC, VUS-PR and VUS-ROC. Numerical reproduction from private scores requires access to the original datasets, evaluation labels and pinned author dependencies.

## Re-running source and target learning

Use the existing research data root with `PYTHONPATH=/path/to/checkout/src` and the project PyTorch/CUDA, torch-frft, NumPy, pandas, SciPy, scikit-learn and author metric environment. The loader verifies the preprocessed normal TEP FaultFree and HAI 21.03 arrays against the pre-existing source contract. Raw data acquisition and preparation follow the [parent reproduction record](../receiver_response_gap/REPRODUCTION.md). The original target numeric arrays, role identities, U windows and F support plans are expected under `results/native_fraction_v1/inputs/<task>`. Source records, input arrays, weights and endpoint score vectors remain in author storage. Git contains aggregate scientific outputs, IDs and runnable code. A hash alone does not grant access to those assets.

Run the following from that bound data root. Source fits and comparisons are resumable per completed identity. Use four shells or the following Bash loops.

~~~bash
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu python -m hybrid_tsad.native_fraction.joint_fit "$gpu" 4 &
done
wait
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu python -m hybrid_tsad.native_fraction.joint_eval "$gpu" 4 &
done
wait
python -m hybrid_tsad.native_fraction.joint_collect
CUDA_VISIBLE_DEVICES=0 python -m hybrid_tsad.native_fraction.joint_probe
CUDA_VISIBLE_DEVICES=0 python -m hybrid_tsad.native_fraction.joint_membership
~~~

The study executed all commands on bound assets. Full source endpoints and their selected-step/initial identities are in [sources.json](sources.json). Target adjustments are stored in each bank receipt alongside the source weight ID; they reconstruct the adapted model with its parent. Planned target updates, actual displacement and prior changes are summarized in [updates.csv](updates.csv). Source fits took 335 summed job-seconds and target jobs 485, including approximately 145 seconds of target preparation and adaptation. The final mechanism and analytic verification pass took 7.7 job-seconds; the first pass took 8.2 seconds before adding an independent dense-marginal check. These overlapping wall-clock job durations exclude offline CPU table building and the separate membership diagnostic. They do not measure accelerator kernel time. [Cost record](cost.json) · [Probability and gradient checks](probability_checks.json)

## Evidence scope

The normal coverage diagnostic uses 32 pre-specified SELECT windows per source and seed, one rotating receiver per window and its eight scalar observations. The 90% central conditional interval is evaluated via exact mixture probability integral transforms. These source SELECT records also participate in source checkpoint selection. [Normal coverage](normal.csv)

Known-receiver local scores are computed only for mechanism analysis; the public detector scores every variable. The archived synthetic draws and fresh draws use 96 records per condition, the same generator and matched legal propagation, extra delay and weak changes. [Full condition rows](probe.csv) · [Reduced table](mechanism.csv)

For interpretation of mixture learning, 256 evenly spaced unique planned U endpoints (or all available if fewer) per task are rescored at Z. QUERY membership is also summarized retrospectively by system event label on the sealed banks. Ratios concern model assignments rather than verified contamination prevalence. [Membership](membership.csv)
