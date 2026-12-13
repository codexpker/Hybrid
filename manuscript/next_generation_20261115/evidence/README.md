# Numerical supplement and reproduction guide

The revision builds on 98036a1ca33e9a31657b11ed5854837acf8bb6ba. Existing public results, transfer results and the controlled tests retain their earlier identities. Appendix E adds the learned scalar order, a descriptive panel and an event replay. No fitting, inference, threshold calibration or checkpoint selection is involved in the article rebuild. This directory and the supplied numeric archive contain derived measurements, excluding raw records, weights and private infrastructure.

The simulated review and editorial recommendations are separate from this reproducibility package.

## Read the evidence

- permissions.csv gives zero-based intervals with exclusive stops for each task, the actual extreme sampled mixed endpoints, support eligibility and the two labeled intervals. The normal file starts at zero. Validation begins at fit_stop. On SWaT the test indices continue from 495000. On PSM and SMD the test origin is zero. Only eligible rows have support values. The associated read-only extraction is scripts/range_c_permissions.py and requires the original restricted input plans. No original inputs are needed for the checks below.
- catch_intervals.csv gives the intersection separately for public and held-out endpoints. The 28-machine totals use each machine as one unit. The denominator for event support is ten.
- paired_devices.csv keeps the underlying four-metric paired differences. paired_runs.csv gives within-run equal-machine means and paired_summary.csv reports their means and sample standard deviations. A denotes matched MMA and C denotes the full model. Mixed means U minus S. Initialization contrasts are pretrained minus random with subsequent training fixed. Earlier normal training with replay is excluded from the target-only comparison.
- Leave-one-out.csv contains 28 device omissions and 33 experiment omissions. These are descriptive extrema after averaging three runs within unit. Each testbed experiment belongs to one rig. No unit was removed from a primary estimate.
- The full-precision public, transfer and structural tables use the table1_long, table2_long and table3_long CSVs built by the table command. B1 and B2 are separate single-run reference tables. For the lower panels consult factorial/skab/summary.csv, u_repeats/tables/table3_mechanisms.csv and propagation_timing/sealed/summary.csv under docs/experiments/lag_masked/range_restoration. File-level SKAB exclusions are in factorial/skab/files.csv. The four structural cells and paired differences are in factorial/device_run.csv, device.csv and run.csv. Sample SD is across runs.
- The editorial Detection-Tables.tex and Abstract-and-contributions.tex are preserved in the sibling templates folder. The main PDF reads the generated table files and the revised opening in submission/. The editorial sample checks row order and all 588 four-decimal entries. Unrounded CSV measurements determine the values and the comparison groups determine the emphasis. The fixed-event experiment repeats training with the same support selection.

- The global_order folder under docs/experiments/lag_masked/range_restoration contains all three runs, device-level pairs, distribution summaries and event replay records. Its checksums cover the measured exports. Rebuilding with scripts/range_order_review.py writes only derived CSVs. The non-self timing ranks use paper_completion/localization_records.csv.gz and the common candidate columns.

## Reproduce

Run these commands from the repository root or the extracted supplement root with Python 3.11+, pandas, numpy, matplotlib and tabulate. The PDF build also uses Pandoc with Citeproc and Tectonic. The first command replays the supplied sensitivity script in a temporary directory and checks its estimates independently against per-run files, including the direction and magnitude for every omitted unit. It checks time indices and paired denominators, reconstructs initialization and support comparisons, verifies LEFT replay rounding, and writes the derived checks in this folder.

    python manuscript/next_generation_20261115/evidence/verify.py
    python scripts/range_order_review.py
    python scripts/range_c_main_tables.py build/tables --pdf
    python scripts/build_range_c_review.py --output build/article --pdf

These commands keep the experimental CSVs intact. Do not use the build output as an input directory. The paper uses double-precision differences followed by rounding. Appendix A defines the permissions, interval conventions and metrics. The three public development benchmarks have previous research exposure. The separate SKAB evaluation used normal-only scaling and a prespecified protocol. Its results cannot be reused for model selection while retaining that status.
