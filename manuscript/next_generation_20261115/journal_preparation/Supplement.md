# Supplementary material

**Masked Cross-Channel Reconstruction with Lag-Aligned Fractional Fourier Features for Multivariate Anomaly Detection**

The five appendix pages are reproduced from the article for separate reading. The paper with working internal references remains the authoritative typeset version. Tables are in UTF-8 CSV, with one row per indicated combination. Blank fields indicate unavailable or inapplicable information, including a standard deviation when only one run was available. All four detection metrics increase with better ranking.

## 1. Detection across benchmarks

**Table1.csv** gives absolute public results by training access, initialization and scoring time. Compare CATCH only within its own coverage panel. Block and retrospective outputs are not endpoint alarms. **FrozenTransfer.csv** reports SKAB separately. Each row identifies a detector or a signed contrast. AP denotes average precision. ROC_AUC is the area under the receiver operating characteristic curve. VUS_PR and VUS_ROC are the corresponding range-sensitive volume measures in the paper. No common alarm threshold is implied.

## 2. Learning on the target

**Table2.csv** reports held-out query results. Z freezes the shared source weights, S continues on the source, U uses mixed target windows with replay, N learns from known normal data, Support uses labeled normal support with replay, and F adds event ranking. Source and random initialization remain distinct. Normal target statistics are available even for the frozen detector. **TableB1.csv** gives the single-run support breakdown, including the separate normal replay diagnostic. **TableB2.csv** uses retrospective coverage for LEFT. These supplementary panels should not be pooled with Table 2.

**MixedEffects.csv** and **EventEffects.csv** contain within-run, within-task differences. **EventConcentration.csv** describes the ten eligible SMD machines and the largest positive contribution as a fraction of all positive changes. Random initialization in F omits source network pretraining but retains replay. **PairedDevices.csv** and **PairedRuns.csv** keep public and query contrasts apart. The mixed effect compares U with S. The interaction subtracts the MMA mixed effect from the proposed detector's mixed effect.

## 3. Components and controlled tests

- **Table3.csv** contains the absolute structural comparisons. **FactorialDevices.csv** and **FactorialRuns.csv** contain the four cells, conditional effects and interaction. **Sensitivity.csv** omits one unit at a time for sensitivity analysis only.
- **Mechanisms.csv** distinguishes a known receiver from the system readout. **BalancedTiming.csv** gives the two response timings at each driver timing and their balanced comparison. The generator reference has extra information. Neither normal propagation nor a legitimate platform is a labeled fault. A second sample from the same generator shares its assumptions.
- **ScaleControls.csv** compares normalization controls with the proposed method. **OrderEffects.csv**, **OrderSummary.csv**, **ScalarOrder.csv** and **OrderVariation.csv** give paired effects, summary metrics, scalar orders and descriptive contextual variation. The post hoc comparison is labeled separately.
- **CostMMA.csv**, **CostProposed.csv**, **CostTimeRadar.csv** and **CostLEFT.csv** report hardware, precision, batch sizes and timings. Empty arithmetic counts are unavailable. Counting conventions and score availability differ across implementations.

## Reading and checking the results

Ours, Proposed and Contextual denote the same full detector in their respective tables. SWAT and SWaT designate the same benchmark. SMD machine names are public benchmark identifiers. Means first weight eligible machines equally within each run. Run variation uses the sample standard deviation. The full SMD comparison uses 28 machines and the fixed-support comparison uses the same ten machines in every cell. Repetitions share support events. They do not sample new faults.

Run `python check_tables.py` with Python 3.10 or later in this directory. This standard-library check reconciles public performance across the first and third groups and verifies the paired U versus S and F versus support effects against Table 2. It does not reconstruct raw scores or calibrate an alarm.

Appendix A describes data access, partitions, support discovery, timing and metrics. Appendices B–E describe transfer, structural and controlled comparisons, normalization, and order and support diagnostics. No raw signals, trained parameters or sample-level score streams are included in this supplement. SWaT credit goes to iTrust, Centre for Research in Cyber Security, Singapore University of Technology and Design. Each user must request the data directly from the provider.
