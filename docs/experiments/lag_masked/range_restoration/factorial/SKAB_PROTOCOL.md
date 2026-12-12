# SKAB v0.9 | fixed before inference, 12 December 2026

This protocol evaluates transfer once on a water testbed outside model development. It does not certify future blind use. Use the [official release](https://github.com/waico/SKAB/tree/b2c0d46c2971dcbfe71e26087b6d231998bb91c2), identified as v0.9 by its README (DOI 10.34740/KAGGLE/DSV/1693952). The public authors' repository supplies the records under a [GPL-3.0 repository license](https://github.com/waico/SKAB/blob/b2c0d46c2971dcbfe71e26087b6d231998bb91c2/LICENSE). We use the files locally for analysis, without redistribution or a claim about separate licensing elsewhere.

## Eligibility audit

History and file searches through c35eb00 and the research server showed only an earlier eligibility mention. No SKAB source training, feature design, inference, validation or selection record was found. The frozen project models use TEP and HAI, without external pretrained parameters. Metadata, timestamps, duplicates and class coverage were inspected for feasibility before registering these rules. The project-specific independence claim excludes these checks. Experiments share one rig and some timestamps, so the files are not independent draws from different plants.

Use all eight numeric sensors, in file order (two acceleration RMS measurements, current, pressure, temperature, thermocouple, voltage and flow RMS). No clock, anomaly or change point enters a model. The only preprocessing is per-channel mean and population standard deviation from the official anomaly-free file strictly before the first test timestamp. The final 572 normal-file rows repeat in other/5 and are excluded from scaling. Do not refit per experiment.

## Sampling and denominators

Read each of the 34 test files separately in acquisition order. Assign duplicate test timestamps exclusively to the file with earlier start, breaking ties by path. Verify equal sensor values. Never bridge a removed row, file boundary or interval over two seconds. The clock is irregular, even the reference file has no 192 consecutive one-second observations. Accept one- and two-second strides without interpolation. Lag denotes samples, not exact seconds. Report gaps, duplicate counts, labels, intervals and all denominators. Within each segment score every trailing 192-row window once at the last sample. Exclude the first 191 rows or the entire shorter segment. Keep scores for single-class segments but exclude those segments from all four ranking metrics. Files with no two-class segment have no ranking denominator.

## Frozen comparison

Use the three existing source seeds for matched MMA, synchronous time-domain cross-channel reading and the full method. Use their normal-source-selected weights, FP32, eval, the same five mask pairs and the original system score. No adjustment, adaptation, threshold, incident selection or model choice. Seal all nine banks before applying endpoint anomaly labels. Compute AP, ROC-AUC, VUS-PR and VUS-ROC with the public implementation on each two-class segment. Average segments within files, then files equally, then seeds (sample SD across training repetitions). Report all files, including zero denominators. This is a distinct zero-update transfer panel, not a comparison against the SKAB leaderboard or a test of delay identification.
