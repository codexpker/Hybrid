# Unified-source TimeRadar development results

One project seed and one TEP plus HAI source model across both target domains. Absolute metrics and paired differences are in original 0–1 units. All four metrics use the same points within each domain and panel.

## Public causal endpoints and contextual baselines

| Method | PSM AP | PSM ROC-AUC | PSM VUS-PR | PSM VUS-ROC | SWaT AP | SWaT ROC-AUC | SWaT VUS-PR | SWaT VUS-ROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unified local lag reference | 0.504735 | 0.719037 | 0.473884 | 0.667046 | 0.644924 | 0.836930 | 0.459468 | 0.698496 |
| Matched native source training | 0.493002 | 0.714935 | 0.464163 | 0.658265 | 0.732583 | 0.839921 | 0.477281 | 0.678933 |
| Official TimeRadar | 0.494071 | 0.714661 | 0.462378 | 0.654056 | 0.734178 | 0.839639 | 0.475467 | 0.671378 |
| LEFT | 0.577412 | 0.775419 | 0.574606 | 0.784912 | 0.543882 | 0.820670 | 0.534722 | 0.809097 |
| DADA | 0.396643 | 0.604112 | 0.440513 | 0.651205 | 0.507774 | 0.799337 | 0.434901 | 0.764781 |
| TimeRCD | 0.303209 | 0.476468 | 0.349912 | 0.532348 | 0.217393 | 0.676516 | 0.208880 | 0.640861 |
| CATCH | 0.437276 | 0.646114 | 0.527617 | 0.695567 | NA | NA | NA | NA |
| PCA | 0.534686 | 0.792039 | 0.529244 | 0.765728 | NA | NA | NA | NA |
| Level deviation | 0.439256 | 0.653728 | 0.448187 | 0.655545 | 0.744804 | 0.831599 | 0.464239 | 0.643780 |

The published baseline rows use the archived context, scaling and target-training permissions. CATCH is averaged over its archived seeds. Missing coverage is NA. The native control uses only official order estimation and decoder continuation. LEFT and other offline methods can use the containing window before making earlier points available. [External inputs, seeds and permission per row](../timeradar_history_formal/entity.csv)

## Independent target use on the isolated QUERY suffix

| Method | PSM AP | PSM ROC-AUC | PSM VUS-PR | PSM VUS-ROC | SWaT AP | SWaT ROC-AUC | SWaT VUS-PR | SWaT VUS-ROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native Z | 0.490763 | 0.706723 | 0.450215 | 0.630870 | 0.791947 | 0.857769 | 0.577598 | 0.711058 |
| Unified Z | 0.505513 | 0.709334 | 0.460172 | 0.636592 | 0.705119 | 0.852700 | 0.559077 | 0.727566 |
| Native U | 0.500511 | 0.713619 | 0.492615 | 0.679560 | 0.758100 | 0.841985 | 0.610599 | 0.792589 |
| Unified U | 0.505462 | 0.709335 | 0.460143 | 0.636590 | 0.703946 | 0.852653 | 0.558585 | 0.727596 |
| Native F | 0.490236 | 0.711109 | 0.444227 | 0.653735 | 0.789974 | 0.870722 | 0.573876 | 0.743372 |
| Unified F | 0.505465 | 0.709334 | 0.460151 | 0.636594 | 0.703647 | 0.852640 | 0.558525 | 0.727731 |
| Unified normal-support continuation | 0.505469 | 0.709334 | 0.460149 | 0.636593 | 0.703598 | 0.852638 | 0.558509 | 0.727731 |
| Unified F without project source training | 0.496173 | 0.711161 | 0.453918 | 0.633863 | 0.784994 | 0.858974 | 0.597525 | 0.738092 |

## Within-axis paired effects

| Method | PSM AP | PSM ROC-AUC | PSM VUS-PR | PSM VUS-ROC | SWaT AP | SWaT ROC-AUC | SWaT VUS-PR | SWaT VUS-ROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| public unified_Z − native_Z | 0.011733 | 0.004102 | 0.009721 | 0.008781 | -0.087659 | -0.002991 | -0.017813 | 0.019563 |
| query unified_Z − native_Z | 0.014750 | 0.002612 | 0.009957 | 0.005722 | -0.086829 | -0.005069 | -0.018521 | 0.016508 |
| query unified_U − native_U | 0.004950 | -0.004285 | -0.032471 | -0.042970 | -0.054154 | 0.010668 | -0.052015 | -0.064993 |
| query unified_F − native_F | 0.015229 | -0.001774 | 0.015924 | -0.017141 | -0.086327 | -0.018082 | -0.015351 | -0.015641 |
| query unified_U − unified_Z | -0.000052 | 0.000000 | -0.000029 | -0.000002 | -0.001173 | -0.000047 | -0.000492 | 0.000030 |
| query unified_F − unified_Z | -0.000048 | 0.000000 | -0.000021 | 0.000002 | -0.001471 | -0.000060 | -0.000552 | 0.000165 |
| query native_U − native_Z | 0.009748 | 0.006897 | 0.042399 | 0.048690 | -0.033848 | -0.015784 | 0.033001 | 0.081531 |
| query native_F − native_Z | -0.000527 | 0.004386 | -0.005988 | 0.022865 | -0.001973 | 0.012954 | -0.003722 | 0.032315 |
| query unified_F − unified_normal | -0.000004 | 0.000000 | 0.000002 | 0.000000 | 0.000050 | 0.000002 | 0.000016 | 0.000001 |
| query unified_F − initial_F | 0.009292 | -0.001826 | 0.006233 | 0.002731 | -0.081347 | -0.006333 | -0.039000 | -0.010360 |

[Full precision and bank identities](metrics.csv) · [Full-precision differences](paired.csv) · [Simulation endpoints](probe/points.csv) · [Controlled comparisons](probe/summary.csv) · [Acquisition and reproduction](REPRODUCTION.md)
