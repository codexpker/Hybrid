# Native multivariate conditional density results

All values use original 0–1 units. Three independently trained parents contribute to the coordinate comparison. Within each seed SMD machines receive equal weight. Device differences and their win/tie/loss counts are available in the paired files. [Seed-level results](seed_macro.csv) · [Means and sample SD](summary.csv) · [Entity results](entity.csv) · [Paired differences](paired.csv)

## 1. Public common axis

TimeRadar and DADA use released pretraining. TimeRCD uses its archive's FIT-statistics permission. LEFT and CATCH use normal-target learning and window-end availability. PCA fits target normal data. The level baseline uses normal statistics. The new Z arms use normal-source training; N adds target-normal training. Each score is evaluated at the same indices within a domain. Context and availability differ. CATCH averages its three archived runs on PSM. [External entity identities](external_entity.csv)

### AP

| Method | PSM | SWaT | SMD |
|---|---:|---:|---:|
| Archived conditional normality | 0.36429 | 0.21094 | 0.25743 |
| CATCH | 0.43728 | NA | NA |
| DADA | 0.39664 | 0.50777 | 0.41522 |
| LEFT | 0.57741 | 0.54388 | 0.49928 |
| Level deviation | 0.43926 | 0.74480 | 0.42206 |
| PCA | 0.53469 | NA | NA |
| Past-selected TimeRadar V | 0.50637 | 0.73087 | 0.45206 |
| TimeRCD | 0.30321 | 0.21739 | 0.47404 |
| TimeRadar | 0.49407 | 0.73418 | 0.44502 |
| adaptive N_fresh | 0.34136 | 0.07834 | 0.13502 |
| adaptive N_source | 0.34086 | 0.07928 | 0.13546 |
| adaptive Z | 0.35058 | 0.07946 | 0.13546 |
| fourier Z | 0.34332 | 0.07946 | 0.13139 |
| time Z | 0.34255 | 0.07951 | 0.13917 |

### ROC-AUC

| Method | PSM | SWaT | SMD |
|---|---:|---:|---:|
| Archived conditional normality | 0.59960 | 0.70549 | 0.78608 |
| CATCH | 0.64611 | NA | NA |
| DADA | 0.60411 | 0.79934 | 0.85033 |
| LEFT | 0.77542 | 0.82067 | 0.87759 |
| Level deviation | 0.65373 | 0.83160 | 0.78987 |
| PCA | 0.79204 | NA | NA |
| Past-selected TimeRadar V | 0.71750 | 0.83922 | 0.82087 |
| TimeRCD | 0.47647 | 0.67652 | 0.85920 |
| TimeRadar | 0.71466 | 0.83964 | 0.81190 |
| adaptive N_fresh | 0.59581 | 0.21937 | 0.74238 |
| adaptive N_source | 0.59402 | 0.22633 | 0.76672 |
| adaptive Z | 0.60199 | 0.22720 | 0.76672 |
| fourier Z | 0.59554 | 0.22584 | 0.76090 |
| time Z | 0.59449 | 0.22920 | 0.78421 |

### VUS-PR

| Method | PSM | SWaT | SMD |
|---|---:|---:|---:|
| Archived conditional normality | 0.39931 | 0.22231 | 0.26178 |
| CATCH | 0.52762 | NA | NA |
| DADA | 0.44051 | 0.43490 | 0.47564 |
| LEFT | 0.57461 | 0.53472 | 0.54262 |
| Level deviation | 0.44819 | 0.46424 | 0.42066 |
| PCA | 0.52924 | NA | NA |
| Past-selected TimeRadar V | 0.47268 | 0.48059 | 0.47289 |
| TimeRCD | 0.34991 | 0.20888 | 0.51689 |
| TimeRadar | 0.46238 | 0.47547 | 0.46744 |
| adaptive N_fresh | 0.39037 | 0.08163 | 0.17517 |
| adaptive N_source | 0.38848 | 0.08371 | 0.17289 |
| adaptive Z | 0.40030 | 0.08409 | 0.17289 |
| fourier Z | 0.39027 | 0.08404 | 0.16837 |
| time Z | 0.39033 | 0.08410 | 0.17990 |

### VUS-ROC

| Method | PSM | SWaT | SMD |
|---|---:|---:|---:|
| Archived conditional normality | 0.60373 | 0.70894 | 0.81430 |
| CATCH | 0.69557 | NA | NA |
| DADA | 0.65121 | 0.76478 | 0.89866 |
| LEFT | 0.78491 | 0.80910 | 0.91732 |
| Level deviation | 0.65555 | 0.64378 | 0.85445 |
| PCA | 0.76573 | NA | NA |
| Past-selected TimeRadar V | 0.66250 | 0.69017 | 0.87384 |
| TimeRCD | 0.53235 | 0.64086 | 0.90940 |
| TimeRadar | 0.65406 | 0.67138 | 0.86879 |
| adaptive N_fresh | 0.64557 | 0.23487 | 0.81793 |
| adaptive N_source | 0.64428 | 0.24291 | 0.83313 |
| adaptive Z | 0.65221 | 0.24402 | 0.83313 |
| fourier Z | 0.64466 | 0.24261 | 0.82828 |
| time Z | 0.64446 | 0.24597 | 0.84747 |

## 2. Isolated target adaptation

U uses 2,000 mixed updates. F and normal-support continuation use 240 updates. F and U start independently from the same parent. Random F has a fresh random network and seed 2025; source replay for its four coefficients remains permitted. On SMD the eligible subset has 10 machines, with 18 ineligible. PSM and SWaT each have one event.

### PSM — support-eligible QUERY

| Method | AP | ROC_AUC | VUS_PR | VUS_ROC |
|---|---:|---:|---:|---:|
| F | 0.33696 | 0.61168 | 0.38308 | 0.65881 |
| U | 0.32253 | 0.59494 | 0.36440 | 0.64072 |
| Z | 0.34264 | 0.61659 | 0.38925 | 0.66316 |
| normal_support | 0.32244 | 0.59490 | 0.36421 | 0.64061 |
| random_F | 0.32731 | 0.59331 | 0.37454 | 0.64153 |

### SWaT — support-eligible QUERY

| Method | AP | ROC_AUC | VUS_PR | VUS_ROC |
|---|---:|---:|---:|---:|
| F | 0.08551 | 0.17265 | 0.08938 | 0.18536 |
| U | 0.08482 | 0.17386 | 0.08827 | 0.18626 |
| Z | 0.08506 | 0.17246 | 0.08873 | 0.18524 |
| normal_support | 0.08540 | 0.17235 | 0.08923 | 0.18509 |
| random_F | 0.08585 | 0.17515 | 0.08987 | 0.18859 |

### SMD — 28 machines

| Method | AP | ROC_AUC | VUS_PR | VUS_ROC |
|---|---:|---:|---:|---:|
| U | 0.14655 | 0.75466 | 0.17992 | 0.82212 |
| Z | 0.16176 | 0.78116 | 0.19688 | 0.84384 |

### SMD — support-eligible QUERY

| Method | AP | ROC_AUC | VUS_PR | VUS_ROC |
|---|---:|---:|---:|---:|
| F | 0.19191 | 0.84538 | 0.23137 | 0.89871 |
| U | 0.15757 | 0.77433 | 0.18937 | 0.84240 |
| Z | 0.16860 | 0.80112 | 0.20269 | 0.86525 |
| normal_support | 0.17756 | 0.81348 | 0.21401 | 0.87199 |
| random_F | 0.20967 | 0.83208 | 0.24527 | 0.89387 |

## 3. Coordinates, context, precision and controlled changes

The four structure/objective deletions use the matched seed-2025 full model. Coordinate comparisons use within-seed differences over three source trainings. Positive values favor the adaptive full model.

| Method | PSM ΔAP | SWaT ΔAP | SMD ΔAP |
|---|---:|---:|---:|
| adaptive/Z - fine/Z | 0.00000 | -0.00019 | NA |
| adaptive/Z - fourier/Z | 0.00727 | -0.00000 | 0.00407 |
| adaptive/Z - immediate/Z | 0.00436 | -0.00006 | NA |
| adaptive/Z - isotropic/Z | 0.01305 | -0.00029 | NA |
| adaptive/Z - self/Z | 0.00201 | 0.00004 | NA |
| adaptive/Z - time/Z | 0.00803 | -0.00005 | -0.00372 |

### PSM matched structure controls

| Method | AP | ROC_AUC | VUS_PR | VUS_ROC |
|---|---:|---:|---:|---:|
| adaptive | 0.35795 | 0.60903 | 0.40965 | 0.65937 |
| fine | 0.35795 | 0.61034 | 0.41019 | 0.66034 |
| fourier | 0.34060 | 0.59531 | 0.38601 | 0.64407 |
| immediate | 0.35359 | 0.60608 | 0.40394 | 0.65654 |
| isotropic | 0.34489 | 0.59556 | 0.39300 | 0.64563 |
| self | 0.35594 | 0.60408 | 0.40602 | 0.65486 |
| time | 0.34023 | 0.59432 | 0.38710 | 0.64365 |

### SWaT matched structure controls

| Method | AP | ROC_AUC | VUS_PR | VUS_ROC |
|---|---:|---:|---:|---:|
| adaptive | 0.07943 | 0.22706 | 0.08401 | 0.24386 |
| fine | 0.07961 | 0.22793 | 0.08423 | 0.24475 |
| fourier | 0.07990 | 0.22652 | 0.08448 | 0.24322 |
| immediate | 0.07949 | 0.22734 | 0.08410 | 0.24413 |
| isotropic | 0.07972 | 0.22934 | 0.08440 | 0.24610 |
| self | 0.07938 | 0.22317 | 0.08384 | 0.23988 |
| time | 0.07966 | 0.22939 | 0.08416 | 0.24615 |

### Controlled-record AUC

Each cell averages the width- and lag-specific AUC across fixed strata and seeds. Each record has one score per edit. The 32 successive endpoints have been averaged within that record. Paired preferences and signed differences are also retained. [Full controlled results](probe.csv)

| Method | adaptive | fourier | time |
|---|---:|---:|---:|
| extra_delay / clean | 0.51842 | 0.52016 | 0.51688 |
| extra_delay / propagated | 0.50039 | 0.50212 | 0.50048 |
| self_lag / clean | 0.49778 | 0.50463 | 0.48910 |
| self_lag / self_input | 0.48457 | 0.49209 | 0.47791 |
| weak / clean | 0.49971 | 0.50222 | 0.49841 |
| weak / weak_propagated | 0.49932 | 0.49855 | 0.50164 |

