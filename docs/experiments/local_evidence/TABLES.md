# Frozen local-evidence detector results

Raw metric units. Each SMD machine has equal weight. Public rows use the external common axis. All target updates use the isolated QUERY suffix. CATCH reports the external seed mean and sample standard deviation for three archived runs. Unavailable cells are NA. The source and adaptation experiments use one development seed.

## Public detection

### AP

| Method | PSM | SWAT | SMD28 |
| --- | --- | --- | --- |
| TimeRadar with learned local evidence, frozen | 0.494338 | 0.730539 | 0.452117 |
| Source-matched native TimeRadar | 0.493002 | 0.732583 | 0.447659 |
| Past-selected fixed relationship score | 0.503397 | 0.648399 | NA |
| Current-error-selected fixed relationship score | 0.504735 | 0.644924 | NA |
| Official TimeRadar variance | 0.494071 | 0.734178 | 0.445019 |
| LEFT | 0.577412 | 0.543882 | 0.499277 |
| DADA | 0.396643 | 0.507774 | 0.415220 |
| TimeRCD | 0.303209 | 0.217393 | 0.474035 |
| CATCH | 0.437276 ± 0.008436 | NA | NA |
| PCA | 0.534686 | NA | NA |
| Level deviation | 0.439256 | 0.744804 | 0.422062 |

### ROC_AUC

| Method | PSM | SWAT | SMD28 |
| --- | --- | --- | --- |
| TimeRadar with learned local evidence, frozen | 0.715028 | 0.838770 | 0.822588 |
| Source-matched native TimeRadar | 0.714935 | 0.839921 | 0.815794 |
| Past-selected fixed relationship score | 0.718803 | 0.836323 | NA |
| Current-error-selected fixed relationship score | 0.719037 | 0.836930 | NA |
| Official TimeRadar variance | 0.714661 | 0.839639 | 0.811898 |
| LEFT | 0.775419 | 0.820670 | 0.877592 |
| DADA | 0.604112 | 0.799337 | 0.850334 |
| TimeRCD | 0.476468 | 0.676516 | 0.859204 |
| CATCH | 0.646114 ± 0.006077 | NA | NA |
| PCA | 0.792039 | NA | NA |
| Level deviation | 0.653728 | 0.831599 | 0.789872 |

### VUS_PR

| Method | PSM | SWAT | SMD28 |
| --- | --- | --- | --- |
| TimeRadar with learned local evidence, frozen | 0.467935 | 0.485271 | 0.472768 |
| Source-matched native TimeRadar | 0.464163 | 0.477281 | 0.468022 |
| Past-selected fixed relationship score | 0.472688 | 0.461338 | NA |
| Current-error-selected fixed relationship score | 0.473884 | 0.459468 | NA |
| Official TimeRadar variance | 0.462378 | 0.475467 | 0.467439 |
| LEFT | 0.574606 | 0.534722 | 0.542618 |
| DADA | 0.440513 | 0.434901 | 0.475637 |
| TimeRCD | 0.349912 | 0.208880 | 0.516894 |
| CATCH | 0.527617 ± 0.008656 | NA | NA |
| PCA | 0.529244 | NA | NA |
| Level deviation | 0.448187 | 0.464239 | 0.420655 |

### VUS_ROC

| Method | PSM | SWAT | SMD28 |
| --- | --- | --- | --- |
| TimeRadar with learned local evidence, frozen | 0.667667 | 0.696463 | 0.875713 |
| Source-matched native TimeRadar | 0.658265 | 0.678933 | 0.869933 |
| Past-selected fixed relationship score | 0.666922 | 0.699791 | NA |
| Current-error-selected fixed relationship score | 0.667046 | 0.698496 | NA |
| Official TimeRadar variance | 0.654056 | 0.671378 | 0.868794 |
| LEFT | 0.784912 | 0.809097 | 0.917325 |
| DADA | 0.651205 | 0.764781 | 0.898659 |
| TimeRCD | 0.532348 | 0.640861 | 0.909403 |
| CATCH | 0.695567 ± 0.006674 | NA | NA |
| PCA | 0.765728 | NA | NA |
| Level deviation | 0.655545 | 0.643780 | 0.854446 |

## Target learning and source initialization

### AP

| Method | PSM | SWAT | SMD28 | SMD10 |
| --- | --- | --- | --- | --- |
| Local evidence, frozen | 0.492754 | 0.789208 | 0.509527 | 0.528112 |
| Mixed unlabeled adaptation | 0.496003 | 0.789108 | 0.509760 | 0.528566 |
| Single-event adaptation | 0.461241 | 0.785818 | NA | 0.528442 |
| Normal support continuation | 0.492713 | 0.789209 | NA | 0.528139 |
| Single-event adaptation without project training | 0.492109 | 0.790588 | NA | 0.532472 |
| Native frozen | 0.490763 | 0.791947 | 0.508680 | 0.531855 |
| Native replay adaptation | 0.500511 | 0.758100 | 0.529291 | 0.579028 |
| Native single-event adaptation | 0.490236 | 0.789974 | NA | 0.482435 |
| Preceding fixed score, frozen | 0.503523 | 0.708117 | NA | NA |
| Preceding fixed score, mixed adaptation | 0.503453 | 0.706346 | NA | NA |
| Preceding fixed score, single event | 0.503448 | 0.705845 | NA | NA |

### ROC_AUC

| Method | PSM | SWAT | SMD28 | SMD10 |
| --- | --- | --- | --- | --- |
| Local evidence, frozen | 0.704967 | 0.855444 | 0.823028 | 0.784624 |
| Mixed unlabeled adaptation | 0.705570 | 0.855412 | 0.822810 | 0.784243 |
| Single-event adaptation | 0.698656 | 0.853542 | NA | 0.784771 |
| Normal support continuation | 0.704965 | 0.855444 | NA | 0.784644 |
| Single-event adaptation without project training | 0.708565 | 0.855701 | NA | 0.803320 |
| Native frozen | 0.706723 | 0.857769 | 0.823137 | 0.801745 |
| Native replay adaptation | 0.713619 | 0.841985 | 0.852211 | 0.838997 |
| Native single-event adaptation | 0.711109 | 0.870722 | NA | 0.810085 |
| Preceding fixed score, frozen | 0.708844 | 0.852088 | NA | NA |
| Preceding fixed score, mixed adaptation | 0.708843 | 0.851999 | NA | NA |
| Preceding fixed score, single event | 0.708840 | 0.851972 | NA | NA |

### VUS_PR

| Method | PSM | SWAT | SMD28 | SMD10 |
| --- | --- | --- | --- | --- |
| Local evidence, frozen | 0.452150 | 0.586119 | 0.524885 | 0.489412 |
| Mixed unlabeled adaptation | 0.453551 | 0.586680 | 0.524927 | 0.489096 |
| Single-event adaptation | 0.437449 | 0.601643 | NA | 0.488263 |
| Normal support continuation | 0.452161 | 0.586153 | NA | 0.489414 |
| Single-event adaptation without project training | 0.446673 | 0.574582 | NA | 0.491529 |
| Native frozen | 0.450215 | 0.577598 | 0.522723 | 0.485793 |
| Native replay adaptation | 0.492615 | 0.610599 | 0.564969 | 0.573450 |
| Native single-event adaptation | 0.444227 | 0.573876 | NA | 0.442484 |
| Preceding fixed score, frozen | 0.458900 | 0.560169 | NA | NA |
| Preceding fixed score, mixed adaptation | 0.458808 | 0.559722 | NA | NA |
| Preceding fixed score, single event | 0.458881 | 0.559537 | NA | NA |

### VUS_ROC

| Method | PSM | SWAT | SMD28 | SMD10 |
| --- | --- | --- | --- | --- |
| Local evidence, frozen | 0.636903 | 0.726048 | 0.879404 | 0.841500 |
| Mixed unlabeled adaptation | 0.636572 | 0.726771 | 0.879201 | 0.841184 |
| Single-event adaptation | 0.640477 | 0.752111 | NA | 0.841067 |
| Normal support continuation | 0.637044 | 0.726096 | NA | 0.841514 |
| Single-event adaptation without project training | 0.626251 | 0.710740 | NA | 0.848098 |
| Native frozen | 0.630870 | 0.711058 | 0.876205 | 0.842170 |
| Native replay adaptation | 0.679560 | 0.792589 | 0.904697 | 0.885017 |
| Native single-event adaptation | 0.653735 | 0.743372 | NA | 0.822987 |
| Preceding fixed score, frozen | 0.636582 | 0.728974 | NA | NA |
| Preceding fixed score, mixed adaptation | 0.636545 | 0.729431 | NA | NA |
| Preceding fixed score, single event | 0.636632 | 0.729448 | NA | NA |

## Same-weight detection and inference interventions

### AP

| Method | PSM | SWAT | SMD28 |
| --- | --- | --- | --- |
| Complete learned score | 0.494338 | 0.730539 | 0.452117 |
| Disagreement alone | 0.506369 | 0.730868 | 0.452056 |
| Suppress incoming cross-edge evidence | 0.494843 | 0.730498 | 0.452196 |
| Suppress history order offset | 0.479505 | 0.730219 | NA |

### ROC_AUC

| Method | PSM | SWAT | SMD28 |
| --- | --- | --- | --- |
| Complete learned score | 0.715028 | 0.838770 | 0.822588 |
| Disagreement alone | 0.717500 | 0.839221 | 0.820871 |
| Suppress incoming cross-edge evidence | 0.715145 | 0.838754 | 0.822386 |
| Suppress history order offset | 0.716028 | 0.838436 | NA |

### VUS_PR

| Method | PSM | SWAT | SMD28 |
| --- | --- | --- | --- |
| Complete learned score | 0.467935 | 0.485271 | 0.472768 |
| Disagreement alone | 0.472680 | 0.480593 | 0.472885 |
| Suppress incoming cross-edge evidence | 0.468050 | 0.485450 | 0.472617 |
| Suppress history order offset | 0.460081 | 0.486639 | NA |

### VUS_ROC

| Method | PSM | SWAT | SMD28 |
| --- | --- | --- | --- |
| Complete learned score | 0.667667 | 0.696463 | 0.875713 |
| Disagreement alone | 0.662500 | 0.690167 | 0.873837 |
| Suppress incoming cross-edge evidence | 0.667818 | 0.696515 | 0.875526 |
| Suppress history order offset | 0.667928 | 0.694611 | NA |

[Per-machine contrasts and signs](paired.csv) · [Individual scores, axes and bank identities](entity.csv) · [Simulation against clean and matched edits](probe_summary.csv)
