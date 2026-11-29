# Fixed 1,920-step source budget

Public comparisons share the archived grids and scoring permissions. SMD is an equal-device mean over 28 machines.

## Public Z on the shared score grid

| Method | PSM AP | PSM ROC-AUC | SWaT AP | SWaT ROC-AUC | SMD AP | SMD ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Full history, 240 budget | 0.495524 | 0.719034 | 0.728971 | 0.838661 | 0.450046 | 0.820403 |
| Native, 240 budget | 0.492870 | 0.717044 | 0.722847 | 0.834580 | 0.447659 | 0.815794 |
| Full history, 1,920 budget | 0.483260 | 0.704852 | 0.714761 | 0.824036 | 0.463532 | 0.837965 |
| Native, 1,920 budget | 0.495110 | 0.713840 | 0.715870 | 0.827919 | 0.448063 | 0.825715 |
| Own-variable history, 240 budget | 0.492784 | 0.718351 | 0.730962 | 0.840043 | NA | NA |
| Fine-scale history, 240 budget | 0.494841 | 0.718722 | 0.729745 | 0.839058 | NA | NA |
| Own-variable history, 1,920 budget | 0.487689 | 0.710608 | 0.717214 | 0.830688 | NA | NA |
| Fine-scale history, 1,920 budget | 0.487127 | 0.704109 | 0.715960 | 0.825537 | NA | NA |
| Official TimeRadar | 0.494071 | 0.714661 | 0.734178 | 0.839639 | 0.445019 | 0.811898 |
| LEFT (target-normal training) | 0.577412 | 0.775419 | 0.543882 | 0.820670 | 0.499277 | 0.877592 |
| DADA | 0.396643 | 0.604112 | 0.507774 | 0.799337 | 0.415220 | 0.850334 |
| TimeRCD (FIT-only statistics) | 0.303209 | 0.476468 | 0.217393 | 0.676516 | 0.474035 | 0.859204 |
| CATCH | 0.437276 ± 0.008436 | 0.646114 ± 0.006077 | NA | NA | NA | NA |
| PCA residual | 0.534686 | 0.792039 | NA | NA | NA | NA |
| Level deviation | 0.439256 | 0.653728 | 0.744804 | 0.831599 | 0.422062 | 0.789872 |

| Method | PSM VUS-PR | PSM VUS-ROC | SWaT VUS-PR | SWaT VUS-ROC | SMD VUS-PR | SMD VUS-ROC |
| --- | --- | --- | --- | --- | --- | --- |
| Full history, 240 budget | 0.468786 | 0.658618 | 0.469702 | 0.672024 | 0.471322 | 0.873564 |
| Native, 240 budget | 0.469319 | 0.661607 | 0.461426 | 0.664574 | 0.468022 | 0.869933 |
| Full history, 1,920 budget | 0.472484 | 0.678215 | 0.453228 | 0.657182 | 0.495758 | 0.889859 |
| Native, 1,920 budget | 0.480235 | 0.671906 | 0.453598 | 0.659816 | 0.483734 | 0.879715 |
| Own-variable history, 240 budget | 0.466855 | 0.657471 | 0.473239 | 0.673322 | NA | NA |
| Fine-scale history, 240 budget | 0.468776 | 0.658535 | 0.470405 | 0.673156 | NA | NA |
| Own-variable history, 1,920 budget | 0.476193 | 0.680502 | 0.463343 | 0.669237 | NA | NA |
| Fine-scale history, 1,920 budget | 0.475084 | 0.677157 | 0.455458 | 0.657473 | NA | NA |
| Official TimeRadar | 0.462378 | 0.654056 | 0.475467 | 0.671378 | 0.467439 | 0.868794 |
| LEFT (target-normal training) | 0.574606 | 0.784912 | 0.534722 | 0.809097 | 0.542618 | 0.917325 |
| DADA | 0.440513 | 0.651205 | 0.434901 | 0.764781 | 0.475637 | 0.898659 |
| TimeRCD (FIT-only statistics) | 0.349912 | 0.532348 | 0.208880 | 0.640861 | 0.516894 | 0.909403 |
| CATCH | 0.527617 ± 0.008656 | 0.695567 ± 0.006674 | NA | NA | NA | NA |
| PCA residual | 0.529244 | 0.765728 | NA | NA | NA | NA |
| Level deviation | 0.448187 | 0.655545 | 0.464239 | 0.643780 | 0.420655 | 0.854446 |

## Paired public contrasts

| Domain | Contrast | AP | ROC-AUC | VUS-PR | VUS-ROC | AP W/T/L |
| --- | --- | --- | --- | --- | --- | --- |
| PSM | Full history, 240 budget − Native, 240 budget | +0.002653 | +0.001990 | -0.000533 | -0.002989 | 1/0/0 |
| PSM | Full history, 1,920 budget − Native, 1,920 budget | -0.011850 | -0.008988 | -0.007751 | +0.006308 | 0/0/1 |
| PSM | Full history, 1,920 budget − Full history, 240 budget | -0.012264 | -0.014182 | +0.003698 | +0.019597 | 0/0/1 |
| PSM | Native, 1,920 budget − Native, 240 budget | +0.002239 | -0.003204 | +0.010916 | +0.010300 | 1/0/0 |
| PSM | Full history, 1,920 budget − Official TimeRadar | -0.010811 | -0.009808 | +0.010106 | +0.024159 | 0/0/1 |
| PSM | Full history, 240 budget − Official TimeRadar | +0.001453 | +0.004373 | +0.006408 | +0.004562 | 1/0/0 |
| PSM | Full history, 240 budget − Own-variable history, 240 budget | +0.002740 | +0.000683 | +0.001931 | +0.001147 | 1/0/0 |
| PSM | Full history, 240 budget − Fine-scale history, 240 budget | +0.000682 | +0.000312 | +0.000010 | +0.000083 | 1/0/0 |
| PSM | Full history, 1,920 budget − Own-variable history, 1,920 budget | -0.004429 | -0.005755 | -0.003709 | -0.002288 | 0/0/1 |
| PSM | Full history, 1,920 budget − Fine-scale history, 1,920 budget | -0.003867 | +0.000743 | -0.002599 | +0.001058 | 0/0/1 |
| PSM | Own-variable history, 1,920 budget − Own-variable history, 240 budget | -0.005095 | -0.007743 | +0.009338 | +0.023031 | 0/0/1 |
| PSM | Fine-scale history, 1,920 budget − Fine-scale history, 240 budget | -0.007714 | -0.014613 | +0.006307 | +0.018622 | 0/0/1 |
| PSM | History advantage over Native, 1,920 − History advantage over Native, 240 | -0.014503 | -0.010978 | -0.007218 | +0.009297 | 0/0/1 |
| PSM | History advantage over Own-variable history, 1,920 − History advantage over Own-variable history, 240 | -0.007169 | -0.006439 | -0.005640 | -0.003435 | 0/0/1 |
| PSM | History advantage over Fine-scale history, 1,920 − History advantage over Fine-scale history, 240 | -0.004550 | +0.000431 | -0.002609 | +0.000975 | 0/0/1 |
| SWaT | Full history, 240 budget − Native, 240 budget | +0.006124 | +0.004081 | +0.008276 | +0.007449 | 1/0/0 |
| SWaT | Full history, 1,920 budget − Native, 1,920 budget | -0.001109 | -0.003883 | -0.000371 | -0.002635 | 0/0/1 |
| SWaT | Full history, 1,920 budget − Full history, 240 budget | -0.014210 | -0.014625 | -0.016475 | -0.014842 | 0/0/1 |
| SWaT | Native, 1,920 budget − Native, 240 budget | -0.006977 | -0.006660 | -0.007828 | -0.004758 | 0/0/1 |
| SWaT | Full history, 1,920 budget − Official TimeRadar | -0.019417 | -0.015603 | -0.022239 | -0.014197 | 0/0/1 |
| SWaT | Full history, 240 budget − Official TimeRadar | -0.005207 | -0.000978 | -0.005765 | +0.000646 | 0/0/1 |
| SWaT | Full history, 240 budget − Own-variable history, 240 budget | -0.001990 | -0.001382 | -0.003537 | -0.001298 | 0/0/1 |
| SWaT | Full history, 240 budget − Fine-scale history, 240 budget | -0.000774 | -0.000397 | -0.000703 | -0.001133 | 0/0/1 |
| SWaT | Full history, 1,920 budget − Own-variable history, 1,920 budget | -0.002453 | -0.006652 | -0.010115 | -0.012055 | 0/0/1 |
| SWaT | Full history, 1,920 budget − Fine-scale history, 1,920 budget | -0.001199 | -0.001501 | -0.002230 | -0.000291 | 0/0/1 |
| SWaT | Own-variable history, 1,920 budget − Own-variable history, 240 budget | -0.013748 | -0.009355 | -0.009896 | -0.004085 | 0/0/1 |
| SWaT | Fine-scale history, 1,920 budget − Fine-scale history, 240 budget | -0.013785 | -0.013520 | -0.014947 | -0.015684 | 0/0/1 |
| SWaT | History advantage over Native, 1,920 − History advantage over Native, 240 | -0.007233 | -0.007964 | -0.008647 | -0.010084 | 0/0/1 |
| SWaT | History advantage over Own-variable history, 1,920 − History advantage over Own-variable history, 240 | -0.000462 | -0.005270 | -0.006579 | -0.010757 | 0/0/1 |
| SWaT | History advantage over Fine-scale history, 1,920 − History advantage over Fine-scale history, 240 | -0.000425 | -0.001104 | -0.001527 | +0.000841 | 0/0/1 |
| SMD | Full history, 240 budget − Native, 240 budget | +0.002387 | +0.004609 | +0.003300 | +0.003631 | 16/0/12 |
| SMD | Full history, 1,920 budget − Native, 1,920 budget | +0.015469 | +0.012250 | +0.012024 | +0.010144 | 20/0/8 |
| SMD | Full history, 1,920 budget − Full history, 240 budget | +0.013486 | +0.017562 | +0.024436 | +0.016294 | 20/0/8 |
| SMD | Native, 1,920 budget − Native, 240 budget | +0.000404 | +0.009921 | +0.015712 | +0.009782 | 18/0/10 |
| SMD | Full history, 1,920 budget − Official TimeRadar | +0.018513 | +0.026067 | +0.028319 | +0.021065 | 21/0/7 |
| SMD | Full history, 240 budget − Official TimeRadar | +0.005026 | +0.008505 | +0.003883 | +0.004770 | 21/0/7 |
| SMD | History advantage over Native, 1,920 − History advantage over Native, 240 | +0.013082 | +0.007641 | +0.008725 | +0.006513 | 18/0/10 |

## Isolated Z contrasts from public score slices

This panel compares frozen source weights on the same numeric input footprints.

| Domain | Contrast | AP | ROC-AUC | VUS-PR | VUS-ROC | AP W/T/L |
| --- | --- | --- | --- | --- | --- | --- |
| PSM | Full history, 240 budget − Native, 240 budget | +0.003399 | +0.001981 | -0.001099 | -0.002375 | 1/0/0 |
| PSM | Full history, 1,920 budget − Native, 1,920 budget | -0.006277 | +0.006677 | +0.000722 | +0.019577 | 0/0/1 |
| PSM | Full history, 1,920 budget − Full history, 240 budget | -0.009496 | +0.000417 | +0.011443 | +0.030982 | 0/0/1 |
| PSM | Native, 1,920 budget − Native, 240 budget | +0.000180 | -0.004280 | +0.009623 | +0.009030 | 1/0/0 |
| PSM | History advantage over Native, 1,920 − History advantage over Native, 240 | -0.009676 | +0.004696 | +0.001821 | +0.021952 | 0/0/1 |
| SWaT | Full history, 240 budget − Native, 240 budget | +0.002701 | +0.004180 | +0.007586 | +0.005809 | 1/0/0 |
| SWaT | Full history, 1,920 budget − Native, 1,920 budget | -0.000204 | +0.000533 | +0.001122 | +0.004372 | 0/0/1 |
| SWaT | Full history, 1,920 budget − Full history, 240 budget | -0.005298 | -0.006653 | -0.015199 | -0.006228 | 0/0/1 |
| SWaT | Native, 1,920 budget − Native, 240 budget | -0.002393 | -0.003006 | -0.008735 | -0.004791 | 0/0/1 |
| SWaT | History advantage over Native, 1,920 − History advantage over Native, 240 | -0.002905 | -0.003647 | -0.006464 | -0.001437 | 0/0/1 |
| SMD | Full history, 240 budget − Native, 240 budget | +0.001393 | +0.001738 | +0.002274 | +0.001740 | 15/0/13 |
| SMD | Full history, 1,920 budget − Native, 1,920 budget | -0.000365 | +0.001721 | -0.005395 | +0.000759 | 17/0/11 |
| SMD | Full history, 1,920 budget − Full history, 240 budget | +0.008238 | +0.018206 | +0.019869 | +0.015351 | 20/0/8 |
| SMD | Native, 1,920 budget − Native, 240 budget | +0.009996 | +0.018224 | +0.027538 | +0.016333 | 19/0/9 |
| SMD | History advantage over Native, 1,920 − History advantage over Native, 240 | -0.001758 | -0.000018 | -0.007669 | -0.000981 | 14/0/14 |

## Source validation selection

| Fold | Arm | New updates | Selected step | Copy at 240 | Selected copy | Terminal copy |
| --- | --- | --- | --- | --- | --- | --- |
| tep_smd | Native | 1680 | 1920 | 0.933155 | 0.857730 | 0.857730 |
| tep_smd | Full history | 1680 | 1920 | 0.919520 | 0.836942 | 0.836942 |
| tep_smd | Own-variable history | 1680 | 1920 | 0.913004 | 0.831007 | 0.831007 |
| tep_smd | Fine-scale history | 1680 | 1920 | 0.919061 | 0.834900 | 0.834900 |
| tep_hai | Native | 1680 | 1920 | 0.584828 | 0.553132 | 0.553132 |
| tep_hai | Full history | 1680 | 1880 | 0.575587 | 0.550843 | 0.550929 |

## Fixed relative-shift and amplitude probes

| Domain | Arm | Budget | Paired ticks | Shift vs clean AUC | Amplitude vs clean AUC | Shift vs amplitude AUC |
| --- | --- | --- | --- | --- | --- | --- |
| PSM | Native | 240 | 192 | 0.499864 | 0.505832 | 0.494656 |
| PSM | Full history | 240 | 192 | 0.500136 | 0.506782 | 0.493869 |
| SWaT | Native | 240 | 160 | 0.500605 | 0.519180 | 0.482305 |
| SWaT | Full history | 240 | 160 | 0.501445 | 0.508281 | 0.492539 |
| PSM | Native | 1920 | 192 | 0.500922 | 0.507623 | 0.494141 |
| PSM | Full history | 1920 | 192 | 0.500461 | 0.511529 | 0.488797 |
| SWaT | Native | 1920 | 160 | 0.500469 | 0.522695 | 0.478555 |
| SWaT | Full history | 1920 | 160 | 0.499961 | 0.507148 | 0.494688 |
