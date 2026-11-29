# TimeRadar history-context results

## Public comparison on shared score ticks

| Method | PSM AP | PSM ROC-AUC | SWaT AP | SWaT ROC-AUC | SMD AP | SMD ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| History-conditioned TimeRadar | 0.495524 | 0.719034 | 0.728971 | 0.838661 | 0.450046 | 0.820403 |
| Matched native TimeRadar continuation | 0.492870 | 0.717044 | 0.722847 | 0.834580 | 0.447659 | 0.815794 |
| Official TimeRadar | 0.494071 | 0.714661 | 0.734178 | 0.839639 | 0.445019 | 0.811898 |
| DADA | 0.396643 | 0.604112 | 0.507774 | 0.799337 | 0.415220 | 0.850334 |
| TimeRCD (FIT-only statistics) | 0.303209 | 0.476468 | 0.217393 | 0.676516 | 0.474035 | 0.859204 |
| LEFT (target-normal training) | 0.577412 | 0.775419 | 0.543882 | 0.820670 | 0.499277 | 0.877592 |
| CATCH | 0.437276 ± 0.008436 | 0.646114 ± 0.006077 | NA | NA | NA | NA |
| PCA residual | 0.534686 | 0.792039 | NA | NA | NA | NA |
| Level deviation | 0.439256 | 0.653728 | 0.744804 | 0.831599 | 0.422062 | 0.789872 |

| Method | PSM VUS-PR | PSM VUS-ROC | SWaT VUS-PR | SWaT VUS-ROC | SMD VUS-PR | SMD VUS-ROC |
| --- | --- | --- | --- | --- | --- | --- |
| History-conditioned TimeRadar | 0.468786 | 0.658618 | 0.469702 | 0.672024 | 0.471322 | 0.873564 |
| Matched native TimeRadar continuation | 0.469319 | 0.661607 | 0.461426 | 0.664574 | 0.468022 | 0.869933 |
| Official TimeRadar | 0.462378 | 0.654056 | 0.475467 | 0.671378 | 0.467439 | 0.868794 |
| DADA | 0.440513 | 0.651205 | 0.434901 | 0.764781 | 0.475637 | 0.898659 |
| TimeRCD (FIT-only statistics) | 0.349912 | 0.532348 | 0.208880 | 0.640861 | 0.516894 | 0.909403 |
| LEFT (target-normal training) | 0.574606 | 0.784912 | 0.534722 | 0.809097 | 0.542618 | 0.917325 |
| CATCH | 0.527617 ± 0.008656 | 0.695567 ± 0.006674 | NA | NA | NA | NA |
| PCA residual | 0.529244 | 0.765728 | NA | NA | NA | NA |
| Level deviation | 0.448187 | 0.655545 | 0.464239 | 0.643780 | 0.420655 | 0.854446 |

## Full legal causal endpoint panel

**PSM**

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| History-conditioned TimeRadar | 0.495524 | 0.719034 | 0.468786 | 0.658618 |
| Matched native TimeRadar continuation | 0.492870 | 0.717044 | 0.469319 | 0.661607 |
| Official TimeRadar | 0.494071 | 0.714661 | 0.462378 | 0.654056 |

**SWaT**

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| History-conditioned TimeRadar | 0.728971 | 0.838661 | 0.469702 | 0.672024 |
| Matched native TimeRadar continuation | 0.722847 | 0.834580 | 0.461426 | 0.664574 |
| Official TimeRadar | 0.734178 | 0.839639 | 0.475467 | 0.671378 |

**SMD**

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| History-conditioned TimeRadar | 0.449464 | 0.820134 | 0.470316 | 0.873268 |
| Matched native TimeRadar continuation | 0.447100 | 0.815554 | 0.467204 | 0.869674 |
| Official TimeRadar | 0.444451 | 0.811637 | 0.466552 | 0.868497 |

## SMD full QUERY Z/U (28 machines)

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| Native Z | 0.508680 | 0.823137 | 0.522723 | 0.876205 |
| History Z | 0.510073 | 0.824876 | 0.524997 | 0.877945 |
| Native U | 0.529291 | 0.852211 | 0.564969 | 0.904697 |
| History joint U | 0.530701 | 0.853777 | 0.570570 | 0.905646 |
| History frozen U | 0.527584 | 0.850863 | 0.560903 | 0.902626 |

## Few-shot results and exact-axis Z/U references

**PSM**

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| Native Z | 0.491406 | 0.709107 | 0.457245 | 0.635653 |
| History Z | 0.494804 | 0.711088 | 0.456147 | 0.633278 |
| Native U | 0.478992 | 0.704771 | 0.470963 | 0.661983 |
| History joint U | 0.445443 | 0.693170 | 0.450203 | 0.671977 |
| History frozen U | 0.479989 | 0.706731 | 0.476365 | 0.672431 |
| Native F | 0.490911 | 0.709871 | 0.445992 | 0.657114 |
| History F | 0.414480 | 0.699875 | 0.405909 | 0.596017 |
| History F without project source training | 0.500383 | 0.706939 | 0.432083 | 0.594296 |
| History normal support only | 0.489766 | 0.705545 | 0.464848 | 0.653762 |

**SWaT**

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| Native Z | 0.784892 | 0.851313 | 0.555679 | 0.696760 |
| History Z | 0.787593 | 0.855493 | 0.563266 | 0.702569 |
| Native U | 0.752374 | 0.846517 | 0.621046 | 0.797047 |
| History joint U | 0.756319 | 0.849155 | 0.627997 | 0.794651 |
| History frozen U | 0.759666 | 0.849667 | 0.612149 | 0.772340 |
| Native F | 0.785673 | 0.864714 | 0.570619 | 0.729388 |
| History F | 0.207556 | 0.682016 | 0.212370 | 0.612702 |
| History F without project source training | 0.189456 | 0.631232 | 0.193316 | 0.532711 |
| History normal support only | 0.786659 | 0.856745 | 0.573390 | 0.711603 |

**SMD**

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| Native Z | 0.531855 | 0.801745 | 0.485793 | 0.842170 |
| History Z | 0.535378 | 0.798026 | 0.491838 | 0.842160 |
| Native U | 0.579028 | 0.838997 | 0.573450 | 0.885017 |
| History joint U | 0.591246 | 0.846517 | 0.605050 | 0.892557 |
| History frozen U | 0.579185 | 0.839373 | 0.570898 | 0.885383 |
| Native F | 0.482435 | 0.810085 | 0.442484 | 0.822987 |
| History F | 0.390505 | 0.675853 | 0.342528 | 0.710838 |
| History F without project source training | 0.425551 | 0.729163 | 0.389340 | 0.756812 |

## Few-shot paired changes

| Dataset | Comparison | AP | ROC-AUC | VUS-PR | VUS-ROC | AP W/T/L |
| --- | --- | --- | --- | --- | --- | --- |
| PSM | History F − Native F | -0.076430 | -0.009996 | -0.040082 | -0.061097 | 0/0/1 |
| PSM | History F − History F without project source training | -0.085902 | -0.007065 | -0.026174 | +0.001721 | 0/0/1 |
| PSM | History F − History Z | -0.080324 | -0.011213 | -0.050237 | -0.037261 | 0/0/1 |
| PSM | History F − History frozen U | -0.065509 | -0.006856 | -0.070456 | -0.076415 | 0/0/1 |
| PSM | History F − History normal support only | -0.075285 | -0.005671 | -0.058938 | -0.057745 | 0/0/1 |
| PSM | Native F − Native Z | -0.000495 | +0.000764 | -0.011254 | +0.021461 | 0/0/1 |
| SWaT | History F − Native F | -0.578117 | -0.182698 | -0.358248 | -0.116686 | 0/0/1 |
| SWaT | History F − History F without project source training | +0.018100 | +0.050784 | +0.019054 | +0.079991 | 1/0/0 |
| SWaT | History F − History Z | -0.580036 | -0.173477 | -0.350895 | -0.089867 | 0/0/1 |
| SWaT | History F − History frozen U | -0.552109 | -0.167651 | -0.399779 | -0.159638 | 0/0/1 |
| SWaT | History F − History normal support only | -0.579103 | -0.174729 | -0.361020 | -0.098901 | 0/0/1 |
| SWaT | Native F − Native Z | +0.000781 | +0.013401 | +0.014939 | +0.032628 | 1/0/0 |
| SMD | History F − Native F | -0.091930 | -0.134232 | -0.099956 | -0.112150 | 2/0/8 |
| SMD | History F − History F without project source training | -0.035046 | -0.053311 | -0.046812 | -0.045974 | 3/0/7 |
| SMD | History F − History Z | -0.144873 | -0.122173 | -0.149310 | -0.131322 | 0/0/10 |
| SMD | History F − History frozen U | -0.188680 | -0.163520 | -0.228370 | -0.174545 | 0/0/10 |
| SMD | Native F − Native Z | -0.049420 | +0.008340 | -0.043308 | -0.019183 | 2/0/8 |

## Structural Z controls

**PSM**

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| History-conditioned TimeRadar | 0.495524 | 0.719034 | 0.468786 | 0.658618 |
| Matched native TimeRadar continuation | 0.492870 | 0.717044 | 0.469319 | 0.661607 |
| Own-variable historical context | 0.492784 | 0.718351 | 0.466855 | 0.657471 |
| Fine-scale historical context | 0.494841 | 0.718722 | 0.468776 | 0.658535 |

**SWaT**

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| History-conditioned TimeRadar | 0.728971 | 0.838661 | 0.469702 | 0.672024 |
| Matched native TimeRadar continuation | 0.722847 | 0.834580 | 0.461426 | 0.664574 |
| Own-variable historical context | 0.730962 | 0.840043 | 0.473239 | 0.673322 |
| Fine-scale historical context | 0.729745 | 0.839058 | 0.470405 | 0.673156 |

## Structural paired changes

| Dataset | Comparison | AP | ROC-AUC | VUS-PR | VUS-ROC | AP W/T/L |
| --- | --- | --- | --- | --- | --- | --- |
| PSM | History-conditioned TimeRadar − Own-variable historical context | +0.002740 | +0.000683 | +0.001931 | +0.001147 | 1/0/0 |
| PSM | History-conditioned TimeRadar − Fine-scale historical context | +0.000682 | +0.000312 | +0.000010 | +0.000083 | 1/0/0 |
| PSM | History-conditioned TimeRadar − Matched native TimeRadar continuation | +0.002653 | +0.001990 | -0.000533 | -0.002989 | 1/0/0 |
| PSM | Own-variable historical context − Matched native TimeRadar continuation | -0.000087 | +0.001307 | -0.002464 | -0.004136 | 0/0/1 |
| PSM | Fine-scale historical context − Matched native TimeRadar continuation | +0.001971 | +0.001678 | -0.000543 | -0.003072 | 1/0/0 |
| SWaT | History-conditioned TimeRadar − Own-variable historical context | -0.001990 | -0.001382 | -0.003537 | -0.001298 | 0/0/1 |
| SWaT | History-conditioned TimeRadar − Fine-scale historical context | -0.000774 | -0.000397 | -0.000703 | -0.001133 | 0/0/1 |
| SWaT | History-conditioned TimeRadar − Matched native TimeRadar continuation | +0.006124 | +0.004081 | +0.008276 | +0.007449 | 1/0/0 |
| SWaT | Own-variable historical context − Matched native TimeRadar continuation | +0.008114 | +0.005463 | +0.011813 | +0.008748 | 1/0/0 |
| SWaT | Fine-scale historical context − Matched native TimeRadar continuation | +0.006898 | +0.004478 | +0.008979 | +0.008582 | 1/0/0 |

## Fixed relative-shift sensitivity

| Dataset | Method | Paired ticks | Shift vs clean AUC | Amplitude vs clean AUC | Shift vs amplitude AUC |
| --- | --- | --- | --- | --- | --- |
| PSM | Matched native TimeRadar continuation | 192 | 0.499864 | 0.505832 | 0.494656 |
| PSM | History-conditioned TimeRadar | 192 | 0.500136 | 0.506782 | 0.493869 |
| SWaT | Matched native TimeRadar continuation | 160 | 0.500605 | 0.519180 | 0.482305 |
| SWaT | History-conditioned TimeRadar | 160 | 0.501445 | 0.508281 | 0.492539 |
