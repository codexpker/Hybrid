# Public detection, target use and mechanism

## Public common grid

Project and official TimeRadar scores are causal at the W100 endpoint. LEFT and CATCH use target-normal training and offline window context. DADA uses offline W100 and a full normal-training scaler; TimeRCD uses offline W5000 and FIT-only scaling. PCA and level deviation use target normal statistics. All development rows use seed 2025. CATCH is the mean of three archived seeds on PSM. Missing compatible baselines are NA. The metric CSV lists each external row with its actual permissions.

| Detector | Use | PSM AP | PSM ROC-AUC | SWaT AP | SWaT ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Full model | Z | 0.454884 | 0.717942 | 0.738883 | 0.843418 |
| Matched TimeRadar, constant history | Z | 0.465988 | 0.715904 | 0.721198 | 0.833369 |
| Full structure, copy-only training | Z | 0.461209 | 0.718325 | 0.738428 | 0.843314 |
| Official TimeRadar V | archive | 0.494071 | 0.714661 | 0.734178 | 0.839639 |
| Archived native continuation, native V | archive | 0.492870 | 0.717044 | 0.722847 | 0.834580 |
| Archived history, native V | archive | 0.495524 | 0.719034 | 0.728971 | 0.838661 |
| LEFT | archive | 0.577412 | 0.775419 | 0.543882 | 0.820670 |
| CATCH | archive | 0.437276 | 0.646114 | NA | NA |
| PCA | archive | 0.534686 | 0.792039 | NA | NA |
| DADA | archive | 0.396643 | 0.604112 | 0.507774 | 0.799337 |
| TimeRCD | archive | 0.303209 | 0.476468 | 0.217393 | 0.676516 |
| Level deviation | archive | 0.439256 | 0.653728 | 0.744804 | 0.831599 |

| Detector | Use | PSM VUS-PR | PSM VUS-ROC | SWaT VUS-PR | SWaT VUS-ROC |
| --- | --- | --- | --- | --- | --- |
| Full model | Z | 0.452028 | 0.661059 | 0.484196 | 0.688350 |
| Matched TimeRadar, constant history | Z | 0.457956 | 0.664754 | 0.461070 | 0.664755 |
| Full structure, copy-only training | Z | 0.455337 | 0.661593 | 0.481668 | 0.687345 |
| Official TimeRadar V | archive | 0.462378 | 0.654056 | 0.475467 | 0.671378 |
| Archived native continuation, native V | archive | 0.469319 | 0.661607 | 0.461426 | 0.664574 |
| Archived history, native V | archive | 0.468786 | 0.658618 | 0.469702 | 0.672024 |
| LEFT | archive | 0.574606 | 0.784912 | 0.534722 | 0.809097 |
| CATCH | archive | 0.527617 | 0.695567 | NA | NA |
| PCA | archive | 0.529244 | 0.765728 | NA | NA |
| DADA | archive | 0.440513 | 0.651205 | 0.434901 | 0.764781 |
| TimeRCD | archive | 0.349912 | 0.532348 | 0.208880 | 0.640861 |
| Level deviation | archive | 0.448187 | 0.655545 | 0.464239 | 0.643780 |

## Isolated QUERY

All comparisons below use frozen source calibration.

| Detector | Use | PSM AP | PSM ROC-AUC | SWaT AP | SWaT ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Full model | Z | 0.429132 | 0.708229 | 0.795679 | 0.860100 |
| Full model | U | 0.431287 | 0.708288 | 0.795578 | 0.860032 |
| Full model | F | 0.481993 | 0.717593 | 0.789627 | 0.851662 |
| Full model | Normal support continuation | 0.441577 | 0.710152 | 0.795795 | 0.860244 |
| Matched TimeRadar, constant history | Z | 0.450093 | 0.703217 | 0.784657 | 0.850724 |
| Matched TimeRadar, constant history | U | 0.454409 | 0.704526 | 0.784468 | 0.850880 |
| Matched TimeRadar, constant history | F | 0.493405 | 0.709734 | 0.784899 | 0.849335 |
| Full structure, copy-only training | Z | 0.437392 | 0.708944 | 0.795132 | 0.859784 |
| Official start, initial history | F | 0.443327 | 0.697501 | 0.798107 | 0.850913 |

| Detector | Use | PSM VUS-PR | PSM VUS-ROC | SWaT VUS-PR | SWaT VUS-ROC |
| --- | --- | --- | --- | --- | --- |
| Full model | Z | 0.429092 | 0.633462 | 0.577987 | 0.715078 |
| Full model | U | 0.429945 | 0.633320 | 0.577253 | 0.714856 |
| Full model | F | 0.451409 | 0.642085 | 0.566477 | 0.704144 |
| Full model | Normal support continuation | 0.435280 | 0.634257 | 0.578165 | 0.715937 |
| Matched TimeRadar, constant history | Z | 0.436570 | 0.635180 | 0.556484 | 0.697209 |
| Matched TimeRadar, constant history | U | 0.438982 | 0.635831 | 0.556311 | 0.697359 |
| Matched TimeRadar, constant history | F | 0.456560 | 0.635434 | 0.547622 | 0.691032 |
| Full structure, copy-only training | Z | 0.433455 | 0.634618 | 0.574458 | 0.712904 |
| Official start, initial history | F | 0.434849 | 0.619963 | 0.605722 | 0.738753 |

## Matched differences

| Domain | Comparison | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- | --- |
| PSM | Full model Z − Matched TimeRadar, constant history Z | -0.020961 | +0.005012 | -0.007477 | -0.001718 |
| PSM | Full model Z − Full structure, copy-only training Z | -0.008260 | -0.000715 | -0.004363 | -0.001156 |
| PSM | Full model U − Full model Z | +0.002155 | +0.000059 | +0.000853 | -0.000142 |
| PSM | Full model U − Matched TimeRadar, constant history U | -0.023122 | +0.003762 | -0.009036 | -0.002511 |
| PSM | Full model F − Full model Z | +0.052860 | +0.009365 | +0.022316 | +0.008623 |
| PSM | Full model F − Matched TimeRadar, constant history F | -0.011412 | +0.007859 | -0.005151 | +0.006650 |
| PSM | Full model F − Full model normal | +0.040415 | +0.007441 | +0.016129 | +0.007827 |
| PSM | Full model F − Official start, initial history F | +0.038666 | +0.020092 | +0.016560 | +0.022122 |
| SWaT | Full model Z − Matched TimeRadar, constant history Z | +0.011022 | +0.009376 | +0.021503 | +0.017869 |
| SWaT | Full model Z − Full structure, copy-only training Z | +0.000546 | +0.000316 | +0.003530 | +0.002173 |
| SWaT | Full model U − Full model Z | -0.000100 | -0.000068 | -0.000735 | -0.000222 |
| SWaT | Full model U − Matched TimeRadar, constant history U | +0.011111 | +0.009152 | +0.020941 | +0.017497 |
| SWaT | Full model F − Full model Z | -0.006051 | -0.008438 | -0.011510 | -0.010934 |
| SWaT | Full model F − Matched TimeRadar, constant history F | +0.004728 | +0.002327 | +0.018855 | +0.013112 |
| SWaT | Full model F − Full model normal | -0.006168 | -0.008581 | -0.011689 | -0.011793 |
| SWaT | Full model F − Official start, initial history F | -0.008480 | +0.000749 | -0.039246 | -0.034609 |

## Fixed source SELECT edits

| Model | Split vs clean AUC | Common vs clean AUC | Split vs common AUC | Paired score difference | Split wins / windows |
| --- | --- | --- | --- | --- | --- |
| Full model | 0.483398 | 0.482910 | 0.498291 | -0.000034 | 18/32 |
| Matched TimeRadar, constant history | 0.490723 | 0.489746 | 0.499756 | -0.000038 | 19/32 |
| Full structure, copy-only training | 0.481445 | 0.480469 | 0.499756 | -0.000041 | 15/32 |
