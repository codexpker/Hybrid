In-progress development snapshot. Metrics use raw [0,1] units. Sample SD is across available complete training-seed results, not devices; one seed has NA SD. Exact seeds, permissions and device denominators remain in the CSV and companion statistics table. Use explicitly matched pair tables for differences.

| Dataset   | Method                                 | Setting            | permission                          | AP                  | ROC-AUC             | VUS-PR              | VUS-ROC             |
|:----------|:---------------------------------------|:-------------------|:------------------------------------|:--------------------|:--------------------|:--------------------|:--------------------|
| PSM       | MMA shared baseline (project protocol) | Z                  | Normal source + target scaler       | 0.443364 ± 0.002373 | 0.616284 ± 0.002217 | 0.483491 ± 0.002063 | 0.658798 ± 0.002002 |
| PSM       | Lag-aligned fractional masked          | Z                  | Normal source + target scaler       | 0.462511 ± 0.012391 | 0.636016 ± 0.013782 | 0.511043 ± 0.015943 | 0.680667 ± 0.014488 |
| SMD       | MMA shared baseline (project protocol) | Z                  | Normal source + target scaler       | 0.449978 ± NA       | 0.838207 ± NA       | 0.483116 ± NA       | 0.894891 ± NA       |
| SMD       | Lag-aligned fractional masked          | Z                  | Normal source + target scaler       | 0.450010 ± NA       | 0.859823 ± NA       | 0.511119 ± NA       | 0.901674 ± NA       |
| SWaT      | MMA shared baseline (project protocol) | Z                  | Normal source + target scaler       | 0.717977 ± 0.000750 | 0.815425 ± 0.001255 | 0.514748 ± 0.004310 | 0.705677 ± 0.001235 |
| SWaT      | Lag-aligned fractional masked          | Z                  | Normal source + target scaler       | 0.721864 ± 0.018491 | 0.824705 ± 0.002182 | 0.477989 ± 0.009666 | 0.680975 ± 0.002312 |
| PSM       | 4c working reference                   | Archived reference | Normal source + target scaler       | 0.458411 ± 0.017277 | 0.655512 ± 0.007822 | 0.493876 ± 0.013934 | 0.684474 ± 0.005458 |
| PSM       | CATCH                                  | Archived reference | Target normal training              | 0.437276 ± 0.008436 | 0.646114 ± 0.006077 | 0.527617 ± 0.008656 | 0.695567 ± 0.006674 |
| PSM       | DADA                                   | Archived reference | Official pretrained + target scaler | 0.396643 ± NA       | 0.604112 ± NA       | 0.440513 ± NA       | 0.651205 ± NA       |
| PSM       | LEFT                                   | Archived reference | Target normal training              | 0.577412 ± NA       | 0.775419 ± NA       | 0.574606 ± NA       | 0.784912 ± NA       |
| PSM       | Level deviation                        | Archived reference | Target normal statistics            | 0.439256 ± NA       | 0.653728 ± NA       | 0.448187 ± NA       | 0.655545 ± NA       |
| PSM       | PCA                                    | Archived reference | Target normal training              | 0.534686 ± NA       | 0.792039 ± NA       | 0.529244 ± NA       | 0.765728 ± NA       |
| PSM       | TimeRCD                                | Archived reference | Official pretrained + target scaler | 0.303209 ± NA       | 0.476468 ± NA       | 0.349912 ± NA       | 0.532348 ± NA       |
| PSM       | TimeRadar (official pretrained)        | Archived reference | Official pretrained + target scaler | 0.494071 ± NA       | 0.714661 ± NA       | 0.462378 ± NA       | 0.654056 ± NA       |
| SMD       | 4c working reference                   | Archived reference | Normal source + target scaler       | 0.252454 ± 0.017094 | 0.799513 ± 0.009363 | 0.303018 ± 0.019069 | 0.857742 ± 0.009033 |
| SMD       | DADA                                   | Archived reference | Official pretrained + target scaler | 0.415220 ± NA       | 0.850334 ± NA       | 0.475637 ± NA       | 0.898659 ± NA       |
| SMD       | LEFT                                   | Archived reference | Target normal training              | 0.499277 ± NA       | 0.877592 ± NA       | 0.542618 ± NA       | 0.917325 ± NA       |
| SMD       | Level deviation                        | Archived reference | Target normal statistics            | 0.422062 ± NA       | 0.789872 ± NA       | 0.420655 ± NA       | 0.854446 ± NA       |
| SMD       | TimeRCD                                | Archived reference | Official pretrained + target scaler | 0.474035 ± NA       | 0.859204 ± NA       | 0.516894 ± NA       | 0.909403 ± NA       |
| SMD       | TimeRadar (official pretrained)        | Archived reference | Official pretrained + target scaler | 0.445019 ± NA       | 0.811898 ± NA       | 0.467439 ± NA       | 0.868794 ± NA       |
| SWaT      | 4c working reference                   | Archived reference | Normal source + target scaler       | 0.691880 ± 0.002585 | 0.809369 ± 0.000500 | 0.548734 ± 0.008604 | 0.703238 ± 0.002533 |
| SWaT      | DADA                                   | Archived reference | Official pretrained + target scaler | 0.507774 ± NA       | 0.799337 ± NA       | 0.434901 ± NA       | 0.764781 ± NA       |
| SWaT      | LEFT                                   | Archived reference | Target normal training              | 0.543882 ± NA       | 0.820670 ± NA       | 0.534722 ± NA       | 0.809097 ± NA       |
| SWaT      | Level deviation                        | Archived reference | Target normal statistics            | 0.744804 ± NA       | 0.831599 ± NA       | 0.464239 ± NA       | 0.643780 ± NA       |
| SWaT      | TimeRCD                                | Archived reference | Official pretrained + target scaler | 0.217393 ± NA       | 0.676516 ± NA       | 0.208880 ± NA       | 0.640861 ± NA       |
| SWaT      | TimeRadar (official pretrained)        | Archived reference | Official pretrained + target scaler | 0.734178 ± NA       | 0.839639 ± NA       | 0.475467 ± NA       | 0.671378 ± NA       |
