# Same-state peer innovation and conditional uncertainty

Raw units. Mean ± sample SD across three network seeds, after equal within-seed aggregation across all 28 SMD machines or the same ten F-eligible machines. PSM and SWaT each contribute one record per seed. Fixed or single archived assets have no seed SD. Unavailable coverage is NA. All receiver scores are released at the block endpoint.

## 1. Public detection — AP

| Panel / rights                                    | Detector                            | PSM               | SWaT              | SMD               |
|:--------------------------------------------------|:------------------------------------|:------------------|:------------------|:------------------|
| Official / normal scaler                          | TimeRadar                           | 0.49407           | 0.73418           | 0.44502           |
| Official / full normal scaler, W100 retrospective | DADA                                | 0.39664           | 0.50777           | 0.41522           |
| Official / FIT scaler, W5000                      | TimeRCD                             | 0.30321           | 0.21739           | 0.47404           |
| Target normal / normal prefix, W192 retrospective | LEFT                                | 0.57741           | 0.54388           | 0.49928           |
| Target normal / FIT scaler, W192 retrospective    | CATCH                               | 0.43728 ± 0.00844 | NA                | NA                |
| Target normal / FIT scaler                        | PCA                                 | 0.53469           | NA                | NA                |
| Normal prefix statistics                          | Level deviation                     | 0.43926           | 0.74480           | 0.42206           |
| Normal source reference / target scaler           | Constrained persistence             | 0.39170           | 0.73076           | 0.17319           |
| Normal sources / target scaler                    | Prior operating state               | 0.37630 ± 0.00712 | 0.72539 ± 0.00105 | 0.25715 ± 0.01092 |
| Normal sources / target scaler                    | Original receiver                   | 0.36483 ± 0.01256 | 0.72332 ± 0.00368 | 0.11861 ± 0.01186 |
| Normal sources / target scaler                    | Directional projected-mean receiver | 0.36052 ± 0.00645 | 0.73147 ± 0.00090 | 0.19473 ± 0.01408 |
| Normal sources / target scaler                    | Same-state conditional receiver     | 0.45828 ± 0.00881 | 0.73124 ± 0.00063 | 0.28433 ± 0.00659 |

## 1. Public detection — ROC-AUC

| Panel / rights                                    | Detector                            | PSM               | SWaT              | SMD               |
|:--------------------------------------------------|:------------------------------------|:------------------|:------------------|:------------------|
| Official / normal scaler                          | TimeRadar                           | 0.71466           | 0.83964           | 0.81190           |
| Official / full normal scaler, W100 retrospective | DADA                                | 0.60411           | 0.79934           | 0.85033           |
| Official / FIT scaler, W5000                      | TimeRCD                             | 0.47647           | 0.67652           | 0.85920           |
| Target normal / normal prefix, W192 retrospective | LEFT                                | 0.77542           | 0.82067           | 0.87759           |
| Target normal / FIT scaler, W192 retrospective    | CATCH                               | 0.64611 ± 0.00608 | NA                | NA                |
| Target normal / FIT scaler                        | PCA                                 | 0.79204           | NA                | NA                |
| Normal prefix statistics                          | Level deviation                     | 0.65373           | 0.83160           | 0.78987           |
| Normal source reference / target scaler           | Constrained persistence             | 0.61317           | 0.82804           | 0.76957           |
| Normal sources / target scaler                    | Prior operating state               | 0.61153 ± 0.00759 | 0.82921 ± 0.00083 | 0.76867 ± 0.00660 |
| Normal sources / target scaler                    | Original receiver                   | 0.58524 ± 0.01135 | 0.82430 ± 0.00207 | 0.70453 ± 0.02655 |
| Normal sources / target scaler                    | Directional projected-mean receiver | 0.60917 ± 0.00434 | 0.82717 ± 0.00098 | 0.79418 ± 0.00712 |
| Normal sources / target scaler                    | Same-state conditional receiver     | 0.65426 ± 0.00443 | 0.83112 ± 0.00059 | 0.77516 ± 0.00567 |

## 1. Public detection — VUS-PR

| Panel / rights                                    | Detector                            | PSM               | SWaT              | SMD               |
|:--------------------------------------------------|:------------------------------------|:------------------|:------------------|:------------------|
| Official / normal scaler                          | TimeRadar                           | 0.46238           | 0.47547           | 0.46744           |
| Official / full normal scaler, W100 retrospective | DADA                                | 0.44051           | 0.43490           | 0.47564           |
| Official / FIT scaler, W5000                      | TimeRCD                             | 0.34991           | 0.20888           | 0.51689           |
| Target normal / normal prefix, W192 retrospective | LEFT                                | 0.57461           | 0.53472           | 0.54262           |
| Target normal / FIT scaler, W192 retrospective    | CATCH                               | 0.52762 ± 0.00866 | NA                | NA                |
| Target normal / FIT scaler                        | PCA                                 | 0.52924           | NA                | NA                |
| Normal prefix statistics                          | Level deviation                     | 0.44819           | 0.46424           | 0.42066           |
| Normal source reference / target scaler           | Constrained persistence             | 0.37051           | 0.60620           | 0.21423           |
| Normal sources / target scaler                    | Prior operating state               | 0.40857 ± 0.00701 | 0.59978 ± 0.00285 | 0.28634 ± 0.01153 |
| Normal sources / target scaler                    | Original receiver                   | 0.36827 ± 0.00930 | 0.63174 ± 0.00314 | 0.14832 ± 0.01180 |
| Normal sources / target scaler                    | Directional projected-mean receiver | 0.36843 ± 0.00294 | 0.62612 ± 0.00135 | 0.23574 ± 0.01280 |
| Normal sources / target scaler                    | Same-state conditional receiver     | 0.48630 ± 0.00810 | 0.62772 ± 0.00252 | 0.31823 ± 0.00330 |

## 1. Public detection — VUS-ROC

| Panel / rights                                    | Detector                            | PSM               | SWaT              | SMD               |
|:--------------------------------------------------|:------------------------------------|:------------------|:------------------|:------------------|
| Official / normal scaler                          | TimeRadar                           | 0.65406           | 0.67138           | 0.86879           |
| Official / full normal scaler, W100 retrospective | DADA                                | 0.65121           | 0.76478           | 0.89866           |
| Official / FIT scaler, W5000                      | TimeRCD                             | 0.53235           | 0.64086           | 0.90940           |
| Target normal / normal prefix, W192 retrospective | LEFT                                | 0.78491           | 0.80910           | 0.91732           |
| Target normal / FIT scaler, W192 retrospective    | CATCH                               | 0.69557 ± 0.00667 | NA                | NA                |
| Target normal / FIT scaler                        | PCA                                 | 0.76573           | NA                | NA                |
| Normal prefix statistics                          | Level deviation                     | 0.65555           | 0.64378           | 0.85445           |
| Normal source reference / target scaler           | Constrained persistence             | 0.59628           | 0.76387           | 0.81870           |
| Normal sources / target scaler                    | Prior operating state               | 0.63846 ± 0.00622 | 0.76150 ± 0.00235 | 0.84124 ± 0.00692 |
| Normal sources / target scaler                    | Original receiver                   | 0.59109 ± 0.01128 | 0.78397 ± 0.00405 | 0.77770 ± 0.01920 |
| Normal sources / target scaler                    | Directional projected-mean receiver | 0.60177 ± 0.00345 | 0.77802 ± 0.00266 | 0.83911 ± 0.00670 |
| Normal sources / target scaler                    | Same-state conditional receiver     | 0.68156 ± 0.00478 | 0.76137 ± 0.00093 | 0.84674 ± 0.00393 |

## 2. Isolated QUERY, all — AP

| Panel / rights   | Detector    | PSM               | SWaT              | SMD               |
|:-----------------|:------------|:------------------|:------------------|:------------------|
| all              | Z           | 0.47624 ± 0.01148 | 0.80397 ± 0.00060 | 0.32000 ± 0.01172 |
| all              | U           | 0.45136 ± 0.01252 | 0.80531 ± 0.00246 | 0.30668 ± 0.00381 |
| all              | replay      | 0.46769 ± 0.01621 | 0.80376 ± 0.00074 | 0.30451 ± 0.01816 |
| all              | ordinary32  | 0.45757 ± 0.02198 | 0.80732 ± 0.00188 | 0.28354 ± 0.02639 |
| all              | fixed_state | 0.45003 ± 0.01151 | 0.80342 ± 0.00157 | 0.30697 ± 0.00682 |

## 2. Isolated QUERY, all — ROC-AUC

| Panel / rights   | Detector    | PSM               | SWaT              | SMD               |
|:-----------------|:------------|:------------------|:------------------|:------------------|
| all              | Z           | 0.68894 ± 0.00239 | 0.87776 ± 0.00071 | 0.78696 ± 0.00596 |
| all              | U           | 0.68960 ± 0.01406 | 0.87684 ± 0.00059 | 0.77597 ± 0.00246 |
| all              | replay      | 0.68876 ± 0.01101 | 0.87722 ± 0.00050 | 0.78122 ± 0.00878 |
| all              | ordinary32  | 0.68417 ± 0.01383 | 0.87760 ± 0.00009 | 0.77326 ± 0.01330 |
| all              | fixed_state | 0.68678 ± 0.01072 | 0.87610 ± 0.00054 | 0.77506 ± 0.00298 |

## 2. Isolated QUERY, all — VUS-PR

| Panel / rights   | Detector    | PSM               | SWaT              | SMD               |
|:-----------------|:------------|:------------------|:------------------|:------------------|
| all              | Z           | 0.50682 ± 0.01143 | 0.74414 ± 0.00223 | 0.35484 ± 0.01084 |
| all              | U           | 0.48251 ± 0.01217 | 0.74585 ± 0.00157 | 0.34169 ± 0.00476 |
| all              | replay      | 0.49847 ± 0.01661 | 0.74311 ± 0.00181 | 0.33601 ± 0.02208 |
| all              | ordinary32  | 0.48829 ± 0.02239 | 0.74445 ± 0.00304 | 0.31355 ± 0.02968 |
| all              | fixed_state | 0.48088 ± 0.01171 | 0.74506 ± 0.00224 | 0.34129 ± 0.00622 |

## 2. Isolated QUERY, all — VUS-ROC

| Panel / rights   | Detector    | PSM               | SWaT              | SMD               |
|:-----------------|:------------|:------------------|:------------------|:------------------|
| all              | Z           | 0.71438 ± 0.00344 | 0.84748 ± 0.00070 | 0.85813 ± 0.00453 |
| all              | U           | 0.71510 ± 0.01312 | 0.84681 ± 0.00034 | 0.84840 ± 0.00317 |
| all              | replay      | 0.71408 ± 0.01094 | 0.84645 ± 0.00029 | 0.85413 ± 0.00704 |
| all              | ordinary32  | 0.70894 ± 0.01392 | 0.84718 ± 0.00063 | 0.84789 ± 0.01047 |
| all              | fixed_state | 0.71180 ± 0.01093 | 0.84708 ± 0.00067 | 0.84760 ± 0.00269 |

## 2. Isolated QUERY, eligible — AP

| Panel / rights   | Detector       | PSM               | SWaT              | SMD               |
|:-----------------|:---------------|:------------------|:------------------|:------------------|
| eligible         | Z              | 0.47624 ± 0.01148 | 0.80397 ± 0.00060 | 0.35765 ± 0.02289 |
| eligible         | U              | 0.45136 ± 0.01252 | 0.80531 ± 0.00246 | 0.34762 ± 0.01564 |
| eligible         | replay         | 0.46769 ± 0.01621 | 0.80376 ± 0.00074 | 0.33856 ± 0.03239 |
| eligible         | ordinary32     | 0.45757 ± 0.02198 | 0.80732 ± 0.00188 | 0.33342 ± 0.03936 |
| eligible         | fixed_state    | 0.45003 ± 0.01151 | 0.80342 ± 0.00157 | 0.34670 ± 0.02161 |
| eligible         | normal_support | 0.49989 ± 0.00402 | 0.80399 ± 0.00079 | 0.32138 ± 0.01320 |
| eligible         | F              | 0.49782 ± 0.01075 | 0.80468 ± 0.00066 | 0.32148 ± 0.00585 |
| eligible         | random_F       | 0.28537 ± 0.00720 | 0.81564 ± 0.00191 | 0.18104 ± 0.00606 |

## 2. Isolated QUERY, eligible — ROC-AUC

| Panel / rights   | Detector       | PSM               | SWaT              | SMD               |
|:-----------------|:---------------|:------------------|:------------------|:------------------|
| eligible         | Z              | 0.68894 ± 0.00239 | 0.87776 ± 0.00071 | 0.81065 ± 0.00615 |
| eligible         | U              | 0.68960 ± 0.01406 | 0.87684 ± 0.00059 | 0.80623 ± 0.00342 |
| eligible         | replay         | 0.68876 ± 0.01101 | 0.87722 ± 0.00050 | 0.79592 ± 0.01128 |
| eligible         | ordinary32     | 0.68417 ± 0.01383 | 0.87760 ± 0.00009 | 0.79240 ± 0.01248 |
| eligible         | fixed_state    | 0.68678 ± 0.01072 | 0.87610 ± 0.00054 | 0.80576 ± 0.00619 |
| eligible         | normal_support | 0.70896 ± 0.00722 | 0.87922 ± 0.00038 | 0.79463 ± 0.00754 |
| eligible         | F              | 0.71188 ± 0.00287 | 0.87919 ± 0.00028 | 0.79368 ± 0.00720 |
| eligible         | random_F       | 0.50451 ± 0.01051 | 0.87553 ± 0.00038 | 0.56686 ± 0.00674 |

## 2. Isolated QUERY, eligible — VUS-PR

| Panel / rights   | Detector       | PSM               | SWaT              | SMD               |
|:-----------------|:---------------|:------------------|:------------------|:------------------|
| eligible         | Z              | 0.50682 ± 0.01143 | 0.74414 ± 0.00223 | 0.40238 ± 0.02483 |
| eligible         | U              | 0.48251 ± 0.01217 | 0.74585 ± 0.00157 | 0.39094 ± 0.01626 |
| eligible         | replay         | 0.49847 ± 0.01661 | 0.74311 ± 0.00181 | 0.37669 ± 0.03944 |
| eligible         | ordinary32     | 0.48829 ± 0.02239 | 0.74445 ± 0.00304 | 0.37010 ± 0.04636 |
| eligible         | fixed_state    | 0.48088 ± 0.01171 | 0.74506 ± 0.00224 | 0.39163 ± 0.02432 |
| eligible         | normal_support | 0.53166 ± 0.00321 | 0.74728 ± 0.00168 | 0.35746 ± 0.01410 |
| eligible         | F              | 0.53030 ± 0.00999 | 0.75007 ± 0.00155 | 0.35336 ± 0.00102 |
| eligible         | random_F       | 0.30131 ± 0.00688 | 0.64513 ± 0.00745 | 0.18485 ± 0.00534 |

## 2. Isolated QUERY, eligible — VUS-ROC

| Panel / rights   | Detector       | PSM               | SWaT              | SMD               |
|:-----------------|:---------------|:------------------|:------------------|:------------------|
| eligible         | Z              | 0.71438 ± 0.00344 | 0.84748 ± 0.00070 | 0.88191 ± 0.00251 |
| eligible         | U              | 0.71510 ± 0.01312 | 0.84681 ± 0.00034 | 0.88074 ± 0.00156 |
| eligible         | replay         | 0.71408 ± 0.01094 | 0.84645 ± 0.00029 | 0.87520 ± 0.00706 |
| eligible         | ordinary32     | 0.70894 ± 0.01392 | 0.84718 ± 0.00063 | 0.87361 ± 0.00857 |
| eligible         | fixed_state    | 0.71180 ± 0.01093 | 0.84708 ± 0.00067 | 0.87861 ± 0.00290 |
| eligible         | normal_support | 0.73498 ± 0.00683 | 0.84977 ± 0.00064 | 0.87163 ± 0.00485 |
| eligible         | F              | 0.73803 ± 0.00320 | 0.85104 ± 0.00117 | 0.87398 ± 0.00543 |
| eligible         | random_F       | 0.48163 ± 0.00888 | 0.79307 ± 0.00736 | 0.68380 ± 0.00831 |

## 3. Matched detection ablations — AP

| Panel / rights          | Detector           | PSM               | SWaT              | SMD               |
|:------------------------|:-------------------|:------------------|:------------------|:------------------|
| Matched source training | coherent_full      | 0.45828 ± 0.00881 | 0.73124 ± 0.00063 | 0.28433 ± 0.00659 |
| Matched source training | coherent_origin    | 0.46059 ± 0.00772 | 0.73088 ± 0.00112 | 0.27906 ± 0.00355 |
| Matched source training | coherent_role_prec | 0.40726 ± 0.00327 | 0.73332 ± 0.00194 | 0.25355 ± 0.02193 |
| Matched source training | coherent_forced    | 0.41812 ± 0.00754 | 0.73101 ± 0.00064 | 0.23504 ± 0.00397 |
| Matched source training | coherent_time_repr | 0.46456 ± 0.00493 | 0.73154 ± 0.00224 | 0.27490 ± 0.01083 |
| Matched source training | coherent_time_prec | 0.50531 ± 0.01730 | 0.73791 ± 0.00092 | 0.30715 ± 0.01191 |
| Same weights            | no_peer_response   | 0.51182 ± 0.01243 | 0.73210 ± 0.00051 | 0.29843 ± 0.00403 |

## 3. Matched detection ablations — ROC-AUC

| Panel / rights          | Detector           | PSM               | SWaT              | SMD               |
|:------------------------|:-------------------|:------------------|:------------------|:------------------|
| Matched source training | coherent_full      | 0.65426 ± 0.00443 | 0.83112 ± 0.00059 | 0.77516 ± 0.00567 |
| Matched source training | coherent_origin    | 0.65534 ± 0.00538 | 0.83121 ± 0.00029 | 0.77499 ± 0.00816 |
| Matched source training | coherent_role_prec | 0.62442 ± 0.00078 | 0.83142 ± 0.00112 | 0.76604 ± 0.01633 |
| Matched source training | coherent_forced    | 0.64381 ± 0.01026 | 0.83674 ± 0.00050 | 0.75263 ± 0.00140 |
| Matched source training | coherent_time_repr | 0.65843 ± 0.00478 | 0.83185 ± 0.00096 | 0.76593 ± 0.00927 |
| Matched source training | coherent_time_prec | 0.69361 ± 0.01083 | 0.83145 ± 0.00056 | 0.78751 ± 0.00193 |
| Same weights            | no_peer_response   | 0.69494 ± 0.00831 | 0.83115 ± 0.00053 | 0.75999 ± 0.00425 |

## 3. Matched detection ablations — VUS-PR

| Panel / rights          | Detector           | PSM               | SWaT              | SMD               |
|:------------------------|:-------------------|:------------------|:------------------|:------------------|
| Matched source training | coherent_full      | 0.48630 ± 0.00810 | 0.62772 ± 0.00252 | 0.31823 ± 0.00330 |
| Matched source training | coherent_origin    | 0.48779 ± 0.00722 | 0.62763 ± 0.00312 | 0.31383 ± 0.00306 |
| Matched source training | coherent_role_prec | 0.43586 ± 0.00164 | 0.62820 ± 0.00370 | 0.28665 ± 0.02425 |
| Matched source training | coherent_forced    | 0.45317 ± 0.00728 | 0.62174 ± 0.00223 | 0.27387 ± 0.00421 |
| Matched source training | coherent_time_repr | 0.49039 ± 0.00550 | 0.62708 ± 0.00155 | 0.31140 ± 0.01126 |
| Matched source training | coherent_time_prec | 0.50717 ± 0.01523 | 0.46702 ± 0.00533 | 0.31344 ± 0.00703 |
| Same weights            | no_peer_response   | 0.54272 ± 0.01164 | 0.62700 ± 0.00186 | 0.30555 ± 0.00254 |

## 3. Matched detection ablations — VUS-ROC

| Panel / rights          | Detector           | PSM               | SWaT              | SMD               |
|:------------------------|:-------------------|:------------------|:------------------|:------------------|
| Matched source training | coherent_full      | 0.68156 ± 0.00478 | 0.76137 ± 0.00093 | 0.84674 ± 0.00393 |
| Matched source training | coherent_origin    | 0.68199 ± 0.00608 | 0.76151 ± 0.00089 | 0.84723 ± 0.00573 |
| Matched source training | coherent_role_prec | 0.65131 ± 0.00248 | 0.76112 ± 0.00183 | 0.84049 ± 0.01263 |
| Matched source training | coherent_forced    | 0.67534 ± 0.00950 | 0.77140 ± 0.00059 | 0.83046 ± 0.00196 |
| Matched source training | coherent_time_repr | 0.68417 ± 0.00344 | 0.76214 ± 0.00165 | 0.84084 ± 0.00682 |
| Matched source training | coherent_time_prec | 0.69717 ± 0.00927 | 0.64877 ± 0.00153 | 0.84943 ± 0.00178 |
| Same weights            | no_peer_response   | 0.72241 ± 0.00838 | 0.76098 ± 0.00064 | 0.83433 ± 0.00261 |

## Paired effects: public, all — AP

| Panel / rights   | Detector                               | PSM                | SWaT               | SMD                |
|:-----------------|:---------------------------------------|:-------------------|:-------------------|:-------------------|
| all              | coherent_full minus coherent_forced    | 0.04016 ± 0.00421  | 0.00023 ± 0.00123  | 0.04929 ± 0.01028  |
| all              | coherent_full minus coherent_origin    | -0.00231 ± 0.00210 | 0.00036 ± 0.00174  | 0.00527 ± 0.00579  |
| all              | coherent_full minus coherent_role_prec | 0.05103 ± 0.00608  | -0.00208 ± 0.00145 | 0.03078 ± 0.02669  |
| all              | coherent_full minus coherent_time_prec | -0.04702 ± 0.02412 | -0.00667 ± 0.00154 | -0.02282 ± 0.00669 |
| all              | coherent_full minus coherent_time_repr | -0.00628 ± 0.00389 | -0.00030 ± 0.00165 | 0.00943 ± 0.00453  |
| all              | coherent_full minus no_peer_response   | -0.05354 ± 0.00558 | -0.00086 ± 0.00012 | -0.01410 ± 0.01057 |
| all              | coherent_full minus old_directional    | 0.09777 ± 0.00946  | -0.00023 ± 0.00149 | 0.08960 ± 0.00806  |
| all              | coherent_full minus previous_state     | 0.08199 ± 0.00852  | 0.00585 ± 0.00168  | 0.02718 ± 0.01707  |

## Paired effects: public, all — ROC-AUC

| Panel / rights   | Detector                               | PSM                | SWaT               | SMD                |
|:-----------------|:---------------------------------------|:-------------------|:-------------------|:-------------------|
| all              | coherent_full minus coherent_forced    | 0.01045 ± 0.01138  | -0.00561 ± 0.00109 | 0.02253 ± 0.00706  |
| all              | coherent_full minus coherent_origin    | -0.00108 ± 0.00618 | -0.00008 ± 0.00059 | 0.00017 ± 0.00492  |
| all              | coherent_full minus coherent_role_prec | 0.02984 ± 0.00516  | -0.00030 ± 0.00077 | 0.00911 ± 0.01546  |
| all              | coherent_full minus coherent_time_prec | -0.03935 ± 0.01490 | -0.00033 ± 0.00051 | -0.01236 ± 0.00686 |
| all              | coherent_full minus coherent_time_repr | -0.00417 ± 0.00365 | -0.00072 ± 0.00059 | 0.00922 ± 0.00371  |
| all              | coherent_full minus no_peer_response   | -0.04068 ± 0.00644 | -0.00002 ± 0.00008 | 0.01516 ± 0.00183  |
| all              | coherent_full minus old_directional    | 0.04509 ± 0.00091  | 0.00395 ± 0.00129  | -0.01903 ± 0.00300 |
| all              | coherent_full minus previous_state     | 0.04273 ± 0.00393  | 0.00192 ± 0.00071  | 0.00649 ± 0.00906  |

## Paired effects: public, all — VUS-PR

| Panel / rights   | Detector                               | PSM                | SWaT               | SMD               |
|:-----------------|:---------------------------------------|:-------------------|:-------------------|:------------------|
| all              | coherent_full minus coherent_forced    | 0.03313 ± 0.00271  | 0.00598 ± 0.00423  | 0.04435 ± 0.00716 |
| all              | coherent_full minus coherent_origin    | -0.00150 ± 0.00238 | 0.00009 ± 0.00127  | 0.00440 ± 0.00478 |
| all              | coherent_full minus coherent_role_prec | 0.05043 ± 0.00762  | -0.00049 ± 0.00125 | 0.03157 ± 0.02667 |
| all              | coherent_full minus coherent_time_prec | -0.02087 ± 0.02181 | 0.16069 ± 0.00784  | 0.00479 ± 0.00485 |
| all              | coherent_full minus coherent_time_repr | -0.00410 ± 0.00306 | 0.00063 ± 0.00341  | 0.00683 ± 0.00814 |
| all              | coherent_full minus no_peer_response   | -0.05643 ± 0.00629 | 0.00072 ± 0.00163  | 0.01267 ± 0.00585 |
| all              | coherent_full minus old_directional    | 0.11787 ± 0.00731  | 0.00160 ± 0.00316  | 0.08249 ± 0.01000 |
| all              | coherent_full minus previous_state     | 0.07772 ± 0.00866  | 0.02793 ± 0.00322  | 0.03189 ± 0.01479 |

## Paired effects: public, all — VUS-ROC

| Panel / rights   | Detector                               | PSM                | SWaT               | SMD                |
|:-----------------|:---------------------------------------|:-------------------|:-------------------|:-------------------|
| all              | coherent_full minus coherent_forced    | 0.00622 ± 0.00960  | -0.01003 ± 0.00135 | 0.01628 ± 0.00588  |
| all              | coherent_full minus coherent_origin    | -0.00043 ± 0.00606 | -0.00014 ± 0.00016 | -0.00048 ± 0.00370 |
| all              | coherent_full minus coherent_role_prec | 0.03025 ± 0.00675  | 0.00024 ± 0.00100  | 0.00625 ± 0.01198  |
| all              | coherent_full minus coherent_time_prec | -0.01562 ± 0.01381 | 0.11260 ± 0.00245  | -0.00269 ± 0.00552 |
| all              | coherent_full minus coherent_time_repr | -0.00261 ± 0.00324 | -0.00077 ± 0.00115 | 0.00590 ± 0.00296  |
| all              | coherent_full minus no_peer_response   | -0.04085 ± 0.00478 | 0.00039 ± 0.00030  | 0.01241 ± 0.00133  |
| all              | coherent_full minus old_directional    | 0.07979 ± 0.00343  | -0.01666 ± 0.00346 | 0.00763 ± 0.00334  |
| all              | coherent_full minus previous_state     | 0.04310 ± 0.00182  | -0.00013 ± 0.00241 | 0.00550 ± 0.00911  |

## Paired effects: query, all — AP

| Panel / rights   | Detector            | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------|:-------------------|:-------------------|:-------------------|
| all              | U minus Z           | -0.02488 ± 0.00530 | 0.00133 ± 0.00280  | -0.01332 ± 0.01553 |
| all              | U minus fixed_state | 0.00133 ± 0.00287  | 0.00189 ± 0.00134  | -0.00029 ± 0.01033 |
| all              | U minus ordinary32  | -0.00621 ± 0.01444 | -0.00202 ± 0.00063 | 0.02314 ± 0.02270  |
| all              | U minus replay      | -0.01632 ± 0.00796 | 0.00155 ± 0.00175  | 0.00217 ± 0.01455  |
| all              | replay minus Z      | -0.00856 ± 0.01320 | -0.00021 ± 0.00123 | -0.01549 ± 0.02953 |

## Paired effects: query, all — ROC-AUC

| Panel / rights   | Detector            | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------|:-------------------|:-------------------|:-------------------|
| all              | U minus Z           | 0.00066 ± 0.01215  | -0.00092 ± 0.00069 | -0.01100 ± 0.00790 |
| all              | U minus fixed_state | 0.00282 ± 0.00337  | 0.00074 ± 0.00057  | 0.00091 ± 0.00459  |
| all              | U minus ordinary32  | 0.00543 ± 0.00590  | -0.00076 ± 0.00065 | 0.00270 ± 0.01096  |
| all              | U minus replay      | 0.00084 ± 0.00751  | -0.00038 ± 0.00010 | -0.00525 ± 0.00660 |
| all              | replay minus Z      | -0.00018 ± 0.00861 | -0.00054 ± 0.00069 | -0.00575 ± 0.01450 |

## Paired effects: query, all — VUS-PR

| Panel / rights   | Detector            | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------|:-------------------|:-------------------|:-------------------|
| all              | U minus Z           | -0.02431 ± 0.00506 | 0.00171 ± 0.00069  | -0.01315 ± 0.01560 |
| all              | U minus fixed_state | 0.00163 ± 0.00281  | 0.00079 ± 0.00212  | 0.00040 ± 0.01078  |
| all              | U minus ordinary32  | -0.00578 ± 0.01465 | 0.00140 ± 0.00239  | 0.02813 ± 0.02514  |
| all              | U minus replay      | -0.01595 ± 0.00823 | 0.00274 ± 0.00058  | 0.00568 ± 0.01769  |
| all              | replay minus Z      | -0.00836 ± 0.01328 | -0.00103 ± 0.00063 | -0.01883 ± 0.03257 |

## Paired effects: query, all — VUS-ROC

| Panel / rights   | Detector            | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------|:-------------------|:-------------------|:-------------------|
| all              | U minus Z           | 0.00072 ± 0.00969  | -0.00067 ± 0.00037 | -0.00973 ± 0.00634 |
| all              | U minus fixed_state | 0.00330 ± 0.00225  | -0.00026 ± 0.00043 | 0.00080 ± 0.00365  |
| all              | U minus ordinary32  | 0.00616 ± 0.00434  | -0.00036 ± 0.00096 | 0.00051 ± 0.00768  |
| all              | U minus replay      | 0.00102 ± 0.00540  | 0.00037 ± 0.00045  | -0.00573 ± 0.00453 |
| all              | replay minus Z      | -0.00030 ± 0.00780 | -0.00104 ± 0.00078 | -0.00400 ± 0.01085 |

## Paired effects: query, eligible — AP

| Panel / rights   | Detector               | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------|:-------------------|:-------------------|:-------------------|
| eligible         | F minus Z              | 0.02158 ± 0.01411  | 0.00071 ± 0.00042  | -0.03618 ± 0.02078 |
| eligible         | F minus normal_support | -0.00207 ± 0.00945 | 0.00069 ± 0.00138  | 0.00010 ± 0.00962  |
| eligible         | F minus random_F       | 0.21245 ± 0.01502  | -0.01096 ± 0.00167 | 0.14043 ± 0.00110  |
| eligible         | U minus Z              | -0.02488 ± 0.00530 | 0.00133 ± 0.00280  | -0.01003 ± 0.01464 |
| eligible         | U minus fixed_state    | 0.00133 ± 0.00287  | 0.00189 ± 0.00134  | 0.00092 ± 0.01458  |
| eligible         | U minus ordinary32     | -0.00621 ± 0.01444 | -0.00202 ± 0.00063 | 0.01420 ± 0.03640  |
| eligible         | U minus replay         | -0.01632 ± 0.00796 | 0.00155 ± 0.00175  | 0.00906 ± 0.02775  |
| eligible         | normal_support minus Z | 0.02364 ± 0.00776  | 0.00001 ± 0.00138  | -0.03627 ± 0.02892 |
| eligible         | replay minus Z         | -0.00856 ± 0.01320 | -0.00021 ± 0.00123 | -0.01909 ± 0.04224 |

## Paired effects: query, eligible — ROC-AUC

| Panel / rights   | Detector               | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------|:-------------------|:-------------------|:-------------------|
| eligible         | F minus Z              | 0.02294 ± 0.00321  | 0.00143 ± 0.00045  | -0.01697 ± 0.00431 |
| eligible         | F minus normal_support | 0.00292 ± 0.00697  | -0.00003 ± 0.00042 | -0.00095 ± 0.01005 |
| eligible         | F minus random_F       | 0.20738 ± 0.00794  | 0.00366 ± 0.00048  | 0.22683 ± 0.01319  |
| eligible         | U minus Z              | 0.00066 ± 0.01215  | -0.00092 ± 0.00069 | -0.00442 ± 0.00413 |
| eligible         | U minus fixed_state    | 0.00282 ± 0.00337  | 0.00074 ± 0.00057  | 0.00047 ± 0.00353  |
| eligible         | U minus ordinary32     | 0.00543 ± 0.00590  | -0.00076 ± 0.00065 | 0.01382 ± 0.01071  |
| eligible         | U minus replay         | 0.00084 ± 0.00751  | -0.00038 ± 0.00010 | 0.01030 ± 0.00902  |
| eligible         | normal_support minus Z | 0.02002 ± 0.00483  | 0.00146 ± 0.00083  | -0.01602 ± 0.00584 |
| eligible         | replay minus Z         | -0.00018 ± 0.00861 | -0.00054 ± 0.00069 | -0.01473 ± 0.01201 |

## Paired effects: query, eligible — VUS-PR

| Panel / rights   | Detector               | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------|:-------------------|:-------------------|:-------------------|
| eligible         | F minus Z              | 0.02347 ± 0.01449  | 0.00593 ± 0.00205  | -0.04902 ± 0.02392 |
| eligible         | F minus normal_support | -0.00137 ± 0.00950 | 0.00279 ± 0.00169  | -0.00410 ± 0.01462 |
| eligible         | F minus random_F       | 0.22899 ± 0.01262  | 0.10493 ± 0.00796  | 0.16851 ± 0.00599  |
| eligible         | U minus Z              | -0.02431 ± 0.00506 | 0.00171 ± 0.00069  | -0.01144 ± 0.01876 |
| eligible         | U minus fixed_state    | 0.00163 ± 0.00281  | 0.00079 ± 0.00212  | -0.00069 ± 0.01787 |
| eligible         | U minus ordinary32     | -0.00578 ± 0.01465 | 0.00140 ± 0.00239  | 0.02084 ± 0.04146  |
| eligible         | U minus replay         | -0.01595 ± 0.00823 | 0.00274 ± 0.00058  | 0.01425 ± 0.03246  |
| eligible         | normal_support minus Z | 0.02484 ± 0.00833  | 0.00315 ± 0.00055  | -0.04492 ± 0.02885 |
| eligible         | replay minus Z         | -0.00836 ± 0.01328 | -0.00103 ± 0.00063 | -0.02569 ± 0.05091 |

## Paired effects: query, eligible — VUS-ROC

| Panel / rights   | Detector               | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------|:-------------------|:-------------------|:-------------------|
| eligible         | F minus Z              | 0.02365 ± 0.00542  | 0.00355 ± 0.00058  | -0.00793 ± 0.00443 |
| eligible         | F minus normal_support | 0.00305 ± 0.00671  | 0.00127 ± 0.00054  | 0.00235 ± 0.00793  |
| eligible         | F minus random_F       | 0.25640 ± 0.00647  | 0.05797 ± 0.00717  | 0.19018 ± 0.01324  |
| eligible         | U minus Z              | 0.00072 ± 0.00969  | -0.00067 ± 0.00037 | -0.00116 ± 0.00165 |
| eligible         | U minus fixed_state    | 0.00330 ± 0.00225  | -0.00026 ± 0.00043 | 0.00214 ± 0.00157  |
| eligible         | U minus ordinary32     | 0.00616 ± 0.00434  | -0.00036 ± 0.00096 | 0.00713 ± 0.00748  |
| eligible         | U minus replay         | 0.00102 ± 0.00540  | 0.00037 ± 0.00045  | 0.00555 ± 0.00580  |
| eligible         | normal_support minus Z | 0.02060 ± 0.00448  | 0.00228 ± 0.00020  | -0.01027 ± 0.00364 |
| eligible         | replay minus Z         | -0.00030 ± 0.00780 | -0.00104 ± 0.00078 | -0.00671 ± 0.00673 |

## 3. response counterexamples (AUC)

|   end | contrast         | readout    | local             | system            |
|------:|:-----------------|:-----------|:------------------|:------------------|
|   191 | delay-clean      | deployed   | 0.86929 ± 0.01938 | 0.68185 ± 0.03113 |
|   191 | delay-clean      | peer_off   | 0.81861 ± 0.03065 | 0.65013 ± 0.01875 |
|   191 | delay-clean      | without_dc | 0.88986 ± 0.02285 | 0.71052 ± 0.04362 |
|   191 | delay-propagated | deployed   | 0.53707 ± 0.04277 | 0.52883 ± 0.02741 |
|   191 | delay-propagated | peer_off   | 0.45228 ± 0.02317 | 0.47213 ± 0.01303 |
|   191 | delay-propagated | without_dc | 0.49328 ± 0.02382 | 0.49847 ± 0.01389 |
|   191 | propagated-clean | deployed   | 0.84657 ± 0.02651 | 0.65949 ± 0.02957 |
|   191 | propagated-clean | peer_off   | 0.83943 ± 0.03292 | 0.67270 ± 0.02602 |
|   191 | propagated-clean | without_dc | 0.88741 ± 0.02676 | 0.71111 ± 0.04712 |
|   191 | weak-clean       | deployed   | 0.50765 ± 0.00128 | 0.50160 ± 0.00051 |
|   191 | weak-clean       | peer_off   | 0.50695 ± 0.00151 | 0.50193 ± 0.00061 |
|   191 | weak-clean       | without_dc | 0.50716 ± 0.00101 | 0.50177 ± 0.00044 |

## 3. state counterexamples (AUC)

|   end | contrast             | readout    | local             | system            |
|------:|:---------------------|:-----------|:------------------|:------------------|
|   120 | propagated-clean     | deployed   | 0.60632 ± 0.06058 | 0.73510 ± 0.09430 |
|   120 | propagated-clean     | peer_off   | 0.58789 ± 0.03259 | 0.71973 ± 0.07341 |
|   120 | propagated-clean     | without_dc | 0.63592 ± 0.07823 | 0.75951 ± 0.11004 |
|   120 | violation-clean      | deployed   | 0.56991 ± 0.03029 | 0.72971 ± 0.08740 |
|   120 | violation-clean      | peer_off   | 0.47573 ± 0.10450 | 0.69535 ± 0.05125 |
|   120 | violation-clean      | without_dc | 0.57075 ± 0.02972 | 0.74863 ± 0.09896 |
|   120 | violation-propagated | deployed   | 0.46043 ± 0.07213 | 0.48839 ± 0.01818 |
|   120 | violation-propagated | peer_off   | 0.38191 ± 0.12172 | 0.47081 ± 0.02710 |
|   120 | violation-propagated | without_dc | 0.42734 ± 0.10070 | 0.48427 ± 0.02081 |
|   191 | propagated-clean     | deployed   | 0.85594 ± 0.08134 | 0.99392 ± 0.01006 |
|   191 | propagated-clean     | peer_off   | 0.86603 ± 0.08636 | 0.99353 ± 0.01037 |
|   191 | propagated-clean     | without_dc | 0.88372 ± 0.09615 | 0.99454 ± 0.00918 |
|   191 | violation-clean      | deployed   | 0.94162 ± 0.06053 | 0.99761 ± 0.00413 |
|   191 | violation-clean      | peer_off   | 0.91743 ± 0.05424 | 0.99656 ± 0.00576 |
|   191 | violation-clean      | without_dc | 0.93157 ± 0.06097 | 0.99736 ± 0.00457 |
|   191 | violation-propagated | deployed   | 0.77434 ± 0.10473 | 0.60952 ± 0.10571 |
|   191 | violation-propagated | peer_off   | 0.62652 ± 0.03166 | 0.53798 ± 0.01734 |
|   191 | violation-propagated | without_dc | 0.63238 ± 0.02886 | 0.53888 ± 0.02014 |

## Matched mechanism controls at the final endpoint

All three source seeds are kept. Lag records are equally weighted across the fixed lag and noise cells within each seed.

| bank     | contrast             | unit   | arm                |    mean |     std |   count |
|:---------|:---------------------|:-------|:-------------------|--------:|--------:|--------:|
| response | delay-clean          | local  | coherent_forced    | 0.91841 | 0.01286 |       3 |
| response | delay-clean          | local  | coherent_full      | 0.86929 | 0.01938 |       3 |
| response | delay-clean          | local  | coherent_origin    | 0.87208 | 0.00923 |       3 |
| response | delay-clean          | local  | coherent_role_prec | 0.87218 | 0.00123 |       3 |
| response | delay-clean          | local  | coherent_time_prec | 0.92731 | 0.00272 |       3 |
| response | delay-clean          | local  | coherent_time_repr | 0.85950 | 0.00881 |       3 |
| response | delay-clean          | system | coherent_forced    | 0.67516 | 0.01958 |       3 |
| response | delay-clean          | system | coherent_full      | 0.68185 | 0.03113 |       3 |
| response | delay-clean          | system | coherent_origin    | 0.67892 | 0.02420 |       3 |
| response | delay-clean          | system | coherent_role_prec | 0.58957 | 0.00234 |       3 |
| response | delay-clean          | system | coherent_time_prec | 0.72144 | 0.00308 |       3 |
| response | delay-clean          | system | coherent_time_repr | 0.66562 | 0.00543 |       3 |
| response | delay-propagated     | local  | coherent_forced    | 0.85561 | 0.02775 |       3 |
| response | delay-propagated     | local  | coherent_full      | 0.53707 | 0.04277 |       3 |
| response | delay-propagated     | local  | coherent_origin    | 0.53755 | 0.04389 |       3 |
| response | delay-propagated     | local  | coherent_role_prec | 0.59070 | 0.01413 |       3 |
| response | delay-propagated     | local  | coherent_time_prec | 0.45437 | 0.00787 |       3 |
| response | delay-propagated     | local  | coherent_time_repr | 0.53811 | 0.04056 |       3 |
| response | delay-propagated     | system | coherent_forced    | 0.67694 | 0.01824 |       3 |
| response | delay-propagated     | system | coherent_full      | 0.52883 | 0.02741 |       3 |
| response | delay-propagated     | system | coherent_origin    | 0.52734 | 0.02738 |       3 |
| response | delay-propagated     | system | coherent_role_prec | 0.52034 | 0.00623 |       3 |
| response | delay-propagated     | system | coherent_time_prec | 0.47293 | 0.00512 |       3 |
| response | delay-propagated     | system | coherent_time_repr | 0.52698 | 0.02696 |       3 |
| response | propagated-clean     | local  | coherent_forced    | 0.67262 | 0.04601 |       3 |
| response | propagated-clean     | local  | coherent_full      | 0.84657 | 0.02651 |       3 |
| response | propagated-clean     | local  | coherent_origin    | 0.84875 | 0.01657 |       3 |
| response | propagated-clean     | local  | coherent_role_prec | 0.81497 | 0.00808 |       3 |
| response | propagated-clean     | local  | coherent_time_prec | 0.92957 | 0.00346 |       3 |
| response | propagated-clean     | local  | coherent_time_repr | 0.83482 | 0.01212 |       3 |
| response | propagated-clean     | system | coherent_forced    | 0.50517 | 0.00001 |       3 |
| response | propagated-clean     | system | coherent_full      | 0.65949 | 0.02957 |       3 |
| response | propagated-clean     | system | coherent_origin    | 0.65702 | 0.02376 |       3 |
| response | propagated-clean     | system | coherent_role_prec | 0.57159 | 0.00700 |       3 |
| response | propagated-clean     | system | coherent_time_prec | 0.74206 | 0.00781 |       3 |
| response | propagated-clean     | system | coherent_time_repr | 0.64299 | 0.02239 |       3 |
| response | weak-clean           | local  | coherent_forced    | 0.50545 | 0.00211 |       3 |
| response | weak-clean           | local  | coherent_full      | 0.50765 | 0.00128 |       3 |
| response | weak-clean           | local  | coherent_origin    | 0.50839 | 0.00098 |       3 |
| response | weak-clean           | local  | coherent_role_prec | 0.50707 | 0.00242 |       3 |
| response | weak-clean           | local  | coherent_time_prec | 0.50937 | 0.00108 |       3 |
| response | weak-clean           | local  | coherent_time_repr | 0.50669 | 0.00066 |       3 |
| response | weak-clean           | system | coherent_forced    | 0.50056 | 0.00048 |       3 |
| response | weak-clean           | system | coherent_full      | 0.50160 | 0.00051 |       3 |
| response | weak-clean           | system | coherent_origin    | 0.50165 | 0.00043 |       3 |
| response | weak-clean           | system | coherent_role_prec | 0.50071 | 0.00014 |       3 |
| response | weak-clean           | system | coherent_time_prec | 0.50216 | 0.00120 |       3 |
| response | weak-clean           | system | coherent_time_repr | 0.50139 | 0.00048 |       3 |
| state    | propagated-clean     | local  | coherent_forced    | 0.68594 | 0.04638 |       3 |
| state    | propagated-clean     | local  | coherent_full      | 0.85594 | 0.08134 |       3 |
| state    | propagated-clean     | local  | coherent_origin    | 0.86513 | 0.07110 |       3 |
| state    | propagated-clean     | local  | coherent_role_prec | 0.81854 | 0.05152 |       3 |
| state    | propagated-clean     | local  | coherent_time_prec | 0.99805 | 0.00210 |       3 |
| state    | propagated-clean     | local  | coherent_time_repr | 0.92296 | 0.01515 |       3 |
| state    | propagated-clean     | system | coherent_forced    | 0.98513 | 0.01168 |       3 |
| state    | propagated-clean     | system | coherent_full      | 0.99392 | 0.01006 |       3 |
| state    | propagated-clean     | system | coherent_origin    | 0.99700 | 0.00511 |       3 |
| state    | propagated-clean     | system | coherent_role_prec | 0.98825 | 0.01360 |       3 |
| state    | propagated-clean     | system | coherent_time_prec | 1.00000 | 0.00000 |       3 |
| state    | propagated-clean     | system | coherent_time_repr | 0.99986 | 0.00025 |       3 |
| state    | violation-clean      | local  | coherent_forced    | 0.99729 | 0.00298 |       3 |
| state    | violation-clean      | local  | coherent_full      | 0.94162 | 0.06053 |       3 |
| state    | violation-clean      | local  | coherent_origin    | 0.94672 | 0.06113 |       3 |
| state    | violation-clean      | local  | coherent_role_prec | 0.93667 | 0.04791 |       3 |
| state    | violation-clean      | local  | coherent_time_prec | 1.00000 | 0.00000 |       3 |
| state    | violation-clean      | local  | coherent_time_repr | 0.96973 | 0.01369 |       3 |
| state    | violation-clean      | system | coherent_forced    | 0.99812 | 0.00173 |       3 |
| state    | violation-clean      | system | coherent_full      | 0.99761 | 0.00413 |       3 |
| state    | violation-clean      | system | coherent_origin    | 0.99888 | 0.00194 |       3 |
| state    | violation-clean      | system | coherent_role_prec | 0.99573 | 0.00540 |       3 |
| state    | violation-clean      | system | coherent_time_prec | 1.00000 | 0.00000 |       3 |
| state    | violation-clean      | system | coherent_time_repr | 0.99996 | 0.00006 |       3 |
| state    | violation-propagated | local  | coherent_forced    | 0.99468 | 0.00456 |       3 |
| state    | violation-propagated | local  | coherent_full      | 0.77434 | 0.10473 |       3 |
| state    | violation-propagated | local  | coherent_origin    | 0.78100 | 0.09031 |       3 |
| state    | violation-propagated | local  | coherent_role_prec | 0.77333 | 0.03472 |       3 |
| state    | violation-propagated | local  | coherent_time_prec | 0.81011 | 0.03876 |       3 |
| state    | violation-propagated | local  | coherent_time_repr | 0.70450 | 0.05294 |       3 |
| state    | violation-propagated | system | coherent_forced    | 0.88140 | 0.02511 |       3 |
| state    | violation-propagated | system | coherent_full      | 0.60952 | 0.10571 |       3 |
| state    | violation-propagated | system | coherent_origin    | 0.62876 | 0.06876 |       3 |
| state    | violation-propagated | system | coherent_role_prec | 0.55541 | 0.00659 |       3 |
| state    | violation-propagated | system | coherent_time_prec | 0.57541 | 0.03875 |       3 |
| state    | violation-propagated | system | coherent_time_repr | 0.56832 | 0.02821 |       3 |

## SMD device heterogeneity

Each machine first averages its three matched seed differences. The last column gives the largest three positive gains as a share of total positive gains. It excludes negative mass only from this concentration statistic; the mean and median retain all machines.

| panel   | cohort   | contrast                           |   n |     mean |   median |   wins |   losses |   top3_positive_share |
|:--------|:---------|:-----------------------------------|----:|---------:|---------:|-------:|---------:|----------------------:|
| public  | all      | coherent_full minus previous_state |  28 |  0.02718 | -0.00004 |     14 |       14 |               0.68923 |
| query   | all      | U minus Z                          |  28 | -0.01332 | -0.00537 |      8 |       20 |               0.92591 |
| query   | all      | U minus replay                     |  28 |  0.00217 | -0.00183 |     13 |       15 |               0.55842 |
| query   | eligible | F minus normal_support             |  10 |  0.00010 |  0.00189 |      6 |        4 |               0.92226 |
| query   | eligible | F minus random_F                   |  10 |  0.14043 |  0.14492 |     10 |        0 |               0.51803 |
| query   | eligible | U minus Z                          |  10 | -0.01003 | -0.01003 |      2 |        8 |               1.00000 |
| query   | eligible | U minus replay                     |  10 |  0.00906 |  0.00711 |      6 |        4 |               0.76500 |
