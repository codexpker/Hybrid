# Receiver-conditioned predictive increments

Raw units. Mean ± sample SD across three network seeds, after equal within-seed aggregation across all 28 SMD machines or the same ten F-eligible machines. PSM and SWaT each contribute one record per seed. Fixed or single archived assets have no seed SD. Unavailable coverage is NA. All receiver scores are released at the block endpoint.

## 1. Public detection — AP

| Panel / rights                                    | Detector                                  | PSM               | SWaT              | SMD               |
|:--------------------------------------------------|:------------------------------------------|:------------------|:------------------|:------------------|
| Official / normal scaler                          | TimeRadar                                 | 0.49407           | 0.73418           | 0.44502           |
| Official / full normal scaler, W100 retrospective | DADA                                      | 0.39664           | 0.50777           | 0.41522           |
| Official / FIT scaler, W5000                      | TimeRCD                                   | 0.30321           | 0.21739           | 0.47404           |
| Target normal / normal prefix, W192 retrospective | LEFT                                      | 0.57741           | 0.54388           | 0.49928           |
| Target normal / FIT scaler, W192 retrospective    | CATCH                                     | 0.43728 ± 0.00844 | NA                | NA                |
| Target normal / FIT scaler                        | PCA                                       | 0.53469           | NA                | NA                |
| Normal prefix statistics                          | Level deviation                           | 0.43926           | 0.74480           | 0.42206           |
| Normal source reference / target scaler           | Constrained persistence                   | 0.39170           | 0.73076           | 0.17319           |
| Normal sources / target scaler                    | Prior operating state                     | 0.45828 ± 0.00881 | 0.73124 ± 0.00063 | 0.28433 ± 0.00659 |
| Normal sources / target scaler                    | Original receiver                         | 0.36483 ± 0.01256 | 0.72332 ± 0.00368 | 0.11861 ± 0.01186 |
| Normal sources / target scaler                    | Directional projected-mean receiver       | 0.36052 ± 0.00645 | 0.73147 ± 0.00090 | 0.19473 ± 0.01408 |
| Normal sources / target scaler                    | Receiver-conditioned predictive increment | 0.42009 ± 0.01016 | 0.73611 ± 0.00127 | 0.24836 ± 0.01416 |

## 1. Public detection — ROC-AUC

| Panel / rights                                    | Detector                                  | PSM               | SWaT              | SMD               |
|:--------------------------------------------------|:------------------------------------------|:------------------|:------------------|:------------------|
| Official / normal scaler                          | TimeRadar                                 | 0.71466           | 0.83964           | 0.81190           |
| Official / full normal scaler, W100 retrospective | DADA                                      | 0.60411           | 0.79934           | 0.85033           |
| Official / FIT scaler, W5000                      | TimeRCD                                   | 0.47647           | 0.67652           | 0.85920           |
| Target normal / normal prefix, W192 retrospective | LEFT                                      | 0.77542           | 0.82067           | 0.87759           |
| Target normal / FIT scaler, W192 retrospective    | CATCH                                     | 0.64611 ± 0.00608 | NA                | NA                |
| Target normal / FIT scaler                        | PCA                                       | 0.79204           | NA                | NA                |
| Normal prefix statistics                          | Level deviation                           | 0.65373           | 0.83160           | 0.78987           |
| Normal source reference / target scaler           | Constrained persistence                   | 0.61317           | 0.82804           | 0.76957           |
| Normal sources / target scaler                    | Prior operating state                     | 0.65426 ± 0.00443 | 0.83112 ± 0.00059 | 0.77516 ± 0.00567 |
| Normal sources / target scaler                    | Original receiver                         | 0.58524 ± 0.01135 | 0.82430 ± 0.00207 | 0.70453 ± 0.02655 |
| Normal sources / target scaler                    | Directional projected-mean receiver       | 0.60917 ± 0.00434 | 0.82717 ± 0.00098 | 0.79418 ± 0.00712 |
| Normal sources / target scaler                    | Receiver-conditioned predictive increment | 0.63745 ± 0.00362 | 0.83320 ± 0.00111 | 0.76196 ± 0.01364 |

## 1. Public detection — VUS-PR

| Panel / rights                                    | Detector                                  | PSM               | SWaT              | SMD               |
|:--------------------------------------------------|:------------------------------------------|:------------------|:------------------|:------------------|
| Official / normal scaler                          | TimeRadar                                 | 0.46238           | 0.47547           | 0.46744           |
| Official / full normal scaler, W100 retrospective | DADA                                      | 0.44051           | 0.43490           | 0.47564           |
| Official / FIT scaler, W5000                      | TimeRCD                                   | 0.34991           | 0.20888           | 0.51689           |
| Target normal / normal prefix, W192 retrospective | LEFT                                      | 0.57461           | 0.53472           | 0.54262           |
| Target normal / FIT scaler, W192 retrospective    | CATCH                                     | 0.52762 ± 0.00866 | NA                | NA                |
| Target normal / FIT scaler                        | PCA                                       | 0.52924           | NA                | NA                |
| Normal prefix statistics                          | Level deviation                           | 0.44819           | 0.46424           | 0.42066           |
| Normal source reference / target scaler           | Constrained persistence                   | 0.37051           | 0.60620           | 0.21423           |
| Normal sources / target scaler                    | Prior operating state                     | 0.48630 ± 0.00810 | 0.62772 ± 0.00252 | 0.31823 ± 0.00330 |
| Normal sources / target scaler                    | Original receiver                         | 0.36827 ± 0.00930 | 0.63174 ± 0.00314 | 0.14832 ± 0.01180 |
| Normal sources / target scaler                    | Directional projected-mean receiver       | 0.36843 ± 0.00294 | 0.62612 ± 0.00135 | 0.23574 ± 0.01280 |
| Normal sources / target scaler                    | Receiver-conditioned predictive increment | 0.44805 ± 0.00787 | 0.62917 ± 0.00222 | 0.28153 ± 0.01601 |

## 1. Public detection — VUS-ROC

| Panel / rights                                    | Detector                                  | PSM               | SWaT              | SMD               |
|:--------------------------------------------------|:------------------------------------------|:------------------|:------------------|:------------------|
| Official / normal scaler                          | TimeRadar                                 | 0.65406           | 0.67138           | 0.86879           |
| Official / full normal scaler, W100 retrospective | DADA                                      | 0.65121           | 0.76478           | 0.89866           |
| Official / FIT scaler, W5000                      | TimeRCD                                   | 0.53235           | 0.64086           | 0.90940           |
| Target normal / normal prefix, W192 retrospective | LEFT                                      | 0.78491           | 0.80910           | 0.91732           |
| Target normal / FIT scaler, W192 retrospective    | CATCH                                     | 0.69557 ± 0.00667 | NA                | NA                |
| Target normal / FIT scaler                        | PCA                                       | 0.76573           | NA                | NA                |
| Normal prefix statistics                          | Level deviation                           | 0.65555           | 0.64378           | 0.85445           |
| Normal source reference / target scaler           | Constrained persistence                   | 0.59628           | 0.76387           | 0.81870           |
| Normal sources / target scaler                    | Prior operating state                     | 0.68156 ± 0.00478 | 0.76137 ± 0.00093 | 0.84674 ± 0.00393 |
| Normal sources / target scaler                    | Original receiver                         | 0.59109 ± 0.01128 | 0.78397 ± 0.00405 | 0.77770 ± 0.01920 |
| Normal sources / target scaler                    | Directional projected-mean receiver       | 0.60177 ± 0.00345 | 0.77802 ± 0.00266 | 0.83911 ± 0.00670 |
| Normal sources / target scaler                    | Receiver-conditioned predictive increment | 0.66513 ± 0.00247 | 0.76397 ± 0.00145 | 0.83600 ± 0.01103 |

## 2. Isolated QUERY, all — AP

| Panel / rights   | Detector    | PSM               | SWaT              | SMD               |
|:-----------------|:------------|:------------------|:------------------|:------------------|
| all              | Z           | 0.42726 ± 0.01468 | 0.80956 ± 0.00151 | 0.28332 ± 0.01850 |
| all              | U           | 0.45240 ± 0.04142 | 0.80855 ± 0.00287 | 0.27000 ± 0.00635 |
| all              | replay      | 0.45628 ± 0.01627 | 0.80998 ± 0.00197 | 0.27304 ± 0.01482 |
| all              | ordinary32  | 0.46070 ± 0.03514 | 0.81015 ± 0.00210 | 0.26481 ± 0.01107 |
| all              | fixed_state | 0.45323 ± 0.04313 | 0.80932 ± 0.00336 | 0.26861 ± 0.00963 |

## 2. Isolated QUERY, all — ROC-AUC

| Panel / rights   | Detector    | PSM               | SWaT              | SMD               |
|:-----------------|:------------|:------------------|:------------------|:------------------|
| all              | Z           | 0.66977 ± 0.01123 | 0.88090 ± 0.00186 | 0.77053 ± 0.01736 |
| all              | U           | 0.68327 ± 0.02214 | 0.87865 ± 0.00341 | 0.76078 ± 0.01086 |
| all              | replay      | 0.68017 ± 0.01070 | 0.88033 ± 0.00293 | 0.76221 ± 0.01011 |
| all              | ordinary32  | 0.68242 ± 0.02230 | 0.87980 ± 0.00304 | 0.75484 ± 0.00468 |
| all              | fixed_state | 0.68477 ± 0.02200 | 0.87968 ± 0.00398 | 0.76103 ± 0.01250 |

## 2. Isolated QUERY, all — VUS-PR

| Panel / rights   | Detector    | PSM               | SWaT              | SMD               |
|:-----------------|:------------|:------------------|:------------------|:------------------|
| all              | Z           | 0.45780 ± 0.01407 | 0.74471 ± 0.00221 | 0.31406 ± 0.02131 |
| all              | U           | 0.48304 ± 0.04062 | 0.74490 ± 0.00404 | 0.30047 ± 0.00822 |
| all              | replay      | 0.48753 ± 0.01488 | 0.74473 ± 0.00233 | 0.30013 ± 0.01640 |
| all              | ordinary32  | 0.49136 ± 0.03389 | 0.74256 ± 0.00261 | 0.28953 ± 0.01125 |
| all              | fixed_state | 0.48427 ± 0.04290 | 0.74409 ± 0.00478 | 0.29944 ± 0.01124 |

## 2. Isolated QUERY, all — VUS-ROC

| Panel / rights   | Detector    | PSM               | SWaT              | SMD               |
|:-----------------|:------------|:------------------|:------------------|:------------------|
| all              | Z           | 0.69588 ± 0.00982 | 0.84914 ± 0.00218 | 0.84656 ± 0.01251 |
| all              | U           | 0.70879 ± 0.02152 | 0.84743 ± 0.00354 | 0.83718 ± 0.00666 |
| all              | replay      | 0.70748 ± 0.00935 | 0.84838 ± 0.00330 | 0.84078 ± 0.00762 |
| all              | ordinary32  | 0.70894 ± 0.02132 | 0.84728 ± 0.00349 | 0.83461 ± 0.00357 |
| all              | fixed_state | 0.71052 ± 0.02182 | 0.84817 ± 0.00392 | 0.83737 ± 0.00816 |

## 2. Isolated QUERY, eligible — AP

| Panel / rights   | Detector       | PSM               | SWaT              | SMD               |
|:-----------------|:---------------|:------------------|:------------------|:------------------|
| eligible         | Z              | 0.42726 ± 0.01468 | 0.80956 ± 0.00151 | 0.32222 ± 0.02289 |
| eligible         | U              | 0.45240 ± 0.04142 | 0.80855 ± 0.00287 | 0.31395 ± 0.00907 |
| eligible         | replay         | 0.45628 ± 0.01627 | 0.80998 ± 0.00197 | 0.30729 ± 0.01781 |
| eligible         | ordinary32     | 0.46070 ± 0.03514 | 0.81015 ± 0.00210 | 0.30104 ± 0.01888 |
| eligible         | fixed_state    | 0.45323 ± 0.04313 | 0.80932 ± 0.00336 | 0.31130 ± 0.01104 |
| eligible         | normal_support | 0.46271 ± 0.04726 | 0.81052 ± 0.00142 | 0.32212 ± 0.02498 |
| eligible         | F              | 0.41196 ± 0.02091 | 0.80422 ± 0.00249 | 0.34933 ± 0.04866 |
| eligible         | random_F       | 0.28844 ± 0.00419 | 0.81561 ± 0.00171 | 0.17088 ± 0.00663 |

## 2. Isolated QUERY, eligible — ROC-AUC

| Panel / rights   | Detector       | PSM               | SWaT              | SMD               |
|:-----------------|:---------------|:------------------|:------------------|:------------------|
| eligible         | Z              | 0.66977 ± 0.01123 | 0.88090 ± 0.00186 | 0.78851 ± 0.02193 |
| eligible         | U              | 0.68327 ± 0.02214 | 0.87865 ± 0.00341 | 0.79177 ± 0.02002 |
| eligible         | replay         | 0.68017 ± 0.01070 | 0.88033 ± 0.00293 | 0.77684 ± 0.01075 |
| eligible         | ordinary32     | 0.68242 ± 0.02230 | 0.87980 ± 0.00304 | 0.76884 ± 0.00777 |
| eligible         | fixed_state    | 0.68477 ± 0.02200 | 0.87968 ± 0.00398 | 0.79204 ± 0.02085 |
| eligible         | normal_support | 0.68105 ± 0.02619 | 0.88072 ± 0.00215 | 0.77936 ± 0.01620 |
| eligible         | F              | 0.65756 ± 0.01901 | 0.87734 ± 0.00264 | 0.78553 ± 0.02187 |
| eligible         | random_F       | 0.50760 ± 0.00876 | 0.87546 ± 0.00044 | 0.56149 ± 0.01081 |

## 2. Isolated QUERY, eligible — VUS-PR

| Panel / rights   | Detector       | PSM               | SWaT              | SMD               |
|:-----------------|:---------------|:------------------|:------------------|:------------------|
| eligible         | Z              | 0.45780 ± 0.01407 | 0.74471 ± 0.00221 | 0.35348 ± 0.02700 |
| eligible         | U              | 0.48304 ± 0.04062 | 0.74490 ± 0.00404 | 0.34443 ± 0.01006 |
| eligible         | replay         | 0.48753 ± 0.01488 | 0.74473 ± 0.00233 | 0.33143 ± 0.02025 |
| eligible         | ordinary32     | 0.49136 ± 0.03389 | 0.74256 ± 0.00261 | 0.32383 ± 0.01895 |
| eligible         | fixed_state    | 0.48427 ± 0.04290 | 0.74409 ± 0.00478 | 0.34295 ± 0.01392 |
| eligible         | normal_support | 0.49382 ± 0.04592 | 0.74512 ± 0.00161 | 0.34762 ± 0.02761 |
| eligible         | F              | 0.44425 ± 0.02047 | 0.74032 ± 0.00369 | 0.37241 ± 0.04827 |
| eligible         | random_F       | 0.30374 ± 0.00430 | 0.65012 ± 0.01968 | 0.17960 ± 0.00723 |

## 2. Isolated QUERY, eligible — VUS-ROC

| Panel / rights   | Detector       | PSM               | SWaT              | SMD               |
|:-----------------|:---------------|:------------------|:------------------|:------------------|
| eligible         | Z              | 0.69588 ± 0.00982 | 0.84914 ± 0.00218 | 0.86901 ± 0.01183 |
| eligible         | U              | 0.70879 ± 0.02152 | 0.84743 ± 0.00354 | 0.87011 ± 0.00976 |
| eligible         | replay         | 0.70748 ± 0.00935 | 0.84838 ± 0.00330 | 0.86300 ± 0.00658 |
| eligible         | ordinary32     | 0.70894 ± 0.02132 | 0.84728 ± 0.00349 | 0.85792 ± 0.00451 |
| eligible         | fixed_state    | 0.71052 ± 0.02182 | 0.84817 ± 0.00392 | 0.86990 ± 0.01076 |
| eligible         | normal_support | 0.70764 ± 0.02477 | 0.84869 ± 0.00249 | 0.86230 ± 0.00875 |
| eligible         | F              | 0.68517 ± 0.01813 | 0.84681 ± 0.00303 | 0.86659 ± 0.01282 |
| eligible         | random_F       | 0.48543 ± 0.00741 | 0.79318 ± 0.01307 | 0.68200 ± 0.00818 |

## 3. Matched detection ablations — AP

| Panel / rights          | Detector            | PSM               | SWaT              | SMD               |
|:------------------------|:--------------------|:------------------|:------------------|:------------------|
| Matched source training | increment_full      | 0.42009 ± 0.01016 | 0.73611 ± 0.00127 | 0.24836 ± 0.01416 |
| Matched source training | increment_uniform   | 0.43067 ± 0.01706 | 0.73064 ± 0.00083 | 0.23862 ± 0.00601 |
| Matched source training | increment_joint     | 0.43974 ± 0.01708 | 0.73782 ± 0.00202 | 0.26594 ± 0.01586 |
| Matched source training | increment_time_repr | 0.42693 ± 0.00491 | 0.73796 ± 0.00216 | 0.24372 ± 0.01134 |
| Matched source training | increment_time_prec | 0.46134 ± 0.01803 | 0.74062 ± 0.00100 | 0.26102 ± 0.00148 |
| Same weights            | no_peer_response    | 0.47431 ± 0.00807 | 0.73687 ± 0.00101 | 0.27734 ± 0.02279 |

## 3. Matched detection ablations — ROC-AUC

| Panel / rights          | Detector            | PSM               | SWaT              | SMD               |
|:------------------------|:--------------------|:------------------|:------------------|:------------------|
| Matched source training | increment_full      | 0.63745 ± 0.00362 | 0.83320 ± 0.00111 | 0.76196 ± 0.01364 |
| Matched source training | increment_uniform   | 0.64584 ± 0.00389 | 0.83059 ± 0.00079 | 0.75483 ± 0.00617 |
| Matched source training | increment_joint     | 0.64559 ± 0.01373 | 0.83400 ± 0.00164 | 0.76958 ± 0.00570 |
| Matched source training | increment_time_repr | 0.64042 ± 0.00201 | 0.83454 ± 0.00165 | 0.75720 ± 0.00606 |
| Matched source training | increment_time_prec | 0.67040 ± 0.01281 | 0.83336 ± 0.00183 | 0.76357 ± 0.00194 |
| Same weights            | no_peer_response    | 0.67174 ± 0.00522 | 0.83348 ± 0.00121 | 0.74714 ± 0.01216 |

## 3. Matched detection ablations — VUS-PR

| Panel / rights          | Detector            | PSM               | SWaT              | SMD               |
|:------------------------|:--------------------|:------------------|:------------------|:------------------|
| Matched source training | increment_full      | 0.44805 ± 0.00787 | 0.62917 ± 0.00222 | 0.28153 ± 0.01601 |
| Matched source training | increment_uniform   | 0.45883 ± 0.01592 | 0.62687 ± 0.00026 | 0.27010 ± 0.00687 |
| Matched source training | increment_joint     | 0.46834 ± 0.01646 | 0.63370 ± 0.00485 | 0.30151 ± 0.01679 |
| Matched source training | increment_time_repr | 0.45321 ± 0.00486 | 0.63094 ± 0.00342 | 0.27726 ± 0.01014 |
| Matched source training | increment_time_prec | 0.47932 ± 0.01311 | 0.48669 ± 0.01669 | 0.27132 ± 0.00463 |
| Same weights            | no_peer_response    | 0.49970 ± 0.01106 | 0.63145 ± 0.00283 | 0.28653 ± 0.02477 |

## 3. Matched detection ablations — VUS-ROC

| Panel / rights          | Detector            | PSM               | SWaT              | SMD               |
|:------------------------|:--------------------|:------------------|:------------------|:------------------|
| Matched source training | increment_full      | 0.66513 ± 0.00247 | 0.76397 ± 0.00145 | 0.83600 ± 0.01103 |
| Matched source training | increment_uniform   | 0.67268 ± 0.00408 | 0.76089 ± 0.00108 | 0.83043 ± 0.00461 |
| Matched source training | increment_joint     | 0.67258 ± 0.01227 | 0.76492 ± 0.00215 | 0.84175 ± 0.00467 |
| Matched source training | increment_time_repr | 0.66729 ± 0.00120 | 0.76521 ± 0.00163 | 0.83239 ± 0.00431 |
| Matched source training | increment_time_prec | 0.68422 ± 0.01040 | 0.66389 ± 0.01312 | 0.82992 ± 0.00149 |
| Same weights            | no_peer_response    | 0.69518 ± 0.00781 | 0.76328 ± 0.00138 | 0.82474 ± 0.00997 |

## Paired effects: public, all — AP

| Panel / rights   | Detector                                 | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------------------------|:-------------------|:-------------------|:-------------------|
| all              | increment_full minus increment_joint     | -0.01964 ± 0.00870 | -0.00171 ± 0.00108 | -0.01758 ± 0.01683 |
| all              | increment_full minus increment_time_prec | -0.04125 ± 0.00915 | -0.00451 ± 0.00140 | -0.01265 ± 0.01291 |
| all              | increment_full minus increment_time_repr | -0.00684 ± 0.01459 | -0.00185 ± 0.00211 | 0.00465 ± 0.02053  |
| all              | increment_full minus increment_uniform   | -0.01057 ± 0.01046 | 0.00547 ± 0.00138  | 0.00974 ± 0.01418  |
| all              | increment_full minus no_peer_response    | -0.05422 ± 0.01635 | -0.00077 ± 0.00032 | -0.02897 ± 0.01063 |
| all              | increment_full minus old_directional     | 0.05958 ± 0.00784  | 0.00464 ± 0.00096  | 0.05363 ± 0.02823  |
| all              | increment_full minus previous_state      | -0.03819 ± 0.00420 | 0.00487 ± 0.00188  | -0.03597 ± 0.02046 |

## Paired effects: public, all — ROC-AUC

| Panel / rights   | Detector                                 | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------------------------|:-------------------|:-------------------|:-------------------|
| all              | increment_full minus increment_joint     | -0.00814 ± 0.01054 | -0.00080 ± 0.00079 | -0.00762 ± 0.01007 |
| all              | increment_full minus increment_time_prec | -0.03295 ± 0.00983 | -0.00015 ± 0.00206 | -0.00161 ± 0.01477 |
| all              | increment_full minus increment_time_repr | -0.00297 ± 0.00499 | -0.00134 ± 0.00212 | 0.00476 ± 0.01640  |
| all              | increment_full minus increment_uniform   | -0.00839 ± 0.00233 | 0.00262 ± 0.00125  | 0.00713 ± 0.01259  |
| all              | increment_full minus no_peer_response    | -0.03429 ± 0.00797 | -0.00028 ± 0.00010 | 0.01482 ± 0.00399  |
| all              | increment_full minus old_directional     | 0.02828 ± 0.00278  | 0.00603 ± 0.00160  | -0.03222 ± 0.02073 |
| all              | increment_full minus previous_state      | -0.01681 ± 0.00356 | 0.00208 ± 0.00165  | -0.01320 ± 0.01878 |

## Paired effects: public, all — VUS-PR

| Panel / rights   | Detector                                 | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------------------------|:-------------------|:-------------------|:-------------------|
| all              | increment_full minus increment_joint     | -0.02029 ± 0.01025 | -0.00453 ± 0.00290 | -0.01999 ± 0.01875 |
| all              | increment_full minus increment_time_prec | -0.03127 ± 0.00548 | 0.14248 ± 0.01542  | 0.01021 ± 0.01750  |
| all              | increment_full minus increment_time_repr | -0.00516 ± 0.01240 | -0.00177 ± 0.00390 | 0.00427 ± 0.02148  |
| all              | increment_full minus increment_uniform   | -0.01078 ± 0.01015 | 0.00230 ± 0.00206  | 0.01142 ± 0.01577  |
| all              | increment_full minus no_peer_response    | -0.05165 ± 0.01867 | -0.00228 ± 0.00086 | -0.00500 ± 0.01289 |
| all              | increment_full minus old_directional     | 0.07962 ± 0.00567  | 0.00305 ± 0.00124  | 0.04579 ± 0.02876  |
| all              | increment_full minus previous_state      | -0.03825 ± 0.00418 | 0.00145 ± 0.00438  | -0.03670 ± 0.01913 |

## Paired effects: public, all — VUS-ROC

| Panel / rights   | Detector                                 | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------------------------|:-------------------|:-------------------|:-------------------|
| all              | increment_full minus increment_joint     | -0.00745 ± 0.01044 | -0.00095 ± 0.00154 | -0.00575 ± 0.00834 |
| all              | increment_full minus increment_time_prec | -0.01909 ± 0.00814 | 0.10008 ± 0.01308  | 0.00608 ± 0.01233  |
| all              | increment_full minus increment_time_repr | -0.00217 ± 0.00298 | -0.00124 ± 0.00183 | 0.00361 ± 0.01324  |
| all              | increment_full minus increment_uniform   | -0.00755 ± 0.00251 | 0.00308 ± 0.00204  | 0.00557 ± 0.00995  |
| all              | increment_full minus no_peer_response    | -0.03005 ± 0.01017 | 0.00069 ± 0.00020  | 0.01126 ± 0.00433  |
| all              | increment_full minus old_directional     | 0.06336 ± 0.00115  | -0.01405 ± 0.00269 | -0.00311 ± 0.01764 |
| all              | increment_full minus previous_state      | -0.01643 ± 0.00307 | 0.00260 ± 0.00224  | -0.01074 ± 0.01448 |

## Paired effects: query, all — AP

| Panel / rights   | Detector            | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------|:-------------------|:-------------------|:-------------------|
| all              | U minus Z           | 0.02514 ± 0.02716  | -0.00102 ± 0.00139 | -0.01332 ± 0.01722 |
| all              | U minus fixed_state | -0.00083 ± 0.00298 | -0.00077 ± 0.00054 | 0.00139 ± 0.00358  |
| all              | U minus ordinary32  | -0.00830 ± 0.00680 | -0.00160 ± 0.00231 | 0.00519 ± 0.00507  |
| all              | U minus replay      | -0.00387 ± 0.02575 | -0.00144 ± 0.00185 | -0.00304 ± 0.01014 |
| all              | replay minus Z      | 0.02902 ± 0.00645  | 0.00042 ± 0.00147  | -0.01028 ± 0.01065 |

## Paired effects: query, all — ROC-AUC

| Panel / rights   | Detector            | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------|:-------------------|:-------------------|:-------------------|
| all              | U minus Z           | 0.01350 ± 0.01096  | -0.00225 ± 0.00155 | -0.00976 ± 0.00911 |
| all              | U minus fixed_state | -0.00150 ± 0.00327 | -0.00104 ± 0.00058 | -0.00025 ± 0.00187 |
| all              | U minus ordinary32  | 0.00085 ± 0.00121  | -0.00115 ± 0.00321 | 0.00594 ± 0.00703  |
| all              | U minus replay      | 0.00310 ± 0.01148  | -0.00168 ± 0.00263 | -0.00144 ± 0.00396 |
| all              | replay minus Z      | 0.01040 ± 0.00053  | -0.00057 ± 0.00213 | -0.00832 ± 0.00736 |

## Paired effects: query, all — VUS-PR

| Panel / rights   | Detector            | PSM                | SWaT              | SMD                |
|:-----------------|:--------------------|:-------------------|:------------------|:-------------------|
| all              | U minus Z           | 0.02524 ± 0.02716  | 0.00019 ± 0.00366 | -0.01359 ± 0.01955 |
| all              | U minus fixed_state | -0.00123 ± 0.00323 | 0.00082 ± 0.00082 | 0.00104 ± 0.00335  |
| all              | U minus ordinary32  | -0.00832 ± 0.00717 | 0.00234 ± 0.00452 | 0.01094 ± 0.00321  |
| all              | U minus replay      | -0.00449 ± 0.02652 | 0.00018 ± 0.00272 | 0.00034 ± 0.01022  |
| all              | replay minus Z      | 0.02973 ± 0.00719  | 0.00001 ± 0.00093 | -0.01393 ± 0.01253 |

## Paired effects: query, all — VUS-ROC

| Panel / rights   | Detector            | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------|:-------------------|:-------------------|:-------------------|
| all              | U minus Z           | 0.01292 ± 0.01197  | -0.00171 ± 0.00145 | -0.00938 ± 0.00785 |
| all              | U minus fixed_state | -0.00173 ± 0.00267 | -0.00074 ± 0.00043 | -0.00019 ± 0.00154 |
| all              | U minus ordinary32  | -0.00015 ± 0.00127 | 0.00015 ± 0.00429  | 0.00257 ± 0.00362  |
| all              | U minus replay      | 0.00132 ± 0.01222  | -0.00095 ± 0.00335 | -0.00360 ± 0.00269 |
| all              | replay minus Z      | 0.01160 ± 0.00103  | -0.00076 ± 0.00247 | -0.00578 ± 0.00536 |

## Paired effects: query, eligible — AP

| Panel / rights   | Detector               | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------|:-------------------|:-------------------|:-------------------|
| eligible         | F minus Z              | -0.01530 ± 0.00696 | -0.00534 ± 0.00396 | 0.02711 ± 0.04028  |
| eligible         | F minus normal_support | -0.05075 ± 0.02809 | -0.00630 ± 0.00248 | 0.02720 ± 0.02494  |
| eligible         | F minus random_F       | 0.12353 ± 0.02388  | -0.01138 ± 0.00333 | 0.17845 ± 0.04759  |
| eligible         | U minus Z              | 0.02514 ± 0.02716  | -0.00102 ± 0.00139 | -0.00827 ± 0.01387 |
| eligible         | U minus fixed_state    | -0.00083 ± 0.00298 | -0.00077 ± 0.00054 | 0.00265 ± 0.00663  |
| eligible         | U minus ordinary32     | -0.00830 ± 0.00680 | -0.00160 ± 0.00231 | 0.01291 ± 0.00990  |
| eligible         | U minus replay         | -0.00387 ± 0.02575 | -0.00144 ± 0.00185 | 0.00666 ± 0.00875  |
| eligible         | normal_support minus Z | 0.03545 ± 0.03277  | 0.00096 ± 0.00259  | -0.00009 ± 0.01742 |
| eligible         | replay minus Z         | 0.02902 ± 0.00645  | 0.00042 ± 0.00147  | -0.01493 ± 0.00521 |

## Paired effects: query, eligible — ROC-AUC

| Panel / rights   | Detector               | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------|:-------------------|:-------------------|:-------------------|
| eligible         | F minus Z              | -0.01221 ± 0.01089 | -0.00356 ± 0.00431 | -0.00298 ± 0.00632 |
| eligible         | F minus normal_support | -0.02349 ± 0.01308 | -0.00339 ± 0.00187 | 0.00617 ± 0.00656  |
| eligible         | F minus random_F       | 0.14996 ± 0.02624  | 0.00188 ± 0.00307  | 0.22404 ± 0.02524  |
| eligible         | U minus Z              | 0.01350 ± 0.01096  | -0.00225 ± 0.00155 | 0.00326 ± 0.00191  |
| eligible         | U minus fixed_state    | -0.00150 ± 0.00327 | -0.00104 ± 0.00058 | -0.00027 ± 0.00354 |
| eligible         | U minus ordinary32     | 0.00085 ± 0.00121  | -0.00115 ± 0.00321 | 0.02293 ± 0.01282  |
| eligible         | U minus replay         | 0.00310 ± 0.01148  | -0.00168 ± 0.00263 | 0.01493 ± 0.00929  |
| eligible         | normal_support minus Z | 0.01128 ± 0.01497  | -0.00017 ± 0.00310 | -0.00915 ± 0.01041 |
| eligible         | replay minus Z         | 0.01040 ± 0.00053  | -0.00057 ± 0.00213 | -0.01167 ± 0.01119 |

## Paired effects: query, eligible — VUS-PR

| Panel / rights   | Detector               | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------|:-------------------|:-------------------|:-------------------|
| eligible         | F minus Z              | -0.01355 ± 0.00698 | -0.00440 ± 0.00524 | 0.01893 ± 0.03624  |
| eligible         | F minus normal_support | -0.04957 ± 0.02717 | -0.00480 ± 0.00457 | 0.02478 ± 0.02099  |
| eligible         | F minus random_F       | 0.14051 ± 0.02415  | 0.09019 ± 0.01689  | 0.19281 ± 0.04309  |
| eligible         | U minus Z              | 0.02524 ± 0.02716  | 0.00019 ± 0.00366  | -0.00905 ± 0.01782 |
| eligible         | U minus fixed_state    | -0.00123 ± 0.00323 | 0.00082 ± 0.00082  | 0.00148 ± 0.00734  |
| eligible         | U minus ordinary32     | -0.00832 ± 0.00717 | 0.00234 ± 0.00452  | 0.02060 ± 0.00890  |
| eligible         | U minus replay         | -0.00449 ± 0.02652 | 0.00018 ± 0.00272  | 0.01300 ± 0.01052  |
| eligible         | normal_support minus Z | 0.03602 ± 0.03207  | 0.00040 ± 0.00069  | -0.00585 ± 0.01965 |
| eligible         | replay minus Z         | 0.02973 ± 0.00719  | 0.00001 ± 0.00093  | -0.02204 ± 0.00766 |

## Paired effects: query, eligible — VUS-ROC

| Panel / rights   | Detector               | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------|:-------------------|:-------------------|:-------------------|
| eligible         | F minus Z              | -0.01071 ± 0.01035 | -0.00233 ± 0.00482 | -0.00242 ± 0.00318 |
| eligible         | F minus normal_support | -0.02247 ± 0.01234 | -0.00188 ± 0.00178 | 0.00429 ± 0.00461  |
| eligible         | F minus random_F       | 0.19974 ± 0.02215  | 0.05363 ± 0.01147  | 0.18459 ± 0.01220  |
| eligible         | U minus Z              | 0.01292 ± 0.01197  | -0.00171 ± 0.00145 | 0.00110 ± 0.00213  |
| eligible         | U minus fixed_state    | -0.00173 ± 0.00267 | -0.00074 ± 0.00043 | 0.00021 ± 0.00268  |
| eligible         | U minus ordinary32     | -0.00015 ± 0.00127 | 0.00015 ± 0.00429  | 0.01220 ± 0.00527  |
| eligible         | U minus replay         | 0.00132 ± 0.01222  | -0.00095 ± 0.00335 | 0.00711 ± 0.00351  |
| eligible         | normal_support minus Z | 0.01176 ± 0.01496  | -0.00045 ± 0.00354 | -0.00671 ± 0.00550 |
| eligible         | replay minus Z         | 0.01160 ± 0.00103  | -0.00076 ± 0.00247 | -0.00601 ± 0.00539 |

## 3. response counterexamples (AUC)

|   end | contrast         | readout    | local             | system            |
|------:|:-----------------|:-----------|:------------------|:------------------|
|   191 | delay-clean      | deployed   | 0.90809 ± 0.01900 | 0.72419 ± 0.02652 |
|   191 | delay-clean      | peer_off   | 0.77519 ± 0.00774 | 0.63659 ± 0.01449 |
|   191 | delay-clean      | without_dc | 0.94227 ± 0.02300 | 0.79319 ± 0.04220 |
|   191 | delay-propagated | deployed   | 0.68578 ± 0.08372 | 0.63229 ± 0.04920 |
|   191 | delay-propagated | peer_off   | 0.41682 ± 0.00920 | 0.45253 ± 0.00420 |
|   191 | delay-propagated | without_dc | 0.52839 ± 0.03427 | 0.52106 ± 0.02227 |
|   191 | propagated-clean | deployed   | 0.80802 ± 0.04307 | 0.60336 ± 0.04870 |
|   191 | propagated-clean | peer_off   | 0.82626 ± 0.00196 | 0.67660 ± 0.00924 |
|   191 | propagated-clean | without_dc | 0.93326 ± 0.01547 | 0.77763 ± 0.03035 |
|   191 | weak-clean       | deployed   | 0.50905 ± 0.00215 | 0.50318 ± 0.00161 |
|   191 | weak-clean       | peer_off   | 0.50560 ± 0.00237 | 0.50234 ± 0.00077 |
|   191 | weak-clean       | without_dc | 0.50796 ± 0.00252 | 0.50283 ± 0.00197 |

## 3. state counterexamples (AUC)

|   end | contrast             | readout    | local             | system            |
|------:|:---------------------|:-----------|:------------------|:------------------|
|   120 | propagated-clean     | deployed   | 0.74360 ± 0.05456 | 0.86256 ± 0.03451 |
|   120 | propagated-clean     | peer_off   | 0.70956 ± 0.02220 | 0.85084 ± 0.02328 |
|   120 | propagated-clean     | without_dc | 0.95273 ± 0.01091 | 0.99248 ± 0.00451 |
|   120 | violation-clean      | deployed   | 0.71676 ± 0.14082 | 0.85673 ± 0.04750 |
|   120 | violation-clean      | peer_off   | 0.10898 ± 0.05163 | 0.75799 ± 0.03255 |
|   120 | violation-clean      | without_dc | 0.70099 ± 0.14485 | 0.98343 ± 0.00415 |
|   120 | violation-propagated | deployed   | 0.47638 ± 0.11032 | 0.49454 ± 0.02615 |
|   120 | violation-propagated | peer_off   | 0.01758 ± 0.00997 | 0.35992 ± 0.01817 |
|   120 | violation-propagated | without_dc | 0.11621 ± 0.05218 | 0.39912 ± 0.03731 |
|   191 | propagated-clean     | deployed   | 0.75347 ± 0.03814 | 0.99577 ± 0.00401 |
|   191 | propagated-clean     | peer_off   | 0.85771 ± 0.04554 | 0.96994 ± 0.02291 |
|   191 | propagated-clean     | without_dc | 0.99074 ± 0.00255 | 0.99993 ± 0.00013 |
|   191 | violation-clean      | deployed   | 1.00000 ± 0.00000 | 1.00000 ± 0.00000 |
|   191 | violation-clean      | peer_off   | 0.88762 ± 0.05123 | 0.97381 ± 0.02252 |
|   191 | violation-clean      | without_dc | 0.99707 ± 0.00263 | 1.00000 ± 0.00000 |
|   191 | violation-propagated | deployed   | 0.99971 ± 0.00041 | 0.95819 ± 0.01086 |
|   191 | violation-propagated | peer_off   | 0.56749 ± 0.02368 | 0.53331 ± 0.01494 |
|   191 | violation-propagated | without_dc | 0.58348 ± 0.03015 | 0.53765 ± 0.01874 |

## Normal own and full predictions, three-seed means

| domain   | arm               |   base_mse |     mse |   mse_change |   mean_nll_change |   precision_effect |   nll_change |
|:---------|:------------------|-----------:|--------:|-------------:|------------------:|-------------------:|-------------:|
| HAI      | coherent_full     |    0.83992 | 0.77611 |     -0.06381 |          -0.04118 |           -0.05526 |     -0.09644 |
| HAI      | increment_full    |    0.83765 | 0.76500 |     -0.07265 |          -0.05224 |           -0.03462 |     -0.08685 |
| HAI      | increment_joint   |    0.83041 | 0.76329 |     -0.06712 |          -0.04287 |           -0.05174 |     -0.09460 |
| HAI      | increment_uniform |    0.84303 | 0.79626 |     -0.04677 |          -0.04515 |           -0.03571 |     -0.08086 |
| TEP      | coherent_full     |    0.82811 | 0.61361 |     -0.21450 |          -0.16081 |           -0.24639 |     -0.40720 |
| TEP      | increment_full    |    0.83498 | 0.61297 |     -0.22201 |          -0.18485 |           -0.21775 |     -0.40260 |
| TEP      | increment_joint   |    0.83062 | 0.61365 |     -0.21697 |          -0.15359 |           -0.23877 |     -0.39236 |
| TEP      | increment_uniform |    0.83772 | 0.61307 |     -0.22465 |          -0.19120 |           -0.22603 |     -0.41723 |

## Complete trained controls on the fixed response banks

| arm                 |   delay-propagated |   violation-propagated |   weak-clean |
|:--------------------|-------------------:|-----------------------:|-------------:|
| increment_full      |            0.63229 |                0.95819 |      0.50318 |
| increment_joint     |            0.51212 |                0.56449 |      0.50092 |
| increment_time_prec |            0.58918 |                0.94864 |      0.50294 |
| increment_time_repr |            0.63157 |                0.94535 |      0.50198 |
| increment_uniform   |            0.64993 |                0.92831 |      0.50283 |

## SMD device distribution

Differences are averaged within device over seeds. The largest three positive gains are divided by total positive mass. All devices enter the mean, median and sign count.

| contrast                            |   n |     mean |   median |   wins |   ties |   losses |   top3_positive_share |
|:------------------------------------|----:|---------:|---------:|-------:|-------:|---------:|----------------------:|
| increment_full minus previous_state |  28 | -0.03597 | -0.01354 |      5 |      0 |       23 |               0.76829 |
| U minus Z                           |  28 | -0.01332 | -0.00499 |      8 |      0 |       20 |               0.75234 |
| U minus replay                      |  28 | -0.00304 |  0.00058 |     15 |      0 |       13 |               0.56770 |
| F minus normal_support              |  10 |  0.02720 |  0.01133 |      7 |      0 |        3 |               0.85515 |
| F minus random_F                    |  10 |  0.17845 |  0.20099 |     10 |      0 |        0 |               0.52806 |
| normal_support minus Z              |  10 | -0.00009 | -0.01314 |      2 |      0 |        8 |               1.00000 |

![Normal prediction increment, lag detection, and SMD event effects](mechanisms.png)

*TEP diagnostics reuse source selection records. The HAI panel excludes checkpoint-selection footprints. Each point in the first panel represents one source network. The delay curves average both archived noise settings and all three seeds.
