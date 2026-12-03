# Normal-source support for the conditional peer response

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
| Normal sources / target scaler                    | Prior predictive increment          | 0.42009 ± 0.01016 | 0.73611 ± 0.00127 | 0.24836 ± 0.01416 |
| Normal sources / target scaler                    | Original receiver                   | 0.36483 ± 0.01256 | 0.72332 ± 0.00368 | 0.11861 ± 0.01186 |
| Normal sources / target scaler                    | Directional projected-mean receiver | 0.36052 ± 0.00645 | 0.73147 ± 0.00090 | 0.19473 ± 0.01408 |
| Normal sources / target scaler                    | Source-supported peer response      | 0.43260 ± 0.01208 | 0.73618 ± 0.00113 | 0.28856 ± 0.01972 |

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
| Normal sources / target scaler                    | Prior predictive increment          | 0.63745 ± 0.00362 | 0.83320 ± 0.00111 | 0.76196 ± 0.01364 |
| Normal sources / target scaler                    | Original receiver                   | 0.58524 ± 0.01135 | 0.82430 ± 0.00207 | 0.70453 ± 0.02655 |
| Normal sources / target scaler                    | Directional projected-mean receiver | 0.60917 ± 0.00434 | 0.82717 ± 0.00098 | 0.79418 ± 0.00712 |
| Normal sources / target scaler                    | Source-supported peer response      | 0.64046 ± 0.00461 | 0.83321 ± 0.00104 | 0.76754 ± 0.01229 |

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
| Normal sources / target scaler                    | Prior predictive increment          | 0.44805 ± 0.00787 | 0.62917 ± 0.00222 | 0.28153 ± 0.01601 |
| Normal sources / target scaler                    | Original receiver                   | 0.36827 ± 0.00930 | 0.63174 ± 0.00314 | 0.14832 ± 0.01180 |
| Normal sources / target scaler                    | Directional projected-mean receiver | 0.36843 ± 0.00294 | 0.62612 ± 0.00135 | 0.23574 ± 0.01280 |
| Normal sources / target scaler                    | Source-supported peer response      | 0.45991 ± 0.01033 | 0.62914 ± 0.00213 | 0.30355 ± 0.02024 |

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
| Normal sources / target scaler                    | Prior predictive increment          | 0.66513 ± 0.00247 | 0.76397 ± 0.00145 | 0.83600 ± 0.01103 |
| Normal sources / target scaler                    | Original receiver                   | 0.59109 ± 0.01128 | 0.78397 ± 0.00405 | 0.77770 ± 0.01920 |
| Normal sources / target scaler                    | Directional projected-mean receiver | 0.60177 ± 0.00345 | 0.77802 ± 0.00266 | 0.83911 ± 0.00670 |
| Normal sources / target scaler                    | Source-supported peer response      | 0.66822 ± 0.00352 | 0.76397 ± 0.00139 | 0.83768 ± 0.01026 |

## 2. Isolated QUERY, all — AP

| Panel / rights   | Detector                          | PSM               | SWaT              | SMD               |
|:-----------------|:----------------------------------|:------------------|:------------------|:------------------|
| all              | Frozen source (Z)                 | 0.43989 ± 0.01917 | 0.80957 ± 0.00142 | 0.33765 ± 0.02707 |
| all              | Robust mixed update with replay   | 0.45560 ± 0.03199 | 0.80821 ± 0.00278 | 0.31937 ± 0.01709 |
| all              | Gaussian mixed update with replay | 0.44936 ± 0.01679 | 0.80979 ± 0.00204 | 0.31742 ± 0.01769 |
| all              | Gaussian target-only update       | 0.45366 ± 0.02616 | 0.80976 ± 0.00183 | 0.30835 ± 0.01119 |
| all              | Robust replay with fixed state    | 0.45823 ± 0.03338 | 0.80901 ± 0.00343 | 0.31810 ± 0.01831 |

## 2. Isolated QUERY, all — ROC-AUC

| Panel / rights   | Detector                          | PSM               | SWaT              | SMD               |
|:-----------------|:----------------------------------|:------------------|:------------------|:------------------|
| all              | Frozen source (Z)                 | 0.67261 ± 0.01208 | 0.88088 ± 0.00183 | 0.77353 ± 0.01531 |
| all              | Robust mixed update with replay   | 0.68285 ± 0.02308 | 0.87841 ± 0.00367 | 0.76523 ± 0.01325 |
| all              | Gaussian mixed update with replay | 0.67507 ± 0.01302 | 0.88001 ± 0.00321 | 0.76574 ± 0.00909 |
| all              | Gaussian target-only update       | 0.67814 ± 0.01961 | 0.87941 ± 0.00302 | 0.76112 ± 0.00650 |
| all              | Robust replay with fixed state    | 0.68518 ± 0.02242 | 0.87939 ± 0.00417 | 0.76361 ± 0.01430 |

## 2. Isolated QUERY, all — VUS-PR

| Panel / rights   | Detector                          | PSM               | SWaT              | SMD               |
|:-----------------|:----------------------------------|:------------------|:------------------|:------------------|
| all              | Frozen source (Z)                 | 0.47115 ± 0.01837 | 0.74468 ± 0.00201 | 0.35093 ± 0.02822 |
| all              | Robust mixed update with replay   | 0.48765 ± 0.03223 | 0.74465 ± 0.00275 | 0.33285 ± 0.01669 |
| all              | Gaussian mixed update with replay | 0.48059 ± 0.01592 | 0.74351 ± 0.00331 | 0.33079 ± 0.01777 |
| all              | Gaussian target-only update       | 0.48439 ± 0.02556 | 0.74272 ± 0.00298 | 0.32096 ± 0.01104 |
| all              | Robust replay with fixed state    | 0.49060 ± 0.03424 | 0.74447 ± 0.00314 | 0.33150 ± 0.01717 |

## 2. Isolated QUERY, all — VUS-ROC

| Panel / rights   | Detector                          | PSM               | SWaT              | SMD               |
|:-----------------|:----------------------------------|:------------------|:------------------|:------------------|
| all              | Frozen source (Z)                 | 0.69933 ± 0.01084 | 0.84912 ± 0.00213 | 0.84573 ± 0.01130 |
| all              | Robust mixed update with replay   | 0.70954 ± 0.02226 | 0.84737 ± 0.00344 | 0.83901 ± 0.00951 |
| all              | Gaussian mixed update with replay | 0.70213 ± 0.01214 | 0.84801 ± 0.00370 | 0.84166 ± 0.00750 |
| all              | Gaussian target-only update       | 0.70443 ± 0.01878 | 0.84719 ± 0.00350 | 0.83782 ± 0.00525 |
| all              | Robust replay with fixed state    | 0.71181 ± 0.02231 | 0.84804 ± 0.00370 | 0.83789 ± 0.00992 |

## 2. Isolated QUERY, eligible — AP

| Panel / rights   | Detector                          | PSM               | SWaT              | SMD               |
|:-----------------|:----------------------------------|:------------------|:------------------|:------------------|
| eligible         | Frozen source (Z)                 | 0.43989 ± 0.01917 | 0.80957 ± 0.00142 | 0.38347 ± 0.04901 |
| eligible         | Robust mixed update with replay   | 0.45560 ± 0.03199 | 0.80821 ± 0.00278 | 0.36048 ± 0.02740 |
| eligible         | Gaussian mixed update with replay | 0.44936 ± 0.01679 | 0.80979 ± 0.00204 | 0.35977 ± 0.03522 |
| eligible         | Gaussian target-only update       | 0.45366 ± 0.02616 | 0.80976 ± 0.00183 | 0.34795 ± 0.03262 |
| eligible         | Robust replay with fixed state    | 0.45823 ± 0.03338 | 0.80901 ± 0.00343 | 0.35939 ± 0.02940 |
| eligible         | Normal support continuation       | 0.46194 ± 0.04048 | 0.81065 ± 0.00078 | 0.32350 ± 0.01911 |
| eligible         | Single-event adaptation (F)       | 0.42764 ± 0.02080 | 0.80655 ± 0.00178 | 0.35733 ± 0.02655 |
| eligible         | Single-event F, random network    | 0.30294 ± 0.00442 | 0.81571 ± 0.00214 | 0.22030 ± 0.00611 |

## 2. Isolated QUERY, eligible — ROC-AUC

| Panel / rights   | Detector                          | PSM               | SWaT              | SMD               |
|:-----------------|:----------------------------------|:------------------|:------------------|:------------------|
| eligible         | Frozen source (Z)                 | 0.67261 ± 0.01208 | 0.88088 ± 0.00183 | 0.78539 ± 0.02094 |
| eligible         | Robust mixed update with replay   | 0.68285 ± 0.02308 | 0.87841 ± 0.00367 | 0.77988 ± 0.02265 |
| eligible         | Gaussian mixed update with replay | 0.67507 ± 0.01302 | 0.88001 ± 0.00321 | 0.77447 ± 0.01244 |
| eligible         | Gaussian target-only update       | 0.67814 ± 0.01961 | 0.87941 ± 0.00302 | 0.76735 ± 0.01175 |
| eligible         | Robust replay with fixed state    | 0.68518 ± 0.02242 | 0.87939 ± 0.00417 | 0.77884 ± 0.02327 |
| eligible         | Normal support continuation       | 0.67922 ± 0.02655 | 0.88082 ± 0.00198 | 0.76656 ± 0.01774 |
| eligible         | Single-event adaptation (F)       | 0.66083 ± 0.01604 | 0.87825 ± 0.00261 | 0.77538 ± 0.01698 |
| eligible         | Single-event F, random network    | 0.53262 ± 0.00552 | 0.87516 ± 0.00040 | 0.57325 ± 0.00395 |

## 2. Isolated QUERY, eligible — VUS-PR

| Panel / rights   | Detector                          | PSM               | SWaT              | SMD               |
|:-----------------|:----------------------------------|:------------------|:------------------|:------------------|
| eligible         | Frozen source (Z)                 | 0.47115 ± 0.01837 | 0.74468 ± 0.00201 | 0.39846 ± 0.05235 |
| eligible         | Robust mixed update with replay   | 0.48765 ± 0.03223 | 0.74465 ± 0.00275 | 0.37038 ± 0.02706 |
| eligible         | Gaussian mixed update with replay | 0.48059 ± 0.01592 | 0.74351 ± 0.00331 | 0.36941 ± 0.03683 |
| eligible         | Gaussian target-only update       | 0.48439 ± 0.02556 | 0.74272 ± 0.00298 | 0.35548 ± 0.03623 |
| eligible         | Robust replay with fixed state    | 0.49060 ± 0.03424 | 0.74447 ± 0.00314 | 0.36996 ± 0.02760 |
| eligible         | Normal support continuation       | 0.49497 ± 0.04111 | 0.74453 ± 0.00180 | 0.33676 ± 0.01868 |
| eligible         | Single-event adaptation (F)       | 0.45923 ± 0.02103 | 0.74476 ± 0.00355 | 0.36772 ± 0.02859 |
| eligible         | Single-event F, random network    | 0.31965 ± 0.00316 | 0.61873 ± 0.00156 | 0.21994 ± 0.00445 |

## 2. Isolated QUERY, eligible — VUS-ROC

| Panel / rights   | Detector                          | PSM               | SWaT              | SMD               |
|:-----------------|:----------------------------------|:------------------|:------------------|:------------------|
| eligible         | Frozen source (Z)                 | 0.69933 ± 0.01084 | 0.84912 ± 0.00213 | 0.86450 ± 0.01317 |
| eligible         | Robust mixed update with replay   | 0.70954 ± 0.02226 | 0.84737 ± 0.00344 | 0.85828 ± 0.01454 |
| eligible         | Gaussian mixed update with replay | 0.70213 ± 0.01214 | 0.84801 ± 0.00370 | 0.85901 ± 0.00846 |
| eligible         | Gaussian target-only update       | 0.70443 ± 0.01878 | 0.84719 ± 0.00350 | 0.85507 ± 0.00769 |
| eligible         | Robust replay with fixed state    | 0.71181 ± 0.02231 | 0.84804 ± 0.00370 | 0.85830 ± 0.01407 |
| eligible         | Normal support continuation       | 0.70739 ± 0.02577 | 0.84865 ± 0.00257 | 0.84843 ± 0.01209 |
| eligible         | Single-event adaptation (F)       | 0.68921 ± 0.01521 | 0.84796 ± 0.00468 | 0.85767 ± 0.00987 |
| eligible         | Single-event F, random network    | 0.48961 ± 0.00127 | 0.77557 ± 0.00548 | 0.69960 ± 0.00490 |

## 3. Matched detection ablations — AP

| Panel / rights          | Detector                                      | PSM               | SWaT              | SMD               |
|:------------------------|:----------------------------------------------|:------------------|:------------------|:------------------|
| Matched source training | Source-supported peer response                | 0.43260 ± 0.01208 | 0.73618 ± 0.00113 | 0.28856 ± 0.01972 |
| Matched source training | Unrestricted response, matched dispersion fit | 0.42031 ± 0.01041 | 0.73614 ± 0.00130 | 0.24843 ± 0.01408 |
| Matched source training | Time-domain representation                    | 0.44090 ± 0.00239 | 0.73807 ± 0.00205 | 0.28443 ± 0.01222 |
| Matched source training | Time-diagonal precision                       | 0.48834 ± 0.01684 | 0.74109 ± 0.00105 | 0.28055 ± 0.00697 |
| Same weights            | Own forecast, same fitted precision           | 0.47431 ± 0.00808 | 0.73685 ± 0.00103 | 0.27735 ± 0.02280 |

## 3. Matched detection ablations — ROC-AUC

| Panel / rights          | Detector                                      | PSM               | SWaT              | SMD               |
|:------------------------|:----------------------------------------------|:------------------|:------------------|:------------------|
| Matched source training | Source-supported peer response                | 0.64046 ± 0.00461 | 0.83321 ± 0.00104 | 0.76754 ± 0.01229 |
| Matched source training | Unrestricted response, matched dispersion fit | 0.63759 ± 0.00378 | 0.83323 ± 0.00115 | 0.76199 ± 0.01360 |
| Matched source training | Time-domain representation                    | 0.64426 ± 0.00105 | 0.83455 ± 0.00170 | 0.76284 ± 0.00421 |
| Matched source training | Time-diagonal precision                       | 0.67695 ± 0.01310 | 0.83355 ± 0.00183 | 0.76887 ± 0.00259 |
| Same weights            | Own forecast, same fitted precision           | 0.67170 ± 0.00518 | 0.83346 ± 0.00122 | 0.74715 ± 0.01216 |

## 3. Matched detection ablations — VUS-PR

| Panel / rights          | Detector                                      | PSM               | SWaT              | SMD               |
|:------------------------|:----------------------------------------------|:------------------|:------------------|:------------------|
| Matched source training | Source-supported peer response                | 0.45991 ± 0.01033 | 0.62914 ± 0.00213 | 0.30355 ± 0.02024 |
| Matched source training | Unrestricted response, matched dispersion fit | 0.44831 ± 0.00821 | 0.62920 ± 0.00225 | 0.28159 ± 0.01596 |
| Matched source training | Time-domain representation                    | 0.46684 ± 0.00216 | 0.63120 ± 0.00353 | 0.29901 ± 0.01117 |
| Matched source training | Time-diagonal precision                       | 0.49724 ± 0.01379 | 0.47346 ± 0.01147 | 0.27064 ± 0.00794 |
| Same weights            | Own forecast, same fitted precision           | 0.49970 ± 0.01106 | 0.63137 ± 0.00280 | 0.28656 ± 0.02479 |

## 3. Matched detection ablations — VUS-ROC

| Panel / rights          | Detector                                      | PSM               | SWaT              | SMD               |
|:------------------------|:----------------------------------------------|:------------------|:------------------|:------------------|
| Matched source training | Source-supported peer response                | 0.66822 ± 0.00352 | 0.76397 ± 0.00139 | 0.83768 ± 0.01026 |
| Matched source training | Unrestricted response, matched dispersion fit | 0.66532 ± 0.00271 | 0.76400 ± 0.00149 | 0.83602 ± 0.01100 |
| Matched source training | Time-domain representation                    | 0.67121 ± 0.00069 | 0.76525 ± 0.00174 | 0.83312 ± 0.00375 |
| Matched source training | Time-diagonal precision                       | 0.68957 ± 0.01075 | 0.65957 ± 0.01100 | 0.83135 ± 0.00227 |
| Same weights            | Own forecast, same fitted precision           | 0.69511 ± 0.00775 | 0.76325 ± 0.00139 | 0.82476 ± 0.00999 |

## Paired effects: public, all — AP

| Panel / rights   | Detector                               | PSM                | SWaT               | SMD               |
|:-----------------|:---------------------------------------|:-------------------|:-------------------|:------------------|
| all              | envelope_full minus envelope_time_prec | -0.05574 ± 0.00572 | -0.00491 ± 0.00144 | 0.00801 ± 0.01428 |
| all              | envelope_full minus envelope_time_repr | -0.00829 ± 0.01384 | -0.00188 ± 0.00187 | 0.00413 ± 0.02512 |
| all              | envelope_full minus envelope_uncapped  | 0.01229 ± 0.00170  | 0.00005 ± 0.00024  | 0.04013 ± 0.00678 |
| all              | envelope_full minus no_peer_response   | -0.04170 ± 0.01829 | -0.00067 ± 0.00011 | 0.01121 ± 0.00402 |
| all              | envelope_full minus old_directional    | 0.07209 ± 0.00918  | 0.00472 ± 0.00099  | 0.09383 ± 0.03349 |
| all              | envelope_full minus previous_state     | 0.01251 ± 0.00197  | 0.00007 ± 0.00021  | 0.04020 ± 0.00671 |

## Paired effects: public, all — ROC-AUC

| Panel / rights   | Detector                               | PSM                | SWaT               | SMD                |
|:-----------------|:---------------------------------------|:-------------------|:-------------------|:-------------------|
| all              | envelope_full minus envelope_time_prec | -0.03649 ± 0.00963 | -0.00034 ± 0.00211 | -0.00133 ± 0.01029 |
| all              | envelope_full minus envelope_time_repr | -0.00380 ± 0.00501 | -0.00134 ± 0.00211 | 0.00470 ± 0.01363  |
| all              | envelope_full minus envelope_uncapped  | 0.00287 ± 0.00103  | -0.00002 ± 0.00011 | 0.00554 ± 0.00249  |
| all              | envelope_full minus no_peer_response   | -0.03124 ± 0.00850 | -0.00024 ± 0.00019 | 0.02039 ± 0.00153  |
| all              | envelope_full minus old_directional    | 0.03129 ± 0.00357  | 0.00604 ± 0.00156  | -0.02664 ± 0.01940 |
| all              | envelope_full minus previous_state     | 0.00301 ± 0.00112  | 0.00001 ± 0.00008  | 0.00558 ± 0.00251  |

## Paired effects: public, all — VUS-PR

| Panel / rights   | Detector                               | PSM                | SWaT               | SMD               |
|:-----------------|:---------------------------------------|:-------------------|:-------------------|:------------------|
| all              | envelope_full minus envelope_time_prec | -0.03733 ± 0.00373 | 0.15568 ± 0.01050  | 0.03291 ± 0.01357 |
| all              | envelope_full minus envelope_time_repr | -0.00693 ± 0.01234 | -0.00206 ± 0.00409 | 0.00454 ± 0.02523 |
| all              | envelope_full minus envelope_uncapped  | 0.01160 ± 0.00216  | -0.00006 ± 0.00023 | 0.02196 ± 0.00775 |
| all              | envelope_full minus no_peer_response   | -0.03978 ± 0.02100 | -0.00223 ± 0.00101 | 0.01698 ± 0.00529 |
| all              | envelope_full minus old_directional    | 0.09148 ± 0.00814  | 0.00302 ± 0.00127  | 0.06781 ± 0.03281 |
| all              | envelope_full minus previous_state     | 0.01186 ± 0.00248  | -0.00003 ± 0.00020 | 0.02202 ± 0.00769 |

## Paired effects: public, all — VUS-ROC

| Panel / rights   | Detector                               | PSM                | SWaT               | SMD                |
|:-----------------|:---------------------------------------|:-------------------|:-------------------|:-------------------|
| all              | envelope_full minus envelope_time_prec | -0.02135 ± 0.00805 | 0.10440 ± 0.01104  | 0.00633 ± 0.00832  |
| all              | envelope_full minus envelope_time_repr | -0.00299 ± 0.00322 | -0.00128 ± 0.00198 | 0.00456 ± 0.01158  |
| all              | envelope_full minus envelope_uncapped  | 0.00290 ± 0.00134  | -0.00003 ± 0.00010 | 0.00166 ± 0.00292  |
| all              | envelope_full minus no_peer_response   | -0.02689 ± 0.01075 | 0.00072 ± 0.00016  | 0.01292 ± 0.00142  |
| all              | envelope_full minus old_directional    | 0.06646 ± 0.00039  | -0.01405 ± 0.00266 | -0.00143 ± 0.01696 |
| all              | envelope_full minus previous_state     | 0.00310 ± 0.00141  | 0.00000 ± 0.00006  | 0.00168 ± 0.00292  |

## Paired effects: query, all — AP

| Panel / rights   | Detector            | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------|:-------------------|:-------------------|:-------------------|
| all              | U minus Z           | 0.01572 ± 0.01580  | -0.00137 ± 0.00151 | -0.01828 ± 0.01866 |
| all              | U minus fixed_state | -0.00263 ± 0.00311 | -0.00080 ± 0.00066 | 0.00127 ± 0.00311  |
| all              | U minus ordinary32  | 0.00194 ± 0.01111  | -0.00155 ± 0.00182 | 0.01102 ± 0.00950  |
| all              | U minus replay      | 0.00624 ± 0.01520  | -0.00158 ± 0.00157 | 0.00195 ± 0.01014  |
| all              | replay minus Z      | 0.00947 ± 0.00690  | 0.00021 ± 0.00165  | -0.02024 ± 0.01001 |

## Paired effects: query, all — ROC-AUC

| Panel / rights   | Detector            | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------|:-------------------|:-------------------|:-------------------|
| all              | U minus Z           | 0.01023 ± 0.01146  | -0.00247 ± 0.00184 | -0.00830 ± 0.00749 |
| all              | U minus fixed_state | -0.00234 ± 0.00274 | -0.00098 ± 0.00051 | 0.00162 ± 0.00173  |
| all              | U minus ordinary32  | 0.00470 ± 0.00465  | -0.00101 ± 0.00284 | 0.00411 ± 0.00825  |
| all              | U minus replay      | 0.00777 ± 0.01014  | -0.00160 ± 0.00256 | -0.00050 ± 0.00694 |
| all              | replay minus Z      | 0.00246 ± 0.00177  | -0.00087 ± 0.00229 | -0.00779 ± 0.00622 |

## Paired effects: query, all — VUS-PR

| Panel / rights   | Detector            | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------|:-------------------|:-------------------|:-------------------|
| all              | U minus Z           | 0.01651 ± 0.01705  | -0.00003 ± 0.00333 | -0.01808 ± 0.01944 |
| all              | U minus fixed_state | -0.00295 ± 0.00336 | 0.00019 ± 0.00055  | 0.00135 ± 0.00310  |
| all              | U minus ordinary32  | 0.00327 ± 0.01165  | 0.00193 ± 0.00474  | 0.01189 ± 0.00934  |
| all              | U minus replay      | 0.00706 ± 0.01633  | 0.00114 ± 0.00372  | 0.00207 ± 0.00924  |
| all              | replay minus Z      | 0.00944 ± 0.00690  | -0.00117 ± 0.00141 | -0.02015 ± 0.01136 |

## Paired effects: query, all — VUS-ROC

| Panel / rights   | Detector            | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------|:-------------------|:-------------------|:-------------------|
| all              | U minus Z           | 0.01020 ± 0.01216  | -0.00175 ± 0.00138 | -0.00672 ± 0.00590 |
| all              | U minus fixed_state | -0.00228 ± 0.00213 | -0.00067 ± 0.00027 | 0.00113 ± 0.00111  |
| all              | U minus ordinary32  | 0.00511 ± 0.00485  | 0.00019 ± 0.00396  | 0.00120 ± 0.00470  |
| all              | U minus replay      | 0.00741 ± 0.01033  | -0.00064 ± 0.00332 | -0.00264 ± 0.00395 |
| all              | replay minus Z      | 0.00279 ± 0.00210  | -0.00111 ± 0.00270 | -0.00407 ± 0.00402 |

## Paired effects: query, eligible — AP

| Panel / rights   | Detector               | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------|:-------------------|:-------------------|:-------------------|
| eligible         | F minus Z              | -0.01225 ± 0.00278 | -0.00303 ± 0.00320 | -0.02614 ± 0.03138 |
| eligible         | F minus normal_support | -0.03430 ± 0.02032 | -0.00410 ± 0.00167 | 0.03384 ± 0.01399  |
| eligible         | F minus random_F       | 0.12470 ± 0.02514  | -0.00917 ± 0.00304 | 0.13704 ± 0.02502  |
| eligible         | U minus Z              | 0.01572 ± 0.01580  | -0.00137 ± 0.00151 | -0.02299 ± 0.03320 |
| eligible         | U minus fixed_state    | -0.00263 ± 0.00311 | -0.00080 ± 0.00066 | 0.00109 ± 0.00542  |
| eligible         | U minus ordinary32     | 0.00194 ± 0.01111  | -0.00155 ± 0.00182 | 0.01253 ± 0.02664  |
| eligible         | U minus replay         | 0.00624 ± 0.01520  | -0.00158 ± 0.00157 | 0.00071 ± 0.02418  |
| eligible         | normal_support minus Z | 0.02205 ± 0.02275  | 0.00107 ± 0.00189  | -0.05998 ± 0.03001 |
| eligible         | replay minus Z         | 0.00947 ± 0.00690  | 0.00021 ± 0.00165  | -0.02370 ± 0.01396 |

## Paired effects: query, eligible — ROC-AUC

| Panel / rights   | Detector               | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------|:-------------------|:-------------------|:-------------------|
| eligible         | F minus Z              | -0.01179 ± 0.00576 | -0.00264 ± 0.00412 | -0.01000 ± 0.00827 |
| eligible         | F minus normal_support | -0.01839 ± 0.01281 | -0.00257 ± 0.00167 | 0.00882 ± 0.00106  |
| eligible         | F minus random_F       | 0.12821 ± 0.02144  | 0.00308 ± 0.00299  | 0.20213 ± 0.01564  |
| eligible         | U minus Z              | 0.01023 ± 0.01146  | -0.00247 ± 0.00184 | -0.00550 ± 0.00706 |
| eligible         | U minus fixed_state    | -0.00234 ± 0.00274 | -0.00098 ± 0.00051 | 0.00105 ± 0.00353  |
| eligible         | U minus ordinary32     | 0.00470 ± 0.00465  | -0.00101 ± 0.00284 | 0.01253 ± 0.01194  |
| eligible         | U minus replay         | 0.00777 ± 0.01014  | -0.00160 ± 0.00256 | 0.00542 ± 0.01196  |
| eligible         | normal_support minus Z | 0.00661 ± 0.01451  | -0.00006 ± 0.00283 | -0.01883 ± 0.00734 |
| eligible         | replay minus Z         | 0.00246 ± 0.00177  | -0.00087 ± 0.00229 | -0.01092 ± 0.00855 |

## Paired effects: query, eligible — VUS-PR

| Panel / rights   | Detector               | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------|:-------------------|:-------------------|:-------------------|
| eligible         | F minus Z              | -0.01192 ± 0.00341 | 0.00008 ± 0.00433  | -0.03074 ± 0.03350 |
| eligible         | F minus normal_support | -0.03574 ± 0.02086 | 0.00024 ± 0.00317  | 0.03096 ± 0.01442  |
| eligible         | F minus random_F       | 0.13958 ± 0.02419  | 0.12603 ± 0.00406  | 0.14778 ± 0.02552  |
| eligible         | U minus Z              | 0.01651 ± 0.01705  | -0.00003 ± 0.00333 | -0.02807 ± 0.03452 |
| eligible         | U minus fixed_state    | -0.00295 ± 0.00336 | 0.00019 ± 0.00055  | 0.00042 ± 0.00638  |
| eligible         | U minus ordinary32     | 0.00327 ± 0.01165  | 0.00193 ± 0.00474  | 0.01490 ± 0.02862  |
| eligible         | U minus replay         | 0.00706 ± 0.01633  | 0.00114 ± 0.00372  | 0.00098 ± 0.02407  |
| eligible         | normal_support minus Z | 0.02383 ± 0.02419  | -0.00016 ± 0.00117 | -0.06170 ± 0.03406 |
| eligible         | replay minus Z         | 0.00944 ± 0.00690  | -0.00117 ± 0.00141 | -0.02905 ± 0.01590 |

## Paired effects: query, eligible — VUS-ROC

| Panel / rights   | Detector               | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------|:-------------------|:-------------------|:-------------------|
| eligible         | F minus Z              | -0.01013 ± 0.00558 | -0.00116 ± 0.00596 | -0.00683 ± 0.00545 |
| eligible         | F minus normal_support | -0.01818 ± 0.01284 | -0.00069 ± 0.00240 | 0.00924 ± 0.00229  |
| eligible         | F minus random_F       | 0.19960 ± 0.01641  | 0.07239 ± 0.00747  | 0.15807 ± 0.01125  |
| eligible         | U minus Z              | 0.01020 ± 0.01216  | -0.00175 ± 0.00138 | -0.00622 ± 0.00497 |
| eligible         | U minus fixed_state    | -0.00228 ± 0.00213 | -0.00067 ± 0.00027 | -0.00002 ± 0.00264 |
| eligible         | U minus ordinary32     | 0.00511 ± 0.00485  | 0.00019 ± 0.00396  | 0.00321 ± 0.00753  |
| eligible         | U minus replay         | 0.00741 ± 0.01033  | -0.00064 ± 0.00332 | -0.00073 ± 0.00705 |
| eligible         | normal_support minus Z | 0.00805 ± 0.01502  | -0.00047 ± 0.00356 | -0.01607 ± 0.00427 |
| eligible         | replay minus Z         | 0.00279 ± 0.00210  | -0.00111 ± 0.00270 | -0.00548 ± 0.00472 |

## 3. response counterexamples (AUC)

|   end | contrast         | readout    | local             | system            |
|------:|:-----------------|:-----------|:------------------|:------------------|
|   191 | delay-clean      | deployed   | 0.90799 ± 0.01913 | 0.72015 ± 0.02505 |
|   191 | delay-clean      | peer_off   | 0.77519 ± 0.00774 | 0.63663 ± 0.01452 |
|   191 | delay-clean      | without_dc | 0.94208 ± 0.02318 | 0.79099 ± 0.04172 |
|   191 | delay-propagated | deployed   | 0.67808 ± 0.08239 | 0.62185 ± 0.04685 |
|   191 | delay-propagated | peer_off   | 0.41682 ± 0.00920 | 0.45256 ± 0.00423 |
|   191 | delay-propagated | without_dc | 0.52704 ± 0.03364 | 0.51967 ± 0.02166 |
|   191 | propagated-clean | deployed   | 0.81455 ± 0.03735 | 0.60591 ± 0.04614 |
|   191 | propagated-clean | peer_off   | 0.82626 ± 0.00196 | 0.67669 ± 0.00927 |
|   191 | propagated-clean | without_dc | 0.93367 ± 0.01563 | 0.77576 ± 0.02991 |
|   191 | weak-clean       | deployed   | 0.50898 ± 0.00219 | 0.50315 ± 0.00158 |
|   191 | weak-clean       | peer_off   | 0.50560 ± 0.00237 | 0.50240 ± 0.00070 |
|   191 | weak-clean       | without_dc | 0.50810 ± 0.00246 | 0.50282 ± 0.00198 |

## 3. state counterexamples (AUC)

|   end | contrast             | readout    | local             | system            |
|------:|:---------------------|:-----------|:------------------|:------------------|
|   120 | propagated-clean     | deployed   | 0.74360 ± 0.05456 | 0.86230 ± 0.03411 |
|   120 | propagated-clean     | peer_off   | 0.70956 ± 0.02220 | 0.85080 ± 0.02312 |
|   120 | propagated-clean     | without_dc | 0.95273 ± 0.01091 | 0.99244 ± 0.00451 |
|   120 | violation-clean      | deployed   | 0.71676 ± 0.14082 | 0.85655 ± 0.04738 |
|   120 | violation-clean      | peer_off   | 0.10898 ± 0.05163 | 0.75788 ± 0.03255 |
|   120 | violation-clean      | without_dc | 0.70099 ± 0.14485 | 0.98333 ± 0.00425 |
|   120 | violation-propagated | deployed   | 0.47638 ± 0.11032 | 0.49439 ± 0.02598 |
|   120 | violation-propagated | peer_off   | 0.01758 ± 0.00997 | 0.36006 ± 0.01817 |
|   120 | violation-propagated | without_dc | 0.11621 ± 0.05218 | 0.39931 ± 0.03735 |
|   191 | propagated-clean     | deployed   | 0.75347 ± 0.03814 | 0.99595 ± 0.00375 |
|   191 | propagated-clean     | peer_off   | 0.85771 ± 0.04554 | 0.96987 ± 0.02291 |
|   191 | propagated-clean     | without_dc | 0.99074 ± 0.00255 | 0.99993 ± 0.00013 |
|   191 | violation-clean      | deployed   | 1.00000 ± 0.00000 | 1.00000 ± 0.00000 |
|   191 | violation-clean      | peer_off   | 0.88762 ± 0.05123 | 0.97378 ± 0.02257 |
|   191 | violation-clean      | without_dc | 0.99707 ± 0.00263 | 1.00000 ± 0.00000 |
|   191 | violation-propagated | deployed   | 0.99971 ± 0.00041 | 0.95841 ± 0.01070 |
|   191 | violation-propagated | peer_off   | 0.56749 ± 0.02368 | 0.53317 ± 0.01501 |
|   191 | violation-propagated | without_dc | 0.58348 ± 0.03015 | 0.53780 ± 0.01861 |

## Fixed and independently generated records

| records   | bank     | arm                | contrast             | unit   |    mean |     std |   count |
|:----------|:---------|:-------------------|:---------------------|:-------|--------:|--------:|--------:|
| archived  | response | envelope_full      | delay-propagated     | system | 0.62185 | 0.04685 |       3 |
| archived  | response | envelope_full      | weak-clean           | system | 0.50315 | 0.00158 |       3 |
| archived  | response | envelope_time_prec | delay-propagated     | system | 0.58175 | 0.02038 |       3 |
| archived  | response | envelope_time_prec | weak-clean           | system | 0.50291 | 0.00182 |       3 |
| archived  | response | envelope_time_repr | delay-propagated     | system | 0.62117 | 0.03753 |       3 |
| archived  | response | envelope_time_repr | weak-clean           | system | 0.50203 | 0.00088 |       3 |
| archived  | response | envelope_uncapped  | delay-propagated     | system | 0.63218 | 0.04927 |       3 |
| archived  | response | envelope_uncapped  | weak-clean           | system | 0.50318 | 0.00161 |       3 |
| archived  | state    | envelope_full      | violation-propagated | system | 0.95841 | 0.01070 |       3 |
| archived  | state    | envelope_time_prec | violation-propagated | system | 0.94857 | 0.01190 |       3 |
| archived  | state    | envelope_time_repr | violation-propagated | system | 0.94546 | 0.02511 |       3 |
| archived  | state    | envelope_uncapped  | violation-propagated | system | 0.95812 | 0.01075 |       3 |
| new_draws | response | envelope_full      | delay-propagated     | system | 0.64567 | 0.04569 |       3 |
| new_draws | response | envelope_full      | weak-clean           | system | 0.50436 | 0.00124 |       3 |
| new_draws | response | envelope_time_prec | delay-propagated     | system | 0.60036 | 0.02347 |       3 |
| new_draws | response | envelope_time_prec | weak-clean           | system | 0.50443 | 0.00202 |       3 |
| new_draws | response | envelope_time_repr | delay-propagated     | system | 0.65120 | 0.03651 |       3 |
| new_draws | response | envelope_time_repr | weak-clean           | system | 0.50334 | 0.00043 |       3 |
| new_draws | response | envelope_uncapped  | delay-propagated     | system | 0.65910 | 0.04842 |       3 |
| new_draws | response | envelope_uncapped  | weak-clean           | system | 0.50442 | 0.00126 |       3 |
| new_draws | state    | envelope_full      | violation-propagated | system | 0.96108 | 0.01173 |       3 |
| new_draws | state    | envelope_time_prec | violation-propagated | system | 0.95906 | 0.00890 |       3 |
| new_draws | state    | envelope_time_repr | violation-propagated | system | 0.96090 | 0.01315 |       3 |
| new_draws | state    | envelope_uncapped  | violation-propagated | system | 0.96101 | 0.01175 |       3 |
