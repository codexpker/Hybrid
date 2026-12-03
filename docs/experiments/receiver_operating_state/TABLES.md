# Operating-state receiver comparison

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
| Normal sources / target scaler                    | Original receiver                   | 0.36483 ± 0.01256 | 0.72332 ± 0.00368 | 0.11861 ± 0.01186 |
| Normal sources / target scaler                    | Directional projected-mean receiver | 0.36052 ± 0.00645 | 0.73147 ± 0.00090 | 0.19473 ± 0.01408 |
| Normal sources / target scaler                    | Continuous operating state          | 0.41107 ± 0.02533 | 0.73001 ± 0.00553 | 0.22791 ± 0.01543 |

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
| Normal sources / target scaler                    | Original receiver                   | 0.58524 ± 0.01135 | 0.82430 ± 0.00207 | 0.70453 ± 0.02655 |
| Normal sources / target scaler                    | Directional projected-mean receiver | 0.60917 ± 0.00434 | 0.82717 ± 0.00098 | 0.79418 ± 0.00712 |
| Normal sources / target scaler                    | Continuous operating state          | 0.60320 ± 0.01463 | 0.82787 ± 0.00725 | 0.76070 ± 0.01940 |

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
| Normal sources / target scaler                    | Original receiver                   | 0.36827 ± 0.00930 | 0.63174 ± 0.00314 | 0.14832 ± 0.01180 |
| Normal sources / target scaler                    | Directional projected-mean receiver | 0.36843 ± 0.00294 | 0.62612 ± 0.00135 | 0.23574 ± 0.01280 |
| Normal sources / target scaler                    | Continuous operating state          | 0.44644 ± 0.02382 | 0.63688 ± 0.00525 | 0.25974 ± 0.02331 |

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
| Normal sources / target scaler                    | Original receiver                   | 0.59109 ± 0.01128 | 0.78397 ± 0.00405 | 0.77770 ± 0.01920 |
| Normal sources / target scaler                    | Directional projected-mean receiver | 0.60177 ± 0.00345 | 0.77802 ± 0.00266 | 0.83911 ± 0.00670 |
| Normal sources / target scaler                    | Continuous operating state          | 0.64168 ± 0.01262 | 0.78267 ± 0.00162 | 0.83617 ± 0.01659 |

## 2. Isolated QUERY, all — AP

| Panel / rights   | Detector    | PSM               | SWaT              | SMD               |
|:-----------------|:------------|:------------------|:------------------|:------------------|
| all              | Z           | 0.41121 ± 0.03352 | 0.80292 ± 0.00589 | 0.26497 ± 0.01892 |
| all              | U           | 0.40313 ± 0.03472 | 0.80344 ± 0.00513 | 0.25762 ± 0.00410 |
| all              | replay      | 0.39917 ± 0.03242 | 0.80308 ± 0.00556 | 0.25970 ± 0.00291 |
| all              | ordinary32  | 0.39394 ± 0.03222 | 0.80276 ± 0.00558 | 0.25818 ± 0.00208 |
| all              | fixed_state | 0.41197 ± 0.03374 | 0.80294 ± 0.00592 | 0.26652 ± 0.01940 |

## 2. Isolated QUERY, all — ROC-AUC

| Panel / rights   | Detector    | PSM               | SWaT              | SMD               |
|:-----------------|:------------|:------------------|:------------------|:------------------|
| all              | Z           | 0.63004 ± 0.01463 | 0.87547 ± 0.00554 | 0.76635 ± 0.02384 |
| all              | U           | 0.62222 ± 0.01573 | 0.87449 ± 0.00379 | 0.75407 ± 0.00274 |
| all              | replay      | 0.61817 ± 0.01378 | 0.87403 ± 0.00426 | 0.75863 ± 0.00064 |
| all              | ordinary32  | 0.61267 ± 0.01479 | 0.87346 ± 0.00406 | 0.75095 ± 0.00245 |
| all              | fixed_state | 0.63027 ± 0.01463 | 0.87549 ± 0.00556 | 0.76744 ± 0.02354 |

## 2. Isolated QUERY, all — VUS-PR

| Panel / rights   | Detector    | PSM               | SWaT              | SMD               |
|:-----------------|:------------|:------------------|:------------------|:------------------|
| all              | Z           | 0.44829 ± 0.03279 | 0.74536 ± 0.00690 | 0.29449 ± 0.02704 |
| all              | U           | 0.44000 ± 0.03475 | 0.74441 ± 0.00511 | 0.28459 ± 0.00737 |
| all              | replay      | 0.43591 ± 0.03272 | 0.74504 ± 0.00547 | 0.28717 ± 0.00671 |
| all              | ordinary32  | 0.43001 ± 0.03240 | 0.74392 ± 0.00573 | 0.28529 ± 0.00427 |
| all              | fixed_state | 0.44882 ± 0.03284 | 0.74506 ± 0.00661 | 0.29595 ± 0.02757 |

## 2. Isolated QUERY, all — VUS-ROC

| Panel / rights   | Detector    | PSM               | SWaT              | SMD               |
|:-----------------|:------------|:------------------|:------------------|:------------------|
| all              | Z           | 0.66645 ± 0.01229 | 0.86123 ± 0.01136 | 0.84389 ± 0.01850 |
| all              | U           | 0.65943 ± 0.01446 | 0.86148 ± 0.01118 | 0.83406 ± 0.00297 |
| all              | replay      | 0.65551 ± 0.01306 | 0.86151 ± 0.01127 | 0.83582 ± 0.00223 |
| all              | ordinary32  | 0.64974 ± 0.01424 | 0.86093 ± 0.01130 | 0.82812 ± 0.00337 |
| all              | fixed_state | 0.66636 ± 0.01216 | 0.86115 ± 0.01124 | 0.84462 ± 0.01832 |

## 2. Isolated QUERY, eligible — AP

| Panel / rights   | Detector       | PSM               | SWaT              | SMD               |
|:-----------------|:---------------|:------------------|:------------------|:------------------|
| eligible         | Z              | 0.41121 ± 0.03352 | 0.80292 ± 0.00589 | 0.31529 ± 0.02763 |
| eligible         | U              | 0.40313 ± 0.03472 | 0.80344 ± 0.00513 | 0.30317 ± 0.00583 |
| eligible         | replay         | 0.39917 ± 0.03242 | 0.80308 ± 0.00556 | 0.30683 ± 0.00775 |
| eligible         | ordinary32     | 0.39394 ± 0.03222 | 0.80276 ± 0.00558 | 0.30639 ± 0.00728 |
| eligible         | fixed_state    | 0.41197 ± 0.03374 | 0.80294 ± 0.00592 | 0.31658 ± 0.02763 |
| eligible         | normal_support | 0.40901 ± 0.03478 | 0.80248 ± 0.00398 | 0.31035 ± 0.01451 |
| eligible         | F              | 0.42363 ± 0.03110 | 0.80063 ± 0.00341 | 0.32669 ± 0.02034 |
| eligible         | random_F       | 0.29880 ± 0.02015 | 0.81317 ± 0.00414 | 0.22794 ± 0.00649 |

## 2. Isolated QUERY, eligible — ROC-AUC

| Panel / rights   | Detector       | PSM               | SWaT              | SMD               |
|:-----------------|:---------------|:------------------|:------------------|:------------------|
| eligible         | Z              | 0.63004 ± 0.01463 | 0.87547 ± 0.00554 | 0.77999 ± 0.02536 |
| eligible         | U              | 0.62222 ± 0.01573 | 0.87449 ± 0.00379 | 0.76714 ± 0.00427 |
| eligible         | replay         | 0.61817 ± 0.01378 | 0.87403 ± 0.00426 | 0.78310 ± 0.00572 |
| eligible         | ordinary32     | 0.61267 ± 0.01479 | 0.87346 ± 0.00406 | 0.78112 ± 0.01246 |
| eligible         | fixed_state    | 0.63027 ± 0.01463 | 0.87549 ± 0.00556 | 0.78012 ± 0.02565 |
| eligible         | normal_support | 0.62774 ± 0.01576 | 0.87485 ± 0.00373 | 0.77684 ± 0.01879 |
| eligible         | F              | 0.64492 ± 0.01108 | 0.87370 ± 0.00333 | 0.78727 ± 0.01518 |
| eligible         | random_F       | 0.52109 ± 0.02308 | 0.87583 ± 0.00096 | 0.58051 ± 0.00811 |

## 2. Isolated QUERY, eligible — VUS-PR

| Panel / rights   | Detector       | PSM               | SWaT              | SMD               |
|:-----------------|:---------------|:------------------|:------------------|:------------------|
| eligible         | Z              | 0.44829 ± 0.03279 | 0.74536 ± 0.00690 | 0.34508 ± 0.03464 |
| eligible         | U              | 0.44000 ± 0.03475 | 0.74441 ± 0.00511 | 0.33164 ± 0.00628 |
| eligible         | replay         | 0.43591 ± 0.03272 | 0.74504 ± 0.00547 | 0.33564 ± 0.00938 |
| eligible         | ordinary32     | 0.43001 ± 0.03240 | 0.74392 ± 0.00573 | 0.33356 ± 0.00731 |
| eligible         | fixed_state    | 0.44882 ± 0.03284 | 0.74506 ± 0.00661 | 0.34656 ± 0.03484 |
| eligible         | normal_support | 0.44607 ± 0.03456 | 0.74467 ± 0.00585 | 0.34027 ± 0.02082 |
| eligible         | F              | 0.46243 ± 0.03081 | 0.74368 ± 0.00514 | 0.35508 ± 0.02607 |
| eligible         | random_F       | 0.31427 ± 0.01541 | 0.62077 ± 0.00722 | 0.22691 ± 0.00855 |

## 2. Isolated QUERY, eligible — VUS-ROC

| Panel / rights   | Detector       | PSM               | SWaT              | SMD               |
|:-----------------|:---------------|:------------------|:------------------|:------------------|
| eligible         | Z              | 0.66645 ± 0.01229 | 0.86123 ± 0.01136 | 0.86785 ± 0.01731 |
| eligible         | U              | 0.65943 ± 0.01446 | 0.86148 ± 0.01118 | 0.85859 ± 0.00339 |
| eligible         | replay         | 0.65551 ± 0.01306 | 0.86151 ± 0.01127 | 0.86657 ± 0.00214 |
| eligible         | ordinary32     | 0.64974 ± 0.01424 | 0.86093 ± 0.01130 | 0.86379 ± 0.00838 |
| eligible         | fixed_state    | 0.66636 ± 0.01216 | 0.86115 ± 0.01124 | 0.86795 ± 0.01742 |
| eligible         | normal_support | 0.66448 ± 0.01423 | 0.86186 ± 0.01163 | 0.86498 ± 0.01067 |
| eligible         | F              | 0.68099 ± 0.00898 | 0.86037 ± 0.01173 | 0.87127 ± 0.00748 |
| eligible         | random_F       | 0.48281 ± 0.00962 | 0.77823 ± 0.00735 | 0.68982 ± 0.00515 |

## 3. Matched detection ablations — AP

| Panel / rights   | Detector         | PSM               | SWaT              | SMD               |
|:-----------------|:-----------------|:------------------|:------------------|:------------------|
| Public           | adaptive         | 0.41107 ± 0.02533 | 0.73001 ± 0.00553 | 0.22791 ± 0.01543 |
| Public           | interval         | 0.37838 ± 0.01777 | 0.72519 ± 0.01481 | 0.21162 ± 0.02197 |
| Public           | time             | 0.44882 ± 0.01575 | 0.72667 ± 0.00517 | 0.24155 ± 0.02715 |
| Public           | fourier          | 0.42354 ± 0.02419 | 0.72247 ± 0.01684 | 0.20829 ± 0.00619 |
| Public           | no_peer_response | 0.40038 ± 0.02577 | 0.73004 ± 0.00558 | 0.22154 ± 0.00837 |

## 3. Matched detection ablations — ROC-AUC

| Panel / rights   | Detector         | PSM               | SWaT              | SMD               |
|:-----------------|:-----------------|:------------------|:------------------|:------------------|
| Public           | adaptive         | 0.60320 ± 0.01463 | 0.82787 ± 0.00725 | 0.76070 ± 0.01940 |
| Public           | interval         | 0.57531 ± 0.01507 | 0.83559 ± 0.00112 | 0.73973 ± 0.03087 |
| Public           | time             | 0.63404 ± 0.01517 | 0.82601 ± 0.00341 | 0.76891 ± 0.02660 |
| Public           | fourier          | 0.61843 ± 0.02637 | 0.83063 ± 0.00257 | 0.72713 ± 0.01001 |
| Public           | no_peer_response | 0.60274 ± 0.01247 | 0.82783 ± 0.00725 | 0.75061 ± 0.01307 |

## 3. Matched detection ablations — VUS-PR

| Panel / rights   | Detector         | PSM               | SWaT              | SMD               |
|:-----------------|:-----------------|:------------------|:------------------|:------------------|
| Public           | adaptive         | 0.44644 ± 0.02382 | 0.63688 ± 0.00525 | 0.25974 ± 0.02331 |
| Public           | interval         | 0.41569 ± 0.02135 | 0.64828 ± 0.00788 | 0.23940 ± 0.02392 |
| Public           | time             | 0.47722 ± 0.01633 | 0.62594 ± 0.00738 | 0.27006 ± 0.03703 |
| Public           | fourier          | 0.45440 ± 0.02178 | 0.64172 ± 0.00271 | 0.23232 ± 0.00584 |
| Public           | no_peer_response | 0.43657 ± 0.02620 | 0.63571 ± 0.00422 | 0.25103 ± 0.01346 |

## 3. Matched detection ablations — VUS-ROC

| Panel / rights   | Detector         | PSM               | SWaT              | SMD               |
|:-----------------|:-----------------|:------------------|:------------------|:------------------|
| Public           | adaptive         | 0.64168 ± 0.01262 | 0.78267 ± 0.00162 | 0.83617 ± 0.01659 |
| Public           | interval         | 0.61717 ± 0.01646 | 0.80539 ± 0.00915 | 0.81865 ± 0.02344 |
| Public           | time             | 0.66917 ± 0.01502 | 0.77377 ± 0.00370 | 0.84043 ± 0.02258 |
| Public           | fourier          | 0.65169 ± 0.02574 | 0.79315 ± 0.00723 | 0.80458 ± 0.00951 |
| Public           | no_peer_response | 0.64208 ± 0.01170 | 0.78166 ± 0.00056 | 0.82961 ± 0.01152 |

## Paired effects: public, all — AP

| Panel / rights   | Detector                        | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------------------|:-------------------|:-------------------|:-------------------|
| all              | adaptive minus fourier          | -0.01247 ± 0.03443 | 0.00754 ± 0.02176  | 0.01962 ± 0.02068  |
| all              | adaptive minus interval         | 0.03269 ± 0.04117  | 0.00482 ± 0.02026  | 0.01628 ± 0.01651  |
| all              | adaptive minus no_peer_response | 0.01069 ± 0.00396  | -0.00003 ± 0.00006 | 0.00637 ± 0.00796  |
| all              | adaptive minus old_directional  | 0.05056 ± 0.02015  | -0.00145 ± 0.00630 | 0.03317 ± 0.02472  |
| all              | adaptive minus time             | -0.03775 ± 0.01225 | 0.00334 ± 0.00038  | -0.01365 ± 0.01191 |

## Paired effects: public, all — ROC-AUC

| Panel / rights   | Detector                        | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------------------|:-------------------|:-------------------|:-------------------|
| all              | adaptive minus fourier          | -0.01523 ± 0.03001 | -0.00276 ± 0.00665 | 0.03358 ± 0.01542  |
| all              | adaptive minus interval         | 0.02789 ± 0.02918  | -0.00771 ± 0.00771 | 0.02097 ± 0.01946  |
| all              | adaptive minus no_peer_response | 0.00047 ± 0.00552  | 0.00004 ± 0.00003  | 0.01010 ± 0.00665  |
| all              | adaptive minus old_directional  | -0.00597 ± 0.01153 | 0.00070 ± 0.00824  | -0.03348 ± 0.02549 |
| all              | adaptive minus time             | -0.03084 ± 0.01194 | 0.00186 ± 0.00420  | -0.00820 ± 0.00720 |

## Paired effects: public, all — VUS-PR

| Panel / rights   | Detector                        | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------------------|:-------------------|:-------------------|:-------------------|
| all              | adaptive minus fourier          | -0.00796 ± 0.03591 | -0.00484 ± 0.00281 | 0.02742 ± 0.02495  |
| all              | adaptive minus interval         | 0.03075 ± 0.04247  | -0.01139 ± 0.01110 | 0.02034 ± 0.01964  |
| all              | adaptive minus no_peer_response | 0.00987 ± 0.00403  | 0.00118 ± 0.00108  | 0.00871 ± 0.01038  |
| all              | adaptive minus old_directional  | 0.07801 ± 0.02107  | 0.01077 ± 0.00575  | 0.02400 ± 0.03192  |
| all              | adaptive minus time             | -0.03078 ± 0.01339 | 0.01094 ± 0.00821  | -0.01032 ± 0.01498 |

## Paired effects: public, all — VUS-ROC

| Panel / rights   | Detector                        | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------------------|:-------------------|:-------------------|:-------------------|
| all              | adaptive minus fourier          | -0.01001 ± 0.03033 | -0.01048 ± 0.00676 | 0.03159 ± 0.01245  |
| all              | adaptive minus interval         | 0.02451 ± 0.02856  | -0.02272 ± 0.00898 | 0.01752 ± 0.01743  |
| all              | adaptive minus no_peer_response | -0.00040 ± 0.00496 | 0.00101 ± 0.00106  | 0.00656 ± 0.00558  |
| all              | adaptive minus old_directional  | 0.03991 ± 0.00918  | 0.00465 ± 0.00387  | -0.00294 ± 0.02202 |
| all              | adaptive minus time             | -0.02749 ± 0.01371 | 0.00890 ± 0.00520  | -0.00426 ± 0.00736 |

## Paired effects: query, all — AP

| Panel / rights   | Detector            | PSM                | SWaT              | SMD                |
|:-----------------|:--------------------|:-------------------|:------------------|:-------------------|
| all              | U minus Z           | -0.00808 ± 0.00920 | 0.00052 ± 0.00369 | -0.00735 ± 0.01716 |
| all              | U minus fixed_state | -0.00884 ± 0.00924 | 0.00050 ± 0.00373 | -0.00890 ± 0.01761 |
| all              | U minus ordinary32  | 0.00919 ± 0.00262  | 0.00068 ± 0.00073 | -0.00056 ± 0.00286 |
| all              | U minus replay      | 0.00396 ± 0.00238  | 0.00036 ± 0.00068 | -0.00208 ± 0.00119 |
| all              | replay minus Z      | -0.01204 ± 0.00832 | 0.00016 ± 0.00431 | -0.00527 ± 0.01759 |

## Paired effects: query, all — ROC-AUC

| Panel / rights   | Detector            | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------|:-------------------|:-------------------|:-------------------|
| all              | U minus Z           | -0.00782 ± 0.00965 | -0.00099 ± 0.00240 | -0.01228 ± 0.02602 |
| all              | U minus fixed_state | -0.00805 ± 0.01004 | -0.00101 ± 0.00243 | -0.01337 ± 0.02577 |
| all              | U minus ordinary32  | 0.00955 ± 0.00447  | 0.00103 ± 0.00053  | 0.00312 ± 0.00283  |
| all              | U minus replay      | 0.00405 ± 0.00234  | 0.00046 ± 0.00047  | -0.00455 ± 0.00219 |
| all              | replay minus Z      | -0.01186 ± 0.01019 | -0.00144 ± 0.00216 | -0.00773 ± 0.02409 |

## Paired effects: query, all — VUS-PR

| Panel / rights   | Detector            | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------|:-------------------|:-------------------|:-------------------|
| all              | U minus Z           | -0.00830 ± 0.00924 | -0.00095 ± 0.00186 | -0.00990 ± 0.02209 |
| all              | U minus fixed_state | -0.00882 ± 0.00928 | -0.00065 ± 0.00166 | -0.01136 ± 0.02255 |
| all              | U minus ordinary32  | 0.00998 ± 0.00264  | 0.00049 ± 0.00065  | -0.00070 ± 0.00350 |
| all              | U minus replay      | 0.00409 ± 0.00211  | -0.00063 ± 0.00056 | -0.00258 ± 0.00200 |
| all              | replay minus Z      | -0.01239 ± 0.00820 | -0.00032 ± 0.00143 | -0.00732 ± 0.02123 |

## Paired effects: query, all — VUS-ROC

| Panel / rights   | Detector            | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------|:-------------------|:-------------------|:-------------------|
| all              | U minus Z           | -0.00701 ± 0.00878 | 0.00024 ± 0.00202  | -0.00983 ± 0.02116 |
| all              | U minus fixed_state | -0.00693 ± 0.00913 | 0.00032 ± 0.00207  | -0.01056 ± 0.02095 |
| all              | U minus ordinary32  | 0.00970 ± 0.00384  | 0.00055 ± 0.00032  | 0.00595 ± 0.00145  |
| all              | U minus replay      | 0.00392 ± 0.00166  | -0.00003 ± 0.00044 | -0.00176 ± 0.00233 |
| all              | replay minus Z      | -0.01094 ± 0.00889 | 0.00028 ± 0.00159  | -0.00807 ± 0.01904 |

## Paired effects: query, eligible — AP

| Panel / rights   | Detector               | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------|:-------------------|:-------------------|:-------------------|
| eligible         | F minus Z              | 0.01242 ± 0.00272  | -0.00229 ± 0.00250 | 0.01140 ± 0.01264  |
| eligible         | F minus normal_support | 0.01462 ± 0.00473  | -0.00185 ± 0.00152 | 0.01634 ± 0.00690  |
| eligible         | F minus random_F       | 0.12483 ± 0.04781  | -0.01254 ± 0.00731 | 0.09875 ± 0.01438  |
| eligible         | U minus Z              | -0.00808 ± 0.00920 | 0.00052 ± 0.00369  | -0.01212 ± 0.02576 |
| eligible         | U minus fixed_state    | -0.00884 ± 0.00924 | 0.00050 ± 0.00373  | -0.01341 ± 0.02589 |
| eligible         | U minus ordinary32     | 0.00919 ± 0.00262  | 0.00068 ± 0.00073  | -0.00322 ± 0.00252 |
| eligible         | U minus replay         | 0.00396 ± 0.00238  | 0.00036 ± 0.00068  | -0.00366 ± 0.00235 |
| eligible         | normal_support minus Z | -0.00220 ± 0.00456 | -0.00045 ± 0.00240 | -0.00495 ± 0.01386 |
| eligible         | replay minus Z         | -0.01204 ± 0.00832 | 0.00016 ± 0.00431  | -0.00846 ± 0.02697 |

## Paired effects: query, eligible — ROC-AUC

| Panel / rights   | Detector               | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------|:-------------------|:-------------------|:-------------------|
| eligible         | F minus Z              | 0.01488 ± 0.00419  | -0.00177 ± 0.00279 | 0.00728 ± 0.01017  |
| eligible         | F minus normal_support | 0.01718 ± 0.00569  | -0.00115 ± 0.00040 | 0.01043 ± 0.00441  |
| eligible         | F minus random_F       | 0.12383 ± 0.03344  | -0.00213 ± 0.00253 | 0.20676 ± 0.01686  |
| eligible         | U minus Z              | -0.00782 ± 0.00965 | -0.00099 ± 0.00240 | -0.01284 ± 0.02729 |
| eligible         | U minus fixed_state    | -0.00805 ± 0.01004 | -0.00101 ± 0.00243 | -0.01298 ± 0.02759 |
| eligible         | U minus ordinary32     | 0.00955 ± 0.00447  | 0.00103 ± 0.00053  | -0.01397 ± 0.01132 |
| eligible         | U minus replay         | 0.00405 ± 0.00234  | 0.00046 ± 0.00047  | -0.01596 ± 0.00600 |
| eligible         | normal_support minus Z | -0.00230 ± 0.00643 | -0.00062 ± 0.00257 | -0.00315 ± 0.00733 |
| eligible         | replay minus Z         | -0.01186 ± 0.01019 | -0.00144 ± 0.00216 | 0.00311 ± 0.03106  |

## Paired effects: query, eligible — VUS-PR

| Panel / rights   | Detector               | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------|:-------------------|:-------------------|:-------------------|
| eligible         | F minus Z              | 0.01414 ± 0.00299  | -0.00168 ± 0.00268 | 0.00999 ± 0.01241  |
| eligible         | F minus normal_support | 0.01637 ± 0.00420  | -0.00099 ± 0.00077 | 0.01481 ± 0.00701  |
| eligible         | F minus random_F       | 0.14816 ± 0.04296  | 0.12291 ± 0.01135  | 0.12817 ± 0.01856  |
| eligible         | U minus Z              | -0.00830 ± 0.00924 | -0.00095 ± 0.00186 | -0.01345 ± 0.02979 |
| eligible         | U minus fixed_state    | -0.00882 ± 0.00928 | -0.00065 ± 0.00166 | -0.01493 ± 0.03008 |
| eligible         | U minus ordinary32     | 0.00998 ± 0.00264  | 0.00049 ± 0.00065  | -0.00192 ± 0.00567 |
| eligible         | U minus replay         | 0.00409 ± 0.00211  | -0.00063 ± 0.00056 | -0.00401 ± 0.00346 |
| eligible         | normal_support minus Z | -0.00223 ± 0.00467 | -0.00069 ± 0.00211 | -0.00481 ± 0.01408 |
| eligible         | replay minus Z         | -0.01239 ± 0.00820 | -0.00032 ± 0.00143 | -0.00944 ± 0.02914 |

## Paired effects: query, eligible — VUS-ROC

| Panel / rights   | Detector               | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------|:-------------------|:-------------------|:-------------------|
| eligible         | F minus Z              | 0.01454 ± 0.00436  | -0.00086 ± 0.00341 | 0.00342 ± 0.01031  |
| eligible         | F minus normal_support | 0.01651 ± 0.00551  | -0.00149 ± 0.00081 | 0.00629 ± 0.00453  |
| eligible         | F minus random_F       | 0.19818 ± 0.01606  | 0.08214 ± 0.01827  | 0.18145 ± 0.01120  |
| eligible         | U minus Z              | -0.00701 ± 0.00878 | 0.00024 ± 0.00202  | -0.00927 ± 0.02062 |
| eligible         | U minus fixed_state    | -0.00693 ± 0.00913 | 0.00032 ± 0.00207  | -0.00936 ± 0.02073 |
| eligible         | U minus ordinary32     | 0.00970 ± 0.00384  | 0.00055 ± 0.00032  | -0.00521 ± 0.00564 |
| eligible         | U minus replay         | 0.00392 ± 0.00166  | -0.00003 ± 0.00044 | -0.00798 ± 0.00318 |
| eligible         | normal_support minus Z | -0.00197 ± 0.00583 | 0.00063 ± 0.00261  | -0.00287 ± 0.00674 |
| eligible         | replay minus Z         | -0.01094 ± 0.00889 | 0.00028 ± 0.00159  | -0.00128 ± 0.01871 |

## 3. response counterexamples (AUC)

|   end | contrast         | readout   | local             | system            |
|------:|:-----------------|:----------|:------------------|:------------------|
|   191 | delay-clean      | deployed  | 0.96617 ± 0.02263 | 0.60199 ± 0.02573 |
|   191 | delay-clean      | peer_off  | 0.78598 ± 0.04193 | 0.61271 ± 0.02875 |
|   191 | delay-propagated | deployed  | 0.74241 ± 0.00147 | 0.53882 ± 0.00850 |
|   191 | delay-propagated | peer_off  | 0.51150 ± 0.01670 | 0.50172 ± 0.00541 |
|   191 | propagated-clean | deployed  | 0.90890 ± 0.05181 | 0.56432 ± 0.02201 |
|   191 | propagated-clean | peer_off  | 0.77607 ± 0.05522 | 0.61018 ± 0.03138 |
|   191 | weak-clean       | deployed  | 0.51018 ± 0.00614 | 0.49976 ± 0.00025 |
|   191 | weak-clean       | peer_off  | 0.50539 ± 0.00212 | 0.50063 ± 0.00061 |

## 3. state counterexamples (AUC)

|   end | contrast             | readout   | local             | system            |
|------:|:---------------------|:----------|:------------------|:------------------|
|   120 | propagated-clean     | deployed  | 0.83753 ± 0.01072 | 0.85648 ± 0.07462 |
|   120 | propagated-clean     | peer_off  | 0.70924 ± 0.06361 | 0.88780 ± 0.08477 |
|   120 | violation-clean      | deployed  | 0.99461 ± 0.00243 | 0.90357 ± 0.06924 |
|   120 | violation-clean      | peer_off  | 0.70638 ± 0.07644 | 0.89196 ± 0.07913 |
|   120 | violation-propagated | deployed  | 0.91540 ± 0.02089 | 0.57841 ± 0.01906 |
|   120 | violation-propagated | peer_off  | 0.49410 ± 0.02280 | 0.51161 ± 0.01156 |
|   191 | propagated-clean     | deployed  | 0.78429 ± 0.09237 | 0.73785 ± 0.02121 |
|   191 | propagated-clean     | peer_off  | 0.60420 ± 0.04341 | 0.70743 ± 0.01205 |
|   191 | violation-clean      | deployed  | 0.80921 ± 0.07629 | 0.73622 ± 0.02119 |
|   191 | violation-clean      | peer_off  | 0.63357 ± 0.02171 | 0.71079 ± 0.01254 |
|   191 | violation-propagated | deployed  | 0.53838 ± 0.04165 | 0.49374 ± 0.00688 |
|   191 | violation-propagated | peer_off  | 0.53320 ± 0.01921 | 0.49743 ± 0.01529 |
