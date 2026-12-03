# Residual metric and receiver adaptation

Raw metric units. Each trained method shows mean ± sample SD over three receiver parents. Each SMD seed first averages machines equally. Blank coverage is NA. Fixed external assets have no repeat SD. All targets have historical development exposure.

## 1. Public detection — AP

| Panel                                       | Readout / comparison                 | PSM               | SWaT              | SMD               |
|:--------------------------------------------|:-------------------------------------|:------------------|:------------------|:------------------|
| Official / normal scaler, endpoint          | Official TimeRadar                   | 0.49407           | 0.73418           | 0.44502           |
| Official / full normal scaler, W100 offline | DADA                                 | 0.39664           | 0.50777           | 0.41522           |
| Official / FIT scaler, W5000 offline        | TimeRCD                              | 0.30321           | 0.21739           | 0.47404           |
| Target normal / normal prefix, W192 offline | LEFT                                 | 0.57741           | 0.54388           | 0.49928           |
| Target normal / FIT scaler, W192 offline    | CATCH                                | 0.43728 ± 0.00844 | NA                | NA                |
| Target normal / FIT scaler                  | PCA                                  | 0.53469           | NA                | NA                |
| Normal prefix statistics                    | Level deviation                      | 0.43926           | 0.74480           | 0.42206           |
| Normal source reference                     | Constrained persistence              | 0.39170           | 0.73076           | 0.17319           |
| Source normal / target normal scaler        | Old network precision                | 0.36483 ± 0.01256 | 0.72332 ± 0.00368 | 0.11861 ± 0.01186 |
| Source normal / target normal scaler        | Simple precision                     | 0.40142 ± 0.00198 | 0.73029 ± 0.00008 | 0.18760 ± 0.00020 |
| Source normal / target normal scaler        | Isotropic conditional scale          | 0.35502 ± 0.00520 | 0.72293 ± 0.00036 | 0.21406 ± 0.00186 |
| Source normal / target normal scaler        | Directional scale without projection | 0.36052 ± 0.00645 | 0.73147 ± 0.00090 | 0.19473 ± 0.01408 |

## 1. Public detection — ROC-AUC

| Panel                                       | Readout / comparison                 | PSM               | SWaT              | SMD               |
|:--------------------------------------------|:-------------------------------------|:------------------|:------------------|:------------------|
| Official / normal scaler, endpoint          | Official TimeRadar                   | 0.71466           | 0.83964           | 0.81190           |
| Official / full normal scaler, W100 offline | DADA                                 | 0.60411           | 0.79934           | 0.85033           |
| Official / FIT scaler, W5000 offline        | TimeRCD                              | 0.47647           | 0.67652           | 0.85920           |
| Target normal / normal prefix, W192 offline | LEFT                                 | 0.77542           | 0.82067           | 0.87759           |
| Target normal / FIT scaler, W192 offline    | CATCH                                | 0.64611 ± 0.00608 | NA                | NA                |
| Target normal / FIT scaler                  | PCA                                  | 0.79204           | NA                | NA                |
| Normal prefix statistics                    | Level deviation                      | 0.65373           | 0.83160           | 0.78987           |
| Normal source reference                     | Constrained persistence              | 0.61317           | 0.82804           | 0.76957           |
| Source normal / target normal scaler        | Old network precision                | 0.58524 ± 0.01135 | 0.82430 ± 0.00207 | 0.70453 ± 0.02655 |
| Source normal / target normal scaler        | Simple precision                     | 0.62478 ± 0.00162 | 0.82633 ± 0.00020 | 0.79453 ± 0.00195 |
| Source normal / target normal scaler        | Isotropic conditional scale          | 0.59265 ± 0.00794 | 0.81816 ± 0.00121 | 0.80544 ± 0.00198 |
| Source normal / target normal scaler        | Directional scale without projection | 0.60917 ± 0.00434 | 0.82717 ± 0.00098 | 0.79418 ± 0.00712 |

## 1. Public detection — VUS-PR

| Panel                                       | Readout / comparison                 | PSM               | SWaT              | SMD               |
|:--------------------------------------------|:-------------------------------------|:------------------|:------------------|:------------------|
| Official / normal scaler, endpoint          | Official TimeRadar                   | 0.46238           | 0.47547           | 0.46744           |
| Official / full normal scaler, W100 offline | DADA                                 | 0.44051           | 0.43490           | 0.47564           |
| Official / FIT scaler, W5000 offline        | TimeRCD                              | 0.34991           | 0.20888           | 0.51689           |
| Target normal / normal prefix, W192 offline | LEFT                                 | 0.57461           | 0.53472           | 0.54262           |
| Target normal / FIT scaler, W192 offline    | CATCH                                | 0.52762 ± 0.00866 | NA                | NA                |
| Target normal / FIT scaler                  | PCA                                  | 0.52924           | NA                | NA                |
| Normal prefix statistics                    | Level deviation                      | 0.44819           | 0.46424           | 0.42066           |
| Normal source reference                     | Constrained persistence              | 0.37051           | 0.60620           | 0.21423           |
| Source normal / target normal scaler        | Old network precision                | 0.36827 ± 0.00930 | 0.63174 ± 0.00314 | 0.14832 ± 0.01180 |
| Source normal / target normal scaler        | Simple precision                     | 0.37727 ± 0.00090 | 0.60614 ± 0.00056 | 0.23548 ± 0.00077 |
| Source normal / target normal scaler        | Isotropic conditional scale          | 0.37068 ± 0.00499 | 0.63286 ± 0.00167 | 0.25715 ± 0.00105 |
| Source normal / target normal scaler        | Directional scale without projection | 0.36843 ± 0.00294 | 0.62612 ± 0.00135 | 0.23574 ± 0.01280 |

## 1. Public detection — VUS-ROC

| Panel                                       | Readout / comparison                 | PSM               | SWaT              | SMD               |
|:--------------------------------------------|:-------------------------------------|:------------------|:------------------|:------------------|
| Official / normal scaler, endpoint          | Official TimeRadar                   | 0.65406           | 0.67138           | 0.86879           |
| Official / full normal scaler, W100 offline | DADA                                 | 0.65121           | 0.76478           | 0.89866           |
| Official / FIT scaler, W5000 offline        | TimeRCD                              | 0.53235           | 0.64086           | 0.90940           |
| Target normal / normal prefix, W192 offline | LEFT                                 | 0.78491           | 0.80910           | 0.91732           |
| Target normal / FIT scaler, W192 offline    | CATCH                                | 0.69557 ± 0.00667 | NA                | NA                |
| Target normal / FIT scaler                  | PCA                                  | 0.76573           | NA                | NA                |
| Normal prefix statistics                    | Level deviation                      | 0.65555           | 0.64378           | 0.85445           |
| Normal source reference                     | Constrained persistence              | 0.59628           | 0.76387           | 0.81870           |
| Source normal / target normal scaler        | Old network precision                | 0.59109 ± 0.01128 | 0.78397 ± 0.00405 | 0.77770 ± 0.01920 |
| Source normal / target normal scaler        | Simple precision                     | 0.60680 ± 0.00189 | 0.76315 ± 0.00100 | 0.83692 ± 0.00172 |
| Source normal / target normal scaler        | Isotropic conditional scale          | 0.60877 ± 0.00719 | 0.78081 ± 0.00226 | 0.86310 ± 0.00269 |
| Source normal / target normal scaler        | Directional scale without projection | 0.60177 ± 0.00345 | 0.77802 ± 0.00266 | 0.83911 ± 0.00670 |

## 2. Isolated query, all — AP

| Panel   | Readout / comparison   | PSM               | SWaT              | SMD               |
|:--------|:-----------------------|:------------------|:------------------|:------------------|
| all     | Z                      | 0.35476 ± 0.00881 | 0.80350 ± 0.00119 | 0.22477 ± 0.01620 |
| all     | replay                 | 0.35537 ± 0.00780 | 0.80364 ± 0.00125 | 0.22553 ± 0.01849 |
| all     | U                      | 0.35563 ± 0.00790 | 0.80364 ± 0.00124 | 0.22778 ± 0.01847 |

## 2. Isolated query, all — ROC-AUC

| Panel   | Readout / comparison   | PSM               | SWaT              | SMD               |
|:--------|:-----------------------|:------------------|:------------------|:------------------|
| all     | Z                      | 0.59528 ± 0.00668 | 0.86556 ± 0.00124 | 0.78022 ± 0.00774 |
| all     | replay                 | 0.59870 ± 0.00469 | 0.86570 ± 0.00118 | 0.78061 ± 0.00960 |
| all     | U                      | 0.59941 ± 0.00537 | 0.86569 ± 0.00115 | 0.77882 ± 0.00725 |

## 2. Isolated query, all — VUS-PR

| Panel   | Readout / comparison   | PSM               | SWaT              | SMD               |
|:--------|:-----------------------|:------------------|:------------------|:------------------|
| all     | Z                      | 0.35523 ± 0.00463 | 0.72455 ± 0.00216 | 0.27342 ± 0.01454 |
| all     | replay                 | 0.35610 ± 0.00382 | 0.72495 ± 0.00256 | 0.27283 ± 0.01821 |
| all     | U                      | 0.35635 ± 0.00395 | 0.72513 ± 0.00266 | 0.27462 ± 0.01772 |

## 2. Isolated query, all — VUS-ROC

| Panel   | Readout / comparison   | PSM               | SWaT              | SMD               |
|:--------|:-----------------------|:------------------|:------------------|:------------------|
| all     | Z                      | 0.58055 ± 0.00514 | 0.84521 ± 0.00343 | 0.82891 ± 0.00623 |
| all     | replay                 | 0.58363 ± 0.00506 | 0.84639 ± 0.00344 | 0.82895 ± 0.00724 |
| all     | U                      | 0.58429 ± 0.00567 | 0.84647 ± 0.00346 | 0.82788 ± 0.00606 |

## 2. Isolated query, F-eligible — AP

| Panel      | Readout / comparison   | PSM               | SWaT              | SMD               |
|:-----------|:-----------------------|:------------------|:------------------|:------------------|
| F-eligible | Z                      | 0.35476 ± 0.00881 | 0.80350 ± 0.00119 | 0.31065 ± 0.02349 |
| F-eligible | replay                 | 0.35537 ± 0.00780 | 0.80364 ± 0.00125 | 0.31294 ± 0.02751 |
| F-eligible | U                      | 0.35563 ± 0.00790 | 0.80364 ± 0.00124 | 0.31364 ± 0.02864 |
| F-eligible | F                      | 0.35833 ± 0.00844 | 0.79214 ± 0.00174 | 0.33584 ± 0.02045 |
| F-eligible | normal_support         | 0.35579 ± 0.00793 | 0.80361 ± 0.00123 | 0.31358 ± 0.02408 |
| F-eligible | random_F               | 0.35735 ± 0.01010 | 0.79185 ± 0.00114 | 0.26531 ± 0.01267 |

## 2. Isolated query, F-eligible — ROC-AUC

| Panel      | Readout / comparison   | PSM               | SWaT              | SMD               |
|:-----------|:-----------------------|:------------------|:------------------|:------------------|
| F-eligible | Z                      | 0.59528 ± 0.00668 | 0.86556 ± 0.00124 | 0.82349 ± 0.00490 |
| F-eligible | replay                 | 0.59870 ± 0.00469 | 0.86570 ± 0.00118 | 0.82776 ± 0.00768 |
| F-eligible | U                      | 0.59941 ± 0.00537 | 0.86569 ± 0.00115 | 0.82140 ± 0.00478 |
| F-eligible | F                      | 0.59794 ± 0.00603 | 0.85223 ± 0.00211 | 0.83800 ± 0.00441 |
| F-eligible | normal_support         | 0.59950 ± 0.00512 | 0.86567 ± 0.00123 | 0.82402 ± 0.00542 |
| F-eligible | random_F               | 0.57286 ± 0.00466 | 0.85278 ± 0.00109 | 0.80760 ± 0.00857 |

## 2. Isolated query, F-eligible — VUS-PR

| Panel      | Readout / comparison   | PSM               | SWaT              | SMD               |
|:-----------|:-----------------------|:------------------|:------------------|:------------------|
| F-eligible | Z                      | 0.35523 ± 0.00463 | 0.72455 ± 0.00216 | 0.38066 ± 0.01990 |
| F-eligible | replay                 | 0.35610 ± 0.00382 | 0.72495 ± 0.00256 | 0.38377 ± 0.02744 |
| F-eligible | U                      | 0.35635 ± 0.00395 | 0.72513 ± 0.00266 | 0.38233 ± 0.02745 |
| F-eligible | F                      | 0.35734 ± 0.00403 | 0.70919 ± 0.00376 | 0.41093 ± 0.02029 |
| F-eligible | normal_support         | 0.35644 ± 0.00397 | 0.72433 ± 0.00219 | 0.38693 ± 0.01581 |
| F-eligible | random_F               | 0.34032 ± 0.00382 | 0.71224 ± 0.00134 | 0.32205 ± 0.01958 |

## 2. Isolated query, F-eligible — VUS-ROC

| Panel      | Readout / comparison   | PSM               | SWaT              | SMD               |
|:-----------|:-----------------------|:------------------|:------------------|:------------------|
| F-eligible | Z                      | 0.58055 ± 0.00514 | 0.84521 ± 0.00343 | 0.89357 ± 0.00281 |
| F-eligible | replay                 | 0.58363 ± 0.00506 | 0.84639 ± 0.00344 | 0.89619 ± 0.00406 |
| F-eligible | U                      | 0.58429 ± 0.00567 | 0.84647 ± 0.00346 | 0.89329 ± 0.00302 |
| F-eligible | F                      | 0.58255 ± 0.00655 | 0.82487 ± 0.00512 | 0.90447 ± 0.00228 |
| F-eligible | normal_support         | 0.58443 ± 0.00541 | 0.84586 ± 0.00347 | 0.89420 ± 0.00263 |
| F-eligible | random_F               | 0.53803 ± 0.00468 | 0.82257 ± 0.00156 | 0.87537 ± 0.00975 |

## 3. Matched corners and frozen-fit interventions — AP

| Panel   | Readout / comparison   | PSM               | SWaT              | SMD               |
|:--------|:-----------------------|:------------------|:------------------|:------------------|
| Public  | I_keep                 | 0.35502 ± 0.00520 | 0.72293 ± 0.00036 | 0.21406 ± 0.00186 |
| Public  | I_center_direct        | 0.38732 ± 0.00607 | 0.73684 ± 0.00044 | 0.25308 ± 0.00222 |
| Public  | I_center               | 0.38739 ± 0.00641 | 0.73685 ± 0.00038 | 0.25473 ± 0.00321 |
| Public  | A_transfer_direct      | 0.34976 ± 0.00787 | 0.71370 ± 0.00475 | 0.18957 ± 0.00471 |
| Public  | A_transfer             | 0.34846 ± 0.01179 | 0.71365 ± 0.00491 | 0.17805 ± 0.02259 |
| Public  | I_drop                 | 0.37604 ± 0.00421 | 0.73188 ± 0.00151 | 0.21267 ± 0.02897 |
| Public  | A_keep                 | 0.34414 ± 0.00684 | 0.72158 ± 0.00210 | 0.18276 ± 0.02102 |
| Public  | A_drop                 | 0.36052 ± 0.00645 | 0.73147 ± 0.00090 | 0.19473 ± 0.01408 |

## 3. Matched corners and frozen-fit interventions — ROC-AUC

| Panel   | Readout / comparison   | PSM               | SWaT              | SMD               |
|:--------|:-----------------------|:------------------|:------------------|:------------------|
| Public  | I_keep                 | 0.59265 ± 0.00794 | 0.81816 ± 0.00121 | 0.80544 ± 0.00198 |
| Public  | I_center_direct        | 0.62394 ± 0.00405 | 0.83235 ± 0.00087 | 0.79725 ± 0.00224 |
| Public  | I_center               | 0.62411 ± 0.00419 | 0.83237 ± 0.00079 | 0.79821 ± 0.00253 |
| Public  | A_transfer_direct      | 0.58300 ± 0.01371 | 0.81371 ± 0.00094 | 0.79312 ± 0.00323 |
| Public  | A_transfer             | 0.58086 ± 0.01726 | 0.81356 ± 0.00053 | 0.78525 ± 0.00983 |
| Public  | I_drop                 | 0.62029 ± 0.00205 | 0.82870 ± 0.00145 | 0.79560 ± 0.00842 |
| Public  | A_keep                 | 0.58224 ± 0.00880 | 0.81726 ± 0.00085 | 0.79243 ± 0.00802 |
| Public  | A_drop                 | 0.60917 ± 0.00434 | 0.82717 ± 0.00098 | 0.79418 ± 0.00712 |

## 3. Matched corners and frozen-fit interventions — VUS-PR

| Panel   | Readout / comparison   | PSM               | SWaT              | SMD               |
|:--------|:-----------------------|:------------------|:------------------|:------------------|
| Public  | I_keep                 | 0.37068 ± 0.00499 | 0.63286 ± 0.00167 | 0.25715 ± 0.00105 |
| Public  | I_center_direct        | 0.38175 ± 0.00315 | 0.60842 ± 0.00090 | 0.26542 ± 0.00010 |
| Public  | I_center               | 0.38195 ± 0.00345 | 0.60842 ± 0.00083 | 0.26667 ± 0.00046 |
| Public  | A_transfer_direct      | 0.37234 ± 0.00837 | 0.62650 ± 0.00029 | 0.23490 ± 0.00245 |
| Public  | A_transfer             | 0.37031 ± 0.01387 | 0.62570 ± 0.00060 | 0.22369 ± 0.02079 |
| Public  | I_drop                 | 0.37477 ± 0.00162 | 0.61788 ± 0.00269 | 0.24652 ± 0.01973 |
| Public  | A_keep                 | 0.36113 ± 0.00744 | 0.62754 ± 0.00106 | 0.22760 ± 0.01785 |
| Public  | A_drop                 | 0.36843 ± 0.00294 | 0.62612 ± 0.00135 | 0.23574 ± 0.01280 |

## 3. Matched corners and frozen-fit interventions — VUS-ROC

| Panel   | Readout / comparison   | PSM               | SWaT              | SMD               |
|:--------|:-----------------------|:------------------|:------------------|:------------------|
| Public  | I_keep                 | 0.60877 ± 0.00719 | 0.78081 ± 0.00226 | 0.86310 ± 0.00269 |
| Public  | I_center_direct        | 0.61100 ± 0.00316 | 0.77346 ± 0.00187 | 0.83553 ± 0.00089 |
| Public  | I_center               | 0.61120 ± 0.00344 | 0.77349 ± 0.00184 | 0.83626 ± 0.00123 |
| Public  | A_transfer_direct      | 0.60553 ± 0.01211 | 0.77950 ± 0.00454 | 0.86237 ± 0.00211 |
| Public  | A_transfer             | 0.60272 ± 0.01745 | 0.77903 ± 0.00398 | 0.85590 ± 0.00917 |
| Public  | I_drop                 | 0.60287 ± 0.00142 | 0.77441 ± 0.00240 | 0.83298 ± 0.00720 |
| Public  | A_keep                 | 0.59596 ± 0.00851 | 0.78034 ± 0.00390 | 0.85189 ± 0.00708 |
| Public  | A_drop                 | 0.60177 ± 0.00345 | 0.77802 ± 0.00266 | 0.83911 ± 0.00670 |

## Paired differences, public, all — AP

| Panel   | Readout / comparison           | PSM                | SWaT               | SMD                |
|:--------|:-------------------------------|:-------------------|:-------------------|:-------------------|
| all     | A_drop minus A_keep            | 0.01638 ± 0.00078  | 0.00989 ± 0.00164  | 0.01197 ± 0.00704  |
| all     | A_drop minus I_drop            | -0.01552 ± 0.00923 | -0.00042 ± 0.00122 | -0.01793 ± 0.04002 |
| all     | A_drop minus I_keep            | 0.00550 ± 0.00488  | 0.00854 ± 0.00064  | -0.01933 ± 0.01246 |
| all     | A_keep minus I_keep            | -0.01088 ± 0.00564 | -0.00135 ± 0.00176 | -0.03130 ± 0.01945 |
| all     | A_transfer minus I_keep        | -0.00656 ± 0.01150 | -0.00927 ± 0.00473 | -0.03602 ± 0.02107 |
| all     | A_transfer_direct minus I_keep | -0.00526 ± 0.00852 | -0.00922 ± 0.00457 | -0.02450 ± 0.00537 |
| all     | I_center minus I_keep          | 0.03237 ± 0.00176  | 0.01392 ± 0.00047  | 0.04066 ± 0.00242  |
| all     | I_center_direct minus I_keep   | 0.03230 ± 0.00146  | 0.01391 ± 0.00053  | 0.03901 ± 0.00127  |
| all     | I_drop minus I_keep            | 0.02102 ± 0.00549  | 0.00896 ± 0.00154  | -0.00140 ± 0.02955 |

## Paired differences, public, all — ROC-AUC

| Panel   | Readout / comparison           | PSM                | SWaT               | SMD                |
|:--------|:-------------------------------|:-------------------|:-------------------|:-------------------|
| all     | A_drop minus A_keep            | 0.02693 ± 0.00448  | 0.00991 ± 0.00039  | 0.00175 ± 0.00179  |
| all     | A_drop minus I_drop            | -0.01112 ± 0.00471 | -0.00153 ± 0.00060 | -0.00142 ± 0.01227 |
| all     | A_drop minus I_keep            | 0.01652 ± 0.00755  | 0.00901 ± 0.00033  | -0.01126 ± 0.00872 |
| all     | A_keep minus I_keep            | -0.01041 ± 0.00902 | -0.00090 ± 0.00071 | -0.01301 ± 0.00937 |
| all     | A_transfer minus I_keep        | -0.01180 ± 0.01740 | -0.00460 ± 0.00070 | -0.02019 ± 0.01120 |
| all     | A_transfer_direct minus I_keep | -0.00965 ± 0.01490 | -0.00445 ± 0.00048 | -0.01232 ± 0.00327 |
| all     | I_center minus I_keep          | 0.03146 ± 0.00418  | 0.01421 ± 0.00056  | -0.00723 ± 0.00441 |
| all     | I_center_direct minus I_keep   | 0.03129 ± 0.00428  | 0.01419 ± 0.00051  | -0.00819 ± 0.00408 |
| all     | I_drop minus I_keep            | 0.02763 ± 0.00603  | 0.01054 ± 0.00074  | -0.00984 ± 0.00691 |

## Paired differences, public, all — VUS-PR

| Panel   | Readout / comparison           | PSM                | SWaT               | SMD                |
|:--------|:-------------------------------|:-------------------|:-------------------|:-------------------|
| all     | A_drop minus A_keep            | 0.00730 ± 0.00452  | -0.00143 ± 0.00130 | 0.00814 ± 0.00543  |
| all     | A_drop minus I_drop            | -0.00634 ± 0.00441 | 0.00824 ± 0.00198  | -0.01078 ± 0.02927 |
| all     | A_drop minus I_keep            | -0.00225 ± 0.00395 | -0.00674 ± 0.00302 | -0.02141 ± 0.01262 |
| all     | A_keep minus I_keep            | -0.00955 ± 0.00633 | -0.00531 ± 0.00241 | -0.02955 ± 0.01781 |
| all     | A_transfer minus I_keep        | -0.00037 ± 0.01323 | -0.00716 ± 0.00212 | -0.03346 ± 0.02079 |
| all     | A_transfer_direct minus I_keep | 0.00166 ± 0.00877  | -0.00635 ± 0.00143 | -0.02225 ± 0.00341 |
| all     | I_center minus I_keep          | 0.01127 ± 0.00209  | -0.02443 ± 0.00115 | 0.00952 ± 0.00143  |
| all     | I_center_direct minus I_keep   | 0.01107 ± 0.00229  | -0.02443 ± 0.00118 | 0.00827 ± 0.00115  |
| all     | I_drop minus I_keep            | 0.00409 ± 0.00543  | -0.01498 ± 0.00412 | -0.01063 ± 0.01905 |

## Paired differences, public, all — VUS-ROC

| Panel   | Readout / comparison           | PSM                | SWaT               | SMD                |
|:--------|:-------------------------------|:-------------------|:-------------------|:-------------------|
| all     | A_drop minus A_keep            | 0.00581 ± 0.00587  | -0.00231 ± 0.00252 | -0.01278 ± 0.00074 |
| all     | A_drop minus I_drop            | -0.00110 ± 0.00487 | 0.00362 ± 0.00250  | 0.00613 ± 0.01132  |
| all     | A_drop minus I_keep            | -0.00701 ± 0.00895 | -0.00279 ± 0.00047 | -0.02400 ± 0.00911 |
| all     | A_keep minus I_keep            | -0.01281 ± 0.00990 | -0.00047 ± 0.00238 | -0.01122 ± 0.00938 |
| all     | A_transfer minus I_keep        | -0.00605 ± 0.01832 | -0.00178 ± 0.00304 | -0.00721 ± 0.01153 |
| all     | A_transfer_direct minus I_keep | -0.00324 ± 0.01436 | -0.00131 ± 0.00352 | -0.00073 ± 0.00303 |
| all     | I_center minus I_keep          | 0.00242 ± 0.00431  | -0.00732 ± 0.00119 | -0.02684 ± 0.00389 |
| all     | I_center_direct minus I_keep   | 0.00222 ± 0.00453  | -0.00736 ± 0.00119 | -0.02757 ± 0.00357 |
| all     | I_drop minus I_keep            | -0.00590 ± 0.00694 | -0.00640 ± 0.00251 | -0.03013 ± 0.00542 |

## Paired differences, query, F-eligible — AP

| Panel      | Readout / comparison   | PSM               | SWaT               | SMD               |
|:-----------|:-----------------------|:------------------|:-------------------|:------------------|
| F-eligible | F minus U              | 0.00270 ± 0.00136 | -0.01150 ± 0.00092 | 0.02220 ± 0.01127 |
| F-eligible | F minus Z              | 0.00358 ± 0.00104 | -0.01136 ± 0.00084 | 0.02519 ± 0.00811 |
| F-eligible | F minus normal_support | 0.00254 ± 0.00126 | -0.01147 ± 0.00085 | 0.02226 ± 0.00895 |
| F-eligible | F minus random_F       | 0.00098 ± 0.00950 | 0.00029 ± 0.00173  | 0.07053 ± 0.02706 |
| F-eligible | U minus Z              | 0.00088 ± 0.00096 | 0.00014 ± 0.00011  | 0.00299 ± 0.00519 |
| F-eligible | U minus replay         | 0.00027 ± 0.00023 | -0.00000 ± 0.00002 | 0.00070 ± 0.00170 |
| F-eligible | normal_support minus Z | 0.00104 ± 0.00090 | 0.00011 ± 0.00005  | 0.00293 ± 0.00085 |
| F-eligible | replay minus Z         | 0.00061 ± 0.00101 | 0.00014 ± 0.00010  | 0.00229 ± 0.00406 |

## Paired differences, query, F-eligible — ROC-AUC

| Panel      | Readout / comparison   | PSM                | SWaT               | SMD                |
|:-----------|:-----------------------|:-------------------|:-------------------|:-------------------|
| F-eligible | F minus U              | -0.00147 ± 0.00089 | -0.01346 ± 0.00100 | 0.01661 ± 0.00328  |
| F-eligible | F minus Z              | 0.00266 ± 0.00509  | -0.01332 ± 0.00099 | 0.01451 ± 0.00254  |
| F-eligible | F minus normal_support | -0.00155 ± 0.00109 | -0.01344 ± 0.00095 | 0.01398 ± 0.00279  |
| F-eligible | F minus random_F       | 0.02509 ± 0.00521  | -0.00055 ± 0.00193 | 0.03041 ± 0.01264  |
| F-eligible | U minus Z              | 0.00413 ± 0.00438  | 0.00014 ± 0.00017  | -0.00209 ± 0.00088 |
| F-eligible | U minus replay         | 0.00071 ± 0.00069  | -0.00001 ± 0.00004 | -0.00636 ± 0.00348 |
| F-eligible | normal_support minus Z | 0.00422 ± 0.00437  | 0.00012 ± 0.00010  | 0.00053 ± 0.00053  |
| F-eligible | replay minus Z         | 0.00342 ± 0.00427  | 0.00015 ± 0.00015  | 0.00427 ± 0.00412  |

## Paired differences, query, F-eligible — VUS-PR

| Panel      | Readout / comparison   | PSM               | SWaT               | SMD                |
|:-----------|:-----------------------|:------------------|:-------------------|:-------------------|
| F-eligible | F minus U              | 0.00098 ± 0.00012 | -0.01595 ± 0.00157 | 0.02860 ± 0.01623  |
| F-eligible | F minus Z              | 0.00210 ± 0.00110 | -0.01536 ± 0.00165 | 0.03027 ± 0.01070  |
| F-eligible | F minus normal_support | 0.00090 ± 0.00007 | -0.01515 ± 0.00158 | 0.02400 ± 0.00899  |
| F-eligible | F minus random_F       | 0.01702 ± 0.00453 | -0.00305 ± 0.00252 | 0.08887 ± 0.03575  |
| F-eligible | U minus Z              | 0.00112 ± 0.00121 | 0.00059 ± 0.00073  | 0.00167 ± 0.00783  |
| F-eligible | U minus replay         | 0.00025 ± 0.00017 | 0.00018 ± 0.00036  | -0.00144 ± 0.00131 |
| F-eligible | normal_support minus Z | 0.00120 ± 0.00113 | -0.00021 ± 0.00017 | 0.00627 ± 0.00446  |
| F-eligible | replay minus Z         | 0.00087 ± 0.00118 | 0.00041 ± 0.00045  | 0.00311 ± 0.00819  |

## Paired differences, query, F-eligible — VUS-ROC

| Panel      | Readout / comparison   | PSM                | SWaT               | SMD                |
|:-----------|:-----------------------|:-------------------|:-------------------|:-------------------|
| F-eligible | F minus U              | -0.00174 ± 0.00111 | -0.02160 ± 0.00194 | 0.01118 ± 0.00223  |
| F-eligible | F minus Z              | 0.00200 ± 0.00473  | -0.02034 ± 0.00180 | 0.01090 ± 0.00197  |
| F-eligible | F minus normal_support | -0.00189 ± 0.00123 | -0.02098 ± 0.00168 | 0.01027 ± 0.00219  |
| F-eligible | F minus random_F       | 0.04451 ± 0.00634  | 0.00230 ± 0.00370  | 0.02910 ± 0.01173  |
| F-eligible | U minus Z              | 0.00374 ± 0.00369  | 0.00126 ± 0.00130  | -0.00028 ± 0.00027 |
| F-eligible | U minus replay         | 0.00066 ± 0.00064  | 0.00008 ± 0.00033  | -0.00290 ± 0.00142 |
| F-eligible | normal_support minus Z | 0.00388 ± 0.00373  | 0.00065 ± 0.00071  | 0.00063 ± 0.00043  |
| F-eligible | replay minus Z         | 0.00308 ± 0.00363  | 0.00118 ± 0.00097  | 0.00262 ± 0.00168  |

## Paired differences, query, all — AP

| Panel   | Readout / comparison   | PSM               | SWaT               | SMD               |
|:--------|:-----------------------|:------------------|:-------------------|:------------------|
| all     | U minus Z              | 0.00088 ± 0.00096 | 0.00014 ± 0.00011  | 0.00300 ± 0.00227 |
| all     | U minus replay         | 0.00027 ± 0.00023 | -0.00000 ± 0.00002 | 0.00224 ± 0.00091 |
| all     | replay minus Z         | 0.00061 ± 0.00101 | 0.00014 ± 0.00010  | 0.00076 ± 0.00239 |

## Paired differences, query, all — ROC-AUC

| Panel   | Readout / comparison   | PSM               | SWaT               | SMD                |
|:--------|:-----------------------|:------------------|:-------------------|:-------------------|
| all     | U minus Z              | 0.00413 ± 0.00438 | 0.00014 ± 0.00017  | -0.00140 ± 0.00051 |
| all     | U minus replay         | 0.00071 ± 0.00069 | -0.00001 ± 0.00004 | -0.00178 ± 0.00280 |
| all     | replay minus Z         | 0.00342 ± 0.00427 | 0.00015 ± 0.00015  | 0.00039 ± 0.00234  |

## Paired differences, query, all — VUS-PR

| Panel   | Readout / comparison   | PSM               | SWaT              | SMD                |
|:--------|:-----------------------|:------------------|:------------------|:-------------------|
| all     | U minus Z              | 0.00112 ± 0.00121 | 0.00059 ± 0.00073 | 0.00121 ± 0.00339  |
| all     | U minus replay         | 0.00025 ± 0.00017 | 0.00018 ± 0.00036 | 0.00179 ± 0.00073  |
| all     | replay minus Z         | 0.00087 ± 0.00118 | 0.00041 ± 0.00045 | -0.00058 ± 0.00404 |

## Paired differences, query, all — VUS-ROC

| Panel   | Readout / comparison   | PSM               | SWaT              | SMD                |
|:--------|:-----------------------|:------------------|:------------------|:-------------------|
| all     | U minus Z              | 0.00374 ± 0.00369 | 0.00126 ± 0.00130 | -0.00103 ± 0.00029 |
| all     | U minus replay         | 0.00066 ± 0.00064 | 0.00008 ± 0.00033 | -0.00108 ± 0.00166 |
| all     | replay minus Z         | 0.00308 ± 0.00363 | 0.00118 ± 0.00097 | 0.00004 ± 0.00137  |

## 3. Controlled delay-propagated

| Readout           | local_auc         | system_auc        | top_rate          | own_when_selected   | other             |
|:------------------|:------------------|:------------------|:------------------|:--------------------|:------------------|
| A_drop            | 0.94312 ± 0.00326 | 0.81217 ± 0.02824 | 0.92477 ± 0.02292 | 0.34350 ± 0.02161   | 0.43541 ± 0.00852 |
| A_keep            | 0.94351 ± 0.00318 | 0.79025 ± 0.02579 | 0.89757 ± 0.02297 | 0.31352 ± 0.01691   | 0.43172 ± 0.01073 |
| A_transfer        | 0.94282 ± 0.00340 | 0.73623 ± 0.02477 | 0.83218 ± 0.03184 | 0.28559 ± 0.01707   | 0.47267 ± 0.01621 |
| A_transfer_direct | 0.94355 ± 0.00363 | 0.73488 ± 0.02933 | 0.83391 ± 0.03112 | 0.30317 ± 0.03072   | 0.50826 ± 0.04130 |
| I_center          | 0.93198 ± 0.01894 | 0.74246 ± 0.00775 | 0.86111 ± 0.01421 | 0.24429 ± 0.01172   | 0.37378 ± 0.01009 |
| I_center_direct   | 0.93171 ± 0.01916 | 0.74221 ± 0.00760 | 0.86111 ± 0.01421 | 0.23935 ± 0.01149   | 0.36533 ± 0.00960 |
| I_drop            | 0.93250 ± 0.01809 | 0.79731 ± 0.00157 | 0.92766 ± 0.01641 | 0.29984 ± 0.01442   | 0.38379 ± 0.01511 |
| I_keep            | 0.93158 ± 0.01888 | 0.74026 ± 0.00669 | 0.85706 ± 0.01393 | 0.24817 ± 0.01163   | 0.38214 ± 0.01034 |

## 3. Controlled weak-clean

| Readout           | local_auc         | system_auc        |
|:------------------|:------------------|:------------------|
| A_drop            | 0.51365 ± 0.00677 | 0.50149 ± 0.00100 |
| A_keep            | 0.51371 ± 0.00664 | 0.50128 ± 0.00068 |
| A_transfer        | 0.51352 ± 0.00608 | 0.50068 ± 0.00075 |
| A_transfer_direct | 0.51412 ± 0.00614 | 0.50054 ± 0.00081 |
| I_center          | 0.54252 ± 0.00810 | 0.50380 ± 0.00198 |
| I_center_direct   | 0.54246 ± 0.00808 | 0.50380 ± 0.00206 |
| I_drop            | 0.54147 ± 0.00764 | 0.50742 ± 0.00398 |
| I_keep            | 0.54250 ± 0.00809 | 0.50379 ± 0.00200 |

## 3. Normal receiver energy P99, median over record/seed panels, and physical NLL per coordinate

| model             |        PSM |     SWaT |    SMD |   HAI holdout NLL |
|:------------------|-----------:|---------:|-------:|------------------:|
| A_drop            |  1864.2    |  27.4966 | 2.5917 |           -0.9174 |
| A_keep            |   104.221  |  10.0073 | 3.3648 |           -1.456  |
| A_transfer        |    24.2699 |  16.2623 | 4.7418 |           -1.5377 |
| A_transfer_direct |    24.2699 |  16.2623 | 4.7418 |           -1.5377 |
| I_center          | 14393.3    | 437.849  | 3.9646 |            6.4598 |
| I_center_direct   | 14393.3    | 437.849  | 3.9646 |            6.4598 |
| I_drop            |  6700.31   |  41.1775 | 1.0239 |           -0.0368 |
| I_keep            |   105.461  |  12.9452 | 4.1043 |           -1.1597 |
