# Peer-constrained operating-state receiver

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
| Normal sources / target scaler                    | Prior operating state               | 0.41107 ± 0.02533 | 0.73001 ± 0.00553 | 0.22791 ± 0.01543 |
| Normal sources / target scaler                    | Original receiver                   | 0.36483 ± 0.01256 | 0.72332 ± 0.00368 | 0.11861 ± 0.01186 |
| Normal sources / target scaler                    | Directional projected-mean receiver | 0.36052 ± 0.00645 | 0.73147 ± 0.00090 | 0.19473 ± 0.01408 |
| Normal sources / target scaler                    | Peer-constrained state              | 0.37630 ± 0.00712 | 0.72539 ± 0.00105 | 0.25715 ± 0.01092 |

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
| Normal sources / target scaler                    | Prior operating state               | 0.60320 ± 0.01463 | 0.82787 ± 0.00725 | 0.76070 ± 0.01940 |
| Normal sources / target scaler                    | Original receiver                   | 0.58524 ± 0.01135 | 0.82430 ± 0.00207 | 0.70453 ± 0.02655 |
| Normal sources / target scaler                    | Directional projected-mean receiver | 0.60917 ± 0.00434 | 0.82717 ± 0.00098 | 0.79418 ± 0.00712 |
| Normal sources / target scaler                    | Peer-constrained state              | 0.61153 ± 0.00759 | 0.82921 ± 0.00083 | 0.76867 ± 0.00660 |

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
| Normal sources / target scaler                    | Prior operating state               | 0.44644 ± 0.02382 | 0.63688 ± 0.00525 | 0.25974 ± 0.02331 |
| Normal sources / target scaler                    | Original receiver                   | 0.36827 ± 0.00930 | 0.63174 ± 0.00314 | 0.14832 ± 0.01180 |
| Normal sources / target scaler                    | Directional projected-mean receiver | 0.36843 ± 0.00294 | 0.62612 ± 0.00135 | 0.23574 ± 0.01280 |
| Normal sources / target scaler                    | Peer-constrained state              | 0.40857 ± 0.00701 | 0.59978 ± 0.00285 | 0.28634 ± 0.01153 |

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
| Normal sources / target scaler                    | Prior operating state               | 0.64168 ± 0.01262 | 0.78267 ± 0.00162 | 0.83617 ± 0.01659 |
| Normal sources / target scaler                    | Original receiver                   | 0.59109 ± 0.01128 | 0.78397 ± 0.00405 | 0.77770 ± 0.01920 |
| Normal sources / target scaler                    | Directional projected-mean receiver | 0.60177 ± 0.00345 | 0.77802 ± 0.00266 | 0.83911 ± 0.00670 |
| Normal sources / target scaler                    | Peer-constrained state              | 0.63846 ± 0.00622 | 0.76150 ± 0.00235 | 0.84124 ± 0.00692 |

## 2. Isolated QUERY, all — AP

| Panel / rights   | Detector    | PSM               | SWaT              | SMD               |
|:-----------------|:------------|:------------------|:------------------|:------------------|
| all              | Z           | 0.36142 ± 0.00878 | 0.79735 ± 0.00160 | 0.29295 ± 0.01743 |
| all              | U           | 0.35102 ± 0.00473 | 0.80376 ± 0.00255 | 0.29920 ± 0.00904 |
| all              | replay      | 0.36416 ± 0.00595 | 0.80269 ± 0.00125 | 0.30401 ± 0.00487 |
| all              | ordinary32  | 0.36397 ± 0.00854 | 0.80760 ± 0.00134 | 0.29848 ± 0.01885 |
| all              | fixed_state | 0.35442 ± 0.00247 | 0.80291 ± 0.00222 | 0.29539 ± 0.00718 |

## 2. Isolated QUERY, all — ROC-AUC

| Panel / rights   | Detector    | PSM               | SWaT              | SMD               |
|:-----------------|:------------|:------------------|:------------------|:------------------|
| all              | Z           | 0.60910 ± 0.00907 | 0.87361 ± 0.00048 | 0.77694 ± 0.00905 |
| all              | U           | 0.60338 ± 0.00725 | 0.87520 ± 0.00033 | 0.77924 ± 0.00651 |
| all              | replay      | 0.60745 ± 0.01303 | 0.87476 ± 0.00066 | 0.78358 ± 0.00723 |
| all              | ordinary32  | 0.60834 ± 0.01620 | 0.87471 ± 0.00083 | 0.78143 ± 0.01408 |
| all              | fixed_state | 0.60649 ± 0.00631 | 0.87451 ± 0.00048 | 0.78043 ± 0.00740 |

## 2. Isolated QUERY, all — VUS-PR

| Panel / rights   | Detector    | PSM               | SWaT              | SMD               |
|:-----------------|:------------|:------------------|:------------------|:------------------|
| all              | Z           | 0.39693 ± 0.00961 | 0.73130 ± 0.00303 | 0.31682 ± 0.01782 |
| all              | U           | 0.38607 ± 0.00509 | 0.73946 ± 0.00181 | 0.32356 ± 0.01006 |
| all              | replay      | 0.40060 ± 0.00515 | 0.74151 ± 0.00012 | 0.32902 ± 0.00428 |
| all              | ordinary32  | 0.40070 ± 0.00759 | 0.73991 ± 0.00088 | 0.32345 ± 0.01866 |
| all              | fixed_state | 0.38941 ± 0.00308 | 0.73944 ± 0.00225 | 0.32024 ± 0.00764 |

## 2. Isolated QUERY, all — VUS-ROC

| Panel / rights   | Detector    | PSM               | SWaT              | SMD               |
|:-----------------|:------------|:------------------|:------------------|:------------------|
| all              | Z           | 0.64027 ± 0.00835 | 0.84607 ± 0.00337 | 0.84866 ± 0.00634 |
| all              | U           | 0.63552 ± 0.00695 | 0.84423 ± 0.00033 | 0.84868 ± 0.00582 |
| all              | replay      | 0.64022 ± 0.01027 | 0.84455 ± 0.00118 | 0.85245 ± 0.00409 |
| all              | ordinary32  | 0.64115 ± 0.01208 | 0.84343 ± 0.00116 | 0.85177 ± 0.00869 |
| all              | fixed_state | 0.63740 ± 0.00600 | 0.84429 ± 0.00054 | 0.85023 ± 0.00584 |

## 2. Isolated QUERY, eligible — AP

| Panel / rights   | Detector       | PSM               | SWaT              | SMD               |
|:-----------------|:---------------|:------------------|:------------------|:------------------|
| eligible         | Z              | 0.36142 ± 0.00878 | 0.79735 ± 0.00160 | 0.37158 ± 0.03731 |
| eligible         | U              | 0.35102 ± 0.00473 | 0.80376 ± 0.00255 | 0.40374 ± 0.01641 |
| eligible         | replay         | 0.36416 ± 0.00595 | 0.80269 ± 0.00125 | 0.40059 ± 0.01229 |
| eligible         | ordinary32     | 0.36397 ± 0.00854 | 0.80760 ± 0.00134 | 0.38981 ± 0.03200 |
| eligible         | fixed_state    | 0.35442 ± 0.00247 | 0.80291 ± 0.00222 | 0.38900 ± 0.01468 |
| eligible         | normal_support | 0.36417 ± 0.01855 | 0.80075 ± 0.00162 | 0.38506 ± 0.02515 |
| eligible         | F              | 0.35581 ± 0.02101 | 0.79912 ± 0.00321 | 0.45012 ± 0.02368 |
| eligible         | random_F       | 0.28021 ± 0.00554 | 0.80973 ± 0.00462 | 0.17437 ± 0.00261 |

## 2. Isolated QUERY, eligible — ROC-AUC

| Panel / rights   | Detector       | PSM               | SWaT              | SMD               |
|:-----------------|:---------------|:------------------|:------------------|:------------------|
| eligible         | Z              | 0.60910 ± 0.00907 | 0.87361 ± 0.00048 | 0.80315 ± 0.01307 |
| eligible         | U              | 0.60338 ± 0.00725 | 0.87520 ± 0.00033 | 0.81376 ± 0.00556 |
| eligible         | replay         | 0.60745 ± 0.01303 | 0.87476 ± 0.00066 | 0.81158 ± 0.01358 |
| eligible         | ordinary32     | 0.60834 ± 0.01620 | 0.87471 ± 0.00083 | 0.80957 ± 0.02203 |
| eligible         | fixed_state    | 0.60649 ± 0.00631 | 0.87451 ± 0.00048 | 0.81155 ± 0.01135 |
| eligible         | normal_support | 0.60218 ± 0.01763 | 0.87542 ± 0.00038 | 0.81163 ± 0.00652 |
| eligible         | F              | 0.60181 ± 0.02184 | 0.87418 ± 0.00057 | 0.81071 ± 0.01541 |
| eligible         | random_F       | 0.49770 ± 0.01008 | 0.87492 ± 0.00082 | 0.55258 ± 0.01314 |

## 2. Isolated QUERY, eligible — VUS-PR

| Panel / rights   | Detector       | PSM               | SWaT              | SMD               |
|:-----------------|:---------------|:------------------|:------------------|:------------------|
| eligible         | Z              | 0.39693 ± 0.00961 | 0.73130 ± 0.00303 | 0.39538 ± 0.03784 |
| eligible         | U              | 0.38607 ± 0.00509 | 0.73946 ± 0.00181 | 0.43019 ± 0.01478 |
| eligible         | replay         | 0.40060 ± 0.00515 | 0.74151 ± 0.00012 | 0.42790 ± 0.00845 |
| eligible         | ordinary32     | 0.40070 ± 0.00759 | 0.73991 ± 0.00088 | 0.41447 ± 0.02961 |
| eligible         | fixed_state    | 0.38941 ± 0.00308 | 0.73944 ± 0.00225 | 0.41327 ± 0.01309 |
| eligible         | normal_support | 0.40028 ± 0.01865 | 0.74097 ± 0.00204 | 0.40762 ± 0.02733 |
| eligible         | F              | 0.39214 ± 0.02309 | 0.73898 ± 0.00313 | 0.48047 ± 0.02281 |
| eligible         | random_F       | 0.29618 ± 0.00488 | 0.68645 ± 0.00188 | 0.17709 ± 0.00549 |

## 2. Isolated QUERY, eligible — VUS-ROC

| Panel / rights   | Detector       | PSM               | SWaT              | SMD               |
|:-----------------|:---------------|:------------------|:------------------|:------------------|
| eligible         | Z              | 0.64027 ± 0.00835 | 0.84607 ± 0.00337 | 0.88034 ± 0.00748 |
| eligible         | U              | 0.63552 ± 0.00695 | 0.84423 ± 0.00033 | 0.88845 ± 0.00274 |
| eligible         | replay         | 0.64022 ± 0.01027 | 0.84455 ± 0.00118 | 0.88659 ± 0.00384 |
| eligible         | ordinary32     | 0.64115 ± 0.01208 | 0.84343 ± 0.00116 | 0.88515 ± 0.00742 |
| eligible         | fixed_state    | 0.63740 ± 0.00600 | 0.84429 ± 0.00054 | 0.88510 ± 0.00479 |
| eligible         | normal_support | 0.63601 ± 0.01563 | 0.84535 ± 0.00150 | 0.88445 ± 0.00356 |
| eligible         | F              | 0.63589 ± 0.02119 | 0.85197 ± 0.00805 | 0.88477 ± 0.01012 |
| eligible         | random_F       | 0.47127 ± 0.00573 | 0.81226 ± 0.00264 | 0.67169 ± 0.00793 |

## 3. Matched detection ablations — AP

| Panel / rights          | Detector          | PSM               | SWaT              | SMD               |
|:------------------------|:------------------|:------------------|:------------------|:------------------|
| Matched source training | response_adaptive | 0.37630 ± 0.00712 | 0.72539 ± 0.00105 | 0.25715 ± 0.01092 |
| Matched source training | response_rolling  | 0.32598 ± 0.00598 | 0.08076 ± 0.00065 | 0.19827 ± 0.00716 |
| Matched source training | response_time     | 0.44991 ± 0.00520 | 0.72854 ± 0.00042 | 0.27212 ± 0.00488 |
| Matched source training | response_fourier  | 0.37655 ± 0.00890 | 0.71789 ± 0.00171 | 0.21248 ± 0.00722 |
| Same weights            | without_dc        | 0.44906 ± 0.00930 | 0.73330 ± 0.00145 | 0.30798 ± 0.01200 |
| Same weights            | no_peer_response  | 0.44623 ± 0.01231 | 0.73327 ± 0.00135 | 0.31341 ± 0.01117 |

## 3. Matched detection ablations — ROC-AUC

| Panel / rights          | Detector          | PSM               | SWaT              | SMD               |
|:------------------------|:------------------|:------------------|:------------------|:------------------|
| Matched source training | response_adaptive | 0.61153 ± 0.00759 | 0.82921 ± 0.00083 | 0.76867 ± 0.00660 |
| Matched source training | response_rolling  | 0.54199 ± 0.00975 | 0.25042 ± 0.00798 | 0.73567 ± 0.01093 |
| Matched source training | response_time     | 0.67626 ± 0.00315 | 0.82976 ± 0.00042 | 0.76927 ± 0.00252 |
| Matched source training | response_fourier  | 0.60704 ± 0.00716 | 0.82775 ± 0.00056 | 0.73181 ± 0.01033 |
| Same weights            | without_dc        | 0.64726 ± 0.00752 | 0.83005 ± 0.00095 | 0.78537 ± 0.00239 |
| Same weights            | no_peer_response  | 0.65213 ± 0.00838 | 0.82998 ± 0.00100 | 0.78392 ± 0.00184 |

## 3. Matched detection ablations — VUS-PR

| Panel / rights          | Detector          | PSM               | SWaT              | SMD               |
|:------------------------|:------------------|:------------------|:------------------|:------------------|
| Matched source training | response_adaptive | 0.40857 ± 0.00701 | 0.59978 ± 0.00285 | 0.28634 ± 0.01153 |
| Matched source training | response_rolling  | 0.37117 ± 0.00682 | 0.08471 ± 0.00065 | 0.23270 ± 0.00761 |
| Matched source training | response_time     | 0.46816 ± 0.00378 | 0.50033 ± 0.00283 | 0.27183 ± 0.00485 |
| Matched source training | response_fourier  | 0.40985 ± 0.00921 | 0.62876 ± 0.00260 | 0.24209 ± 0.00861 |
| Same weights            | without_dc        | 0.47667 ± 0.00633 | 0.63000 ± 0.00115 | 0.32413 ± 0.01118 |
| Same weights            | no_peer_response  | 0.47810 ± 0.00949 | 0.62879 ± 0.00142 | 0.33370 ± 0.01166 |

## 3. Matched detection ablations — VUS-ROC

| Panel / rights          | Detector          | PSM               | SWaT              | SMD               |
|:------------------------|:------------------|:------------------|:------------------|:------------------|
| Matched source training | response_adaptive | 0.63846 ± 0.00622 | 0.76150 ± 0.00235 | 0.84124 ± 0.00692 |
| Matched source training | response_rolling  | 0.59151 ± 0.00945 | 0.26671 ± 0.00809 | 0.82552 ± 0.00736 |
| Matched source training | response_time     | 0.68476 ± 0.00110 | 0.68637 ± 0.00024 | 0.83320 ± 0.00188 |
| Matched source training | response_fourier  | 0.63641 ± 0.00634 | 0.77194 ± 0.00071 | 0.81322 ± 0.00965 |
| Same weights            | without_dc        | 0.66979 ± 0.00428 | 0.76099 ± 0.00173 | 0.85202 ± 0.00273 |
| Same weights            | no_peer_response  | 0.67802 ± 0.00548 | 0.76041 ± 0.00182 | 0.85295 ± 0.00256 |

## Paired effects: public, all — AP

| Panel / rights   | Detector                                 | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------------------------|:-------------------|:-------------------|:-------------------|
| all              | response_adaptive minus no_peer_response | -0.06993 ± 0.00578 | -0.00788 ± 0.00092 | -0.05627 ± 0.00928 |
| all              | response_adaptive minus old_directional  | 0.01578 ± 0.00149  | -0.00608 ± 0.00051 | 0.06241 ± 0.02318  |
| all              | response_adaptive minus previous_state   | -0.03478 ± 0.01883 | -0.00463 ± 0.00609 | 0.02924 ± 0.02183  |
| all              | response_adaptive minus response_fourier | -0.00025 ± 0.00485 | 0.00749 ± 0.00167  | 0.04467 ± 0.01094  |
| all              | response_adaptive minus response_rolling | 0.05032 ± 0.00969  | 0.64463 ± 0.00141  | 0.05888 ± 0.01177  |
| all              | response_adaptive minus response_time    | -0.07362 ± 0.01092 | -0.00315 ± 0.00132 | -0.01497 ± 0.00778 |
| all              | response_adaptive minus without_dc       | -0.07277 ± 0.00267 | -0.00791 ± 0.00080 | -0.05084 ± 0.01010 |

## Paired effects: public, all — ROC-AUC

| Panel / rights   | Detector                                 | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------------------------|:-------------------|:-------------------|:-------------------|
| all              | response_adaptive minus no_peer_response | -0.04061 ± 0.00097 | -0.00077 ± 0.00034 | -0.01525 ± 0.00704 |
| all              | response_adaptive minus old_directional  | 0.00236 ± 0.00344  | 0.00203 ± 0.00079  | -0.02551 ± 0.01181 |
| all              | response_adaptive minus previous_state   | 0.00832 ± 0.00856  | 0.00133 ± 0.00778  | 0.00796 ± 0.02130  |
| all              | response_adaptive minus response_fourier | 0.00449 ± 0.00074  | 0.00145 ± 0.00110  | 0.03686 ± 0.00901  |
| all              | response_adaptive minus response_rolling | 0.06954 ± 0.01173  | 0.57879 ± 0.00753  | 0.03300 ± 0.00755  |
| all              | response_adaptive minus response_time    | -0.06473 ± 0.01072 | -0.00055 ± 0.00042 | -0.00060 ± 0.00496 |
| all              | response_adaptive minus without_dc       | -0.03573 ± 0.00056 | -0.00084 ± 0.00036 | -0.01670 ± 0.00696 |

## Paired effects: public, all — VUS-PR

| Panel / rights   | Detector                                 | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------------------------|:-------------------|:-------------------|:-------------------|
| all              | response_adaptive minus no_peer_response | -0.06952 ± 0.00446 | -0.02901 ± 0.00250 | -0.04737 ± 0.00805 |
| all              | response_adaptive minus old_directional  | 0.04014 ± 0.00410  | -0.02633 ± 0.00420 | 0.05060 ± 0.02290  |
| all              | response_adaptive minus previous_state   | -0.03786 ± 0.01767 | -0.03710 ± 0.00522 | 0.02660 ± 0.02740  |
| all              | response_adaptive minus response_fourier | -0.00128 ± 0.00564 | -0.02898 ± 0.00458 | 0.04425 ± 0.01047  |
| all              | response_adaptive minus response_rolling | 0.03740 ± 0.01080  | 0.51508 ± 0.00250  | 0.05364 ± 0.01388  |
| all              | response_adaptive minus response_time    | -0.05959 ± 0.00937 | 0.09945 ± 0.00275  | 0.01450 ± 0.00960  |
| all              | response_adaptive minus without_dc       | -0.06810 ± 0.00287 | -0.03021 ± 0.00303 | -0.03779 ± 0.00890 |

## Paired effects: public, all — VUS-ROC

| Panel / rights   | Detector                                 | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------------------------|:-------------------|:-------------------|:-------------------|
| all              | response_adaptive minus no_peer_response | -0.03956 ± 0.00101 | 0.00108 ± 0.00084  | -0.01172 ± 0.00530 |
| all              | response_adaptive minus old_directional  | 0.03669 ± 0.00389  | -0.01653 ± 0.00262 | 0.00213 ± 0.01245  |
| all              | response_adaptive minus previous_state   | -0.00322 ± 0.00798 | -0.02117 ± 0.00395 | 0.00507 ± 0.01797  |
| all              | response_adaptive minus response_fourier | 0.00205 ± 0.00014  | -0.01045 ± 0.00299 | 0.02802 ± 0.00698  |
| all              | response_adaptive minus response_rolling | 0.04695 ± 0.01111  | 0.49479 ± 0.00630  | 0.01572 ± 0.00742  |
| all              | response_adaptive minus response_time    | -0.04630 ± 0.00713 | 0.07512 ± 0.00257  | 0.00804 ± 0.00546  |
| all              | response_adaptive minus without_dc       | -0.03133 ± 0.00215 | 0.00051 ± 0.00062  | -0.01078 ± 0.00523 |

## Paired effects: query, all — AP

| Panel / rights   | Detector            | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------|:-------------------|:-------------------|:-------------------|
| all              | U minus Z           | -0.01040 ± 0.00571 | 0.00640 ± 0.00097  | 0.00626 ± 0.00849  |
| all              | U minus fixed_state | -0.00340 ± 0.00235 | 0.00085 ± 0.00034  | 0.00381 ± 0.00244  |
| all              | U minus ordinary32  | -0.01295 ± 0.00932 | -0.00384 ± 0.00148 | 0.00073 ± 0.01671  |
| all              | U minus replay      | -0.01314 ± 0.00492 | 0.00107 ± 0.00132  | -0.00480 ± 0.00744 |
| all              | replay minus Z      | 0.00275 ± 0.00354  | 0.00534 ± 0.00047  | 0.01106 ± 0.01570  |

## Paired effects: query, all — ROC-AUC

| Panel / rights   | Detector            | PSM                | SWaT              | SMD                |
|:-----------------|:--------------------|:-------------------|:------------------|:-------------------|
| all              | U minus Z           | -0.00572 ± 0.00288 | 0.00159 ± 0.00016 | 0.00230 ± 0.00423  |
| all              | U minus fixed_state | -0.00310 ± 0.00235 | 0.00069 ± 0.00024 | -0.00119 ± 0.00108 |
| all              | U minus ordinary32  | -0.00495 ± 0.00976 | 0.00049 ± 0.00077 | -0.00219 ± 0.00946 |
| all              | U minus replay      | -0.00406 ± 0.00584 | 0.00044 ± 0.00076 | -0.00434 ± 0.00390 |
| all              | replay minus Z      | -0.00166 ± 0.00444 | 0.00115 ± 0.00079 | 0.00664 ± 0.00805  |

## Paired effects: query, all — VUS-PR

| Panel / rights   | Detector            | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------|:-------------------|:-------------------|:-------------------|
| all              | U minus Z           | -0.01086 ± 0.00635 | 0.00815 ± 0.00270  | 0.00674 ± 0.00776  |
| all              | U minus fixed_state | -0.00334 ± 0.00206 | 0.00001 ± 0.00115  | 0.00332 ± 0.00425  |
| all              | U minus ordinary32  | -0.01463 ± 0.00927 | -0.00046 ± 0.00256 | 0.00010 ± 0.01708  |
| all              | U minus replay      | -0.01453 ± 0.00485 | -0.00206 ± 0.00169 | -0.00546 ± 0.00795 |
| all              | replay minus Z      | 0.00367 ± 0.00504  | 0.01021 ± 0.00301  | 0.01220 ± 0.01530  |

## Paired effects: query, all — VUS-ROC

| Panel / rights   | Detector            | PSM                | SWaT               | SMD                |
|:-----------------|:--------------------|:-------------------|:-------------------|:-------------------|
| all              | U minus Z           | -0.00475 ± 0.00247 | -0.00184 ± 0.00305 | 0.00002 ± 0.00109  |
| all              | U minus fixed_state | -0.00188 ± 0.00228 | -0.00005 ± 0.00039 | -0.00155 ± 0.00063 |
| all              | U minus ordinary32  | -0.00563 ± 0.00637 | 0.00080 ± 0.00100  | -0.00309 ± 0.00500 |
| all              | U minus replay      | -0.00470 ± 0.00343 | -0.00032 ± 0.00114 | -0.00377 ± 0.00297 |
| all              | replay minus Z      | -0.00005 ± 0.00243 | -0.00152 ± 0.00358 | 0.00379 ± 0.00399  |

## Paired effects: query, eligible — AP

| Panel / rights   | Detector               | PSM                | SWaT               | SMD               |
|:-----------------|:-----------------------|:-------------------|:-------------------|:------------------|
| eligible         | F minus Z              | -0.00561 ± 0.01393 | 0.00177 ± 0.00222  | 0.07853 ± 0.02969 |
| eligible         | F minus normal_support | -0.00836 ± 0.00314 | -0.00162 ± 0.00164 | 0.06505 ± 0.02982 |
| eligible         | F minus random_F       | 0.07561 ± 0.01723  | -0.01061 ± 0.00210 | 0.27575 ± 0.02121 |
| eligible         | U minus Z              | -0.01040 ± 0.00571 | 0.00640 ± 0.00097  | 0.03216 ± 0.02188 |
| eligible         | U minus fixed_state    | -0.00340 ± 0.00235 | 0.00085 ± 0.00034  | 0.01474 ± 0.00183 |
| eligible         | U minus ordinary32     | -0.01295 ± 0.00932 | -0.00384 ± 0.00148 | 0.01394 ± 0.02476 |
| eligible         | U minus replay         | -0.01314 ± 0.00492 | 0.00107 ± 0.00132  | 0.00315 ± 0.01264 |
| eligible         | normal_support minus Z | 0.00275 ± 0.01099  | 0.00339 ± 0.00081  | 0.01348 ± 0.01707 |
| eligible         | replay minus Z         | 0.00275 ± 0.00354  | 0.00534 ± 0.00047  | 0.02901 ± 0.03394 |

## Paired effects: query, eligible — ROC-AUC

| Panel / rights   | Detector               | PSM                | SWaT               | SMD                |
|:-----------------|:-----------------------|:-------------------|:-------------------|:-------------------|
| eligible         | F minus Z              | -0.00730 ± 0.01550 | 0.00057 ± 0.00038  | 0.00756 ± 0.01388  |
| eligible         | F minus normal_support | -0.00037 ± 0.00487 | -0.00124 ± 0.00029 | -0.00092 ± 0.01225 |
| eligible         | F minus random_F       | 0.10411 ± 0.01976  | -0.00074 ± 0.00130 | 0.25814 ± 0.01007  |
| eligible         | U minus Z              | -0.00572 ± 0.00288 | 0.00159 ± 0.00016  | 0.01061 ± 0.00907  |
| eligible         | U minus fixed_state    | -0.00310 ± 0.00235 | 0.00069 ± 0.00024  | 0.00221 ± 0.00586  |
| eligible         | U minus ordinary32     | -0.00495 ± 0.00976 | 0.00049 ± 0.00077  | 0.00420 ± 0.01697  |
| eligible         | U minus replay         | -0.00406 ± 0.00584 | 0.00044 ± 0.00076  | 0.00218 ± 0.00864  |
| eligible         | normal_support minus Z | -0.00693 ± 0.01067 | 0.00180 ± 0.00014  | 0.00847 ± 0.00668  |
| eligible         | replay minus Z         | -0.00166 ± 0.00444 | 0.00115 ± 0.00079  | 0.00843 ± 0.01251  |

## Paired effects: query, eligible — VUS-PR

| Panel / rights   | Detector               | PSM                | SWaT               | SMD               |
|:-----------------|:-----------------------|:-------------------|:-------------------|:------------------|
| eligible         | F minus Z              | -0.00478 ± 0.01502 | 0.00768 ± 0.00615  | 0.08509 ± 0.02781 |
| eligible         | F minus normal_support | -0.00813 ± 0.00475 | -0.00199 ± 0.00511 | 0.07285 ± 0.02909 |
| eligible         | F minus random_F       | 0.09597 ± 0.02028  | 0.05253 ± 0.00331  | 0.30339 ± 0.01733 |
| eligible         | U minus Z              | -0.01086 ± 0.00635 | 0.00815 ± 0.00270  | 0.03481 ± 0.02310 |
| eligible         | U minus fixed_state    | -0.00334 ± 0.00206 | 0.00001 ± 0.00115  | 0.01692 ± 0.00522 |
| eligible         | U minus ordinary32     | -0.01463 ± 0.00927 | -0.00046 ± 0.00256 | 0.01572 ± 0.02597 |
| eligible         | U minus replay         | -0.01453 ± 0.00485 | -0.00206 ± 0.00169 | 0.00230 ± 0.01297 |
| eligible         | normal_support minus Z | 0.00335 ± 0.01028  | 0.00967 ± 0.00109  | 0.01225 ± 0.01670 |
| eligible         | replay minus Z         | 0.00367 ± 0.00504  | 0.01021 ± 0.00301  | 0.03252 ± 0.03502 |

## Paired effects: query, eligible — VUS-ROC

| Panel / rights   | Detector               | PSM                | SWaT               | SMD               |
|:-----------------|:-----------------------|:-------------------|:-------------------|:------------------|
| eligible         | F minus Z              | -0.00438 ± 0.01519 | 0.00589 ± 0.00840  | 0.00443 ± 0.00700 |
| eligible         | F minus normal_support | -0.00012 ± 0.00664 | 0.00662 ± 0.00681  | 0.00032 ± 0.00815 |
| eligible         | F minus random_F       | 0.16462 ± 0.01997  | 0.03971 ± 0.01045  | 0.21308 ± 0.00498 |
| eligible         | U minus Z              | -0.00475 ± 0.00247 | -0.00184 ± 0.00305 | 0.00811 ± 0.00507 |
| eligible         | U minus fixed_state    | -0.00188 ± 0.00228 | -0.00005 ± 0.00039 | 0.00335 ± 0.00331 |
| eligible         | U minus ordinary32     | -0.00563 ± 0.00637 | 0.00080 ± 0.00100  | 0.00330 ± 0.00634 |
| eligible         | U minus replay         | -0.00470 ± 0.00343 | -0.00032 ± 0.00114 | 0.00186 ± 0.00316 |
| eligible         | normal_support minus Z | -0.00426 ± 0.00870 | -0.00072 ± 0.00274 | 0.00411 ± 0.00393 |
| eligible         | replay minus Z         | -0.00005 ± 0.00243 | -0.00152 ± 0.00358 | 0.00626 ± 0.00466 |

## 3. response counterexamples (AUC)

|   end | contrast         | readout    | local             | system            |
|------:|:-----------------|:-----------|:------------------|:------------------|
|   191 | delay-clean      | deployed   | 0.81421 ± 0.05101 | 0.56658 ± 0.00939 |
|   191 | delay-clean      | peer_off   | 0.78590 ± 0.01526 | 0.58385 ± 0.01080 |
|   191 | delay-clean      | without_dc | 0.83903 ± 0.07145 | 0.58106 ± 0.01080 |
|   191 | delay-propagated | deployed   | 0.61478 ± 0.10910 | 0.52405 ± 0.00775 |
|   191 | delay-propagated | peer_off   | 0.53425 ± 0.00681 | 0.51512 ± 0.00333 |
|   191 | delay-propagated | without_dc | 0.59570 ± 0.08305 | 0.52783 ± 0.01565 |
|   191 | propagated-clean | deployed   | 0.73134 ± 0.02843 | 0.54364 ± 0.01664 |
|   191 | propagated-clean | peer_off   | 0.75743 ± 0.01009 | 0.57107 ± 0.01095 |
|   191 | propagated-clean | without_dc | 0.79024 ± 0.04907 | 0.55523 ± 0.00894 |
|   191 | weak-clean       | deployed   | 0.50544 ± 0.00286 | 0.50052 ± 0.00014 |
|   191 | weak-clean       | peer_off   | 0.50449 ± 0.00119 | 0.50086 ± 0.00021 |
|   191 | weak-clean       | without_dc | 0.50535 ± 0.00292 | 0.50056 ± 0.00014 |

## 3. state counterexamples (AUC)

|   end | contrast             | readout    | local             | system            |
|------:|:---------------------|:-----------|:------------------|:------------------|
|   120 | propagated-clean     | deployed   | 0.70251 ± 0.04321 | 0.84288 ± 0.07280 |
|   120 | propagated-clean     | peer_off   | 0.66298 ± 0.03276 | 0.85095 ± 0.06770 |
|   120 | propagated-clean     | without_dc | 0.76722 ± 0.07594 | 0.85956 ± 0.06829 |
|   120 | violation-clean      | deployed   | 0.83778 ± 0.10970 | 0.86155 ± 0.06884 |
|   120 | violation-clean      | peer_off   | 0.69831 ± 0.02759 | 0.85872 ± 0.06570 |
|   120 | violation-clean      | without_dc | 0.83992 ± 0.10508 | 0.87384 ± 0.06584 |
|   120 | violation-propagated | deployed   | 0.67538 ± 0.16798 | 0.51924 ± 0.02097 |
|   120 | violation-propagated | peer_off   | 0.53490 ± 0.00542 | 0.50199 ± 0.01091 |
|   120 | violation-propagated | without_dc | 0.63538 ± 0.12060 | 0.51765 ± 0.01443 |
|   191 | propagated-clean     | deployed   | 0.75326 ± 0.05783 | 0.97117 ± 0.00315 |
|   191 | propagated-clean     | peer_off   | 0.81322 ± 0.04027 | 0.96958 ± 0.00530 |
|   191 | propagated-clean     | without_dc | 0.87091 ± 0.03238 | 0.97580 ± 0.00366 |
|   191 | violation-clean      | deployed   | 0.95992 ± 0.03055 | 0.98434 ± 0.00414 |
|   191 | violation-clean      | peer_off   | 0.87254 ± 0.03616 | 0.97906 ± 0.00213 |
|   191 | violation-clean      | without_dc | 0.92488 ± 0.01781 | 0.98159 ± 0.00087 |
|   191 | violation-propagated | deployed   | 0.85507 ± 0.11620 | 0.57158 ± 0.05736 |
|   191 | violation-propagated | peer_off   | 0.62167 ± 0.01183 | 0.52648 ± 0.00257 |
|   191 | violation-propagated | without_dc | 0.64124 ± 0.01402 | 0.52340 ± 0.00313 |

## Fixed-weight attribution on excess delay versus normal propagation

Mean ± sample SD over three parents, after equal averaging over lag/noise cells. Hit is the affected receiver's fraction in the top system set. Each crossover uses the same endpoint and aggregation.

| mean        | precision   | cal    | local             | delay_hit         | control_hit       | system            |
|:------------|:------------|:-------|:------------------|:------------------|:------------------|:------------------|
| directional | directional | bins   | 0.94312 ± 0.00326 | 0.92477 ± 0.02292 | 0.22106 ± 0.08073 | 0.81217 ± 0.02824 |
| directional | directional | global | 0.94079 ± 0.00449 | 0.92535 ± 0.02175 | 0.22743 ± 0.07818 | 0.81177 ± 0.02434 |
| directional | operating   | bins   | 0.92763 ± 0.01385 | 0.18692 ± 0.06202 | 0.02141 ± 0.00437 | 0.50705 ± 0.00838 |
| directional | operating   | global | 0.92814 ± 0.01440 | 0.19444 ± 0.04839 | 0.02141 ± 0.00702 | 0.50527 ± 0.00556 |
| operating   | directional | bins   | 0.65964 ± 0.07198 | 0.96528 ± 0.01710 | 0.89294 ± 0.02958 | 0.60525 ± 0.04771 |
| operating   | directional | global | 0.65515 ± 0.06713 | 0.96181 ± 0.01762 | 0.88600 ± 0.03212 | 0.60019 ± 0.04402 |
| operating   | operating   | bins   | 0.73800 ± 0.00558 | 0.57176 ± 0.10292 | 0.28299 ± 0.06659 | 0.53671 ± 0.01071 |
| operating   | operating   | global | 0.74241 ± 0.00147 | 0.61921 ± 0.08768 | 0.31481 ± 0.07129 | 0.53882 ± 0.00850 |
| restore_dc  | operating   | bins   | 0.88056 ± 0.02369 | 0.22627 ± 0.03508 | 0.04572 ± 0.00891 | 0.50799 ± 0.00453 |
| restore_dc  | operating   | global | 0.87971 ± 0.02391 | 0.25463 ± 0.01403 | 0.05150 ± 0.01403 | 0.50991 ± 0.00238 |
