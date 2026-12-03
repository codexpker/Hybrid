# Public detector comparisons

Public common endpoints only. Columns give raw metrics, as the mean ± sample SD over three paired network seeds after equal averaging of all 28 SMD machines. PSM and SWaT each have one series. Archived fixed or single-run baselines have no seed SD. External training rights and context differ. New receiver scores become available at the last observation of the eight-point block.

## Public detection — AP

| Training          | Detector                                  | PSM               | SWaT              | SMD               |
|:------------------|:------------------------------------------|:------------------|:------------------|:------------------|
| Pretrained        | Official TimeRadar                        | 0.49407           | 0.73418           | 0.44502           |
| Pretrained        | DADA                                      | 0.39664           | 0.50777           | 0.41522           |
| Pretrained        | TimeRCD                                   | 0.30321           | 0.21739           | 0.47404           |
| Normal statistics | Level deviation                           | 0.43926           | 0.74480           | 0.42206           |
| Target normal     | LEFT                                      | 0.57741           | 0.54388           | 0.49928           |
| Target normal     | CATCH                                     | 0.43728 ± 0.00844 | NA                | NA                |
| Target normal     | PCA                                       | 0.53469           | NA                | NA                |
| Source normal FIT | Constrained persistence                   | 0.39170           | 0.73076           | 0.17319           |
| Source normal     | Anchored decoupled                        | 0.33299 ± 0.00352 | 0.71724 ± 0.00111 | 0.15271 ± 0.00340 |
| Source normal     | Anchored joint NLL                        | 0.36184 ± 0.00341 | 0.72392 ± 0.00232 | 0.16765 ± 0.00916 |
| Source normal     | Receiver mean and network precision       | 0.36483 ± 0.01256 | 0.72332 ± 0.00368 | 0.11861 ± 0.01186 |
| Source normal     | Same mean and simple precision            | 0.40142 ± 0.00198 | 0.73029 ± 0.00008 | 0.18760 ± 0.00020 |
| Source normal     | Same mean and relation scale              | 0.35502 ± 0.00520 | 0.72293 ± 0.00036 | 0.21406 ± 0.00186 |
| Source normal     | Time-coordinate parent and relation scale | 0.34644 ± 0.00630 | 0.72312 ± 0.00367 | 0.16766 ± 0.01528 |

## Public detection — ROC-AUC

| Training          | Detector                                  | PSM               | SWaT              | SMD               |
|:------------------|:------------------------------------------|:------------------|:------------------|:------------------|
| Pretrained        | Official TimeRadar                        | 0.71466           | 0.83964           | 0.81190           |
| Pretrained        | DADA                                      | 0.60411           | 0.79934           | 0.85033           |
| Pretrained        | TimeRCD                                   | 0.47647           | 0.67652           | 0.85920           |
| Normal statistics | Level deviation                           | 0.65373           | 0.83160           | 0.78987           |
| Target normal     | LEFT                                      | 0.77542           | 0.82067           | 0.87759           |
| Target normal     | CATCH                                     | 0.64611 ± 0.00608 | NA                | NA                |
| Target normal     | PCA                                       | 0.79204           | NA                | NA                |
| Source normal FIT | Constrained persistence                   | 0.61317           | 0.82804           | 0.76957           |
| Source normal     | Anchored decoupled                        | 0.58454 ± 0.00565 | 0.82358 ± 0.00295 | 0.76875 ± 0.00165 |
| Source normal     | Anchored joint NLL                        | 0.58873 ± 0.00232 | 0.82298 ± 0.00068 | 0.79113 ± 0.01025 |
| Source normal     | Receiver mean and network precision       | 0.58524 ± 0.01135 | 0.82430 ± 0.00207 | 0.70453 ± 0.02655 |
| Source normal     | Same mean and simple precision            | 0.62478 ± 0.00162 | 0.82633 ± 0.00020 | 0.79453 ± 0.00195 |
| Source normal     | Same mean and relation scale              | 0.59265 ± 0.00794 | 0.81816 ± 0.00121 | 0.80544 ± 0.00198 |
| Source normal     | Time-coordinate parent and relation scale | 0.58135 ± 0.00469 | 0.81637 ± 0.00192 | 0.78492 ± 0.01045 |

## Public detection — VUS-PR

| Training          | Detector                                  | PSM               | SWaT              | SMD               |
|:------------------|:------------------------------------------|:------------------|:------------------|:------------------|
| Pretrained        | Official TimeRadar                        | 0.46238           | 0.47547           | 0.46744           |
| Pretrained        | DADA                                      | 0.44051           | 0.43490           | 0.47564           |
| Pretrained        | TimeRCD                                   | 0.34991           | 0.20888           | 0.51689           |
| Normal statistics | Level deviation                           | 0.44819           | 0.46424           | 0.42066           |
| Target normal     | LEFT                                      | 0.57461           | 0.53472           | 0.54262           |
| Target normal     | CATCH                                     | 0.52762 ± 0.00866 | NA                | NA                |
| Target normal     | PCA                                       | 0.52924           | NA                | NA                |
| Source normal FIT | Constrained persistence                   | 0.37051           | 0.60620           | 0.21423           |
| Source normal     | Anchored decoupled                        | 0.35263 ± 0.00278 | 0.63262 ± 0.00696 | 0.19189 ± 0.00563 |
| Source normal     | Anchored joint NLL                        | 0.36570 ± 0.00128 | 0.62996 ± 0.00212 | 0.20946 ± 0.00989 |
| Source normal     | Receiver mean and network precision       | 0.36827 ± 0.00930 | 0.63174 ± 0.00314 | 0.14832 ± 0.01180 |
| Source normal     | Same mean and simple precision            | 0.37727 ± 0.00090 | 0.60614 ± 0.00056 | 0.23548 ± 0.00077 |
| Source normal     | Same mean and relation scale              | 0.37068 ± 0.00499 | 0.63286 ± 0.00167 | 0.25715 ± 0.00105 |
| Source normal     | Time-coordinate parent and relation scale | 0.35878 ± 0.00565 | 0.62710 ± 0.00081 | 0.21408 ± 0.01627 |

## Public detection — VUS-ROC

| Training          | Detector                                  | PSM               | SWaT              | SMD               |
|:------------------|:------------------------------------------|:------------------|:------------------|:------------------|
| Pretrained        | Official TimeRadar                        | 0.65406           | 0.67138           | 0.86879           |
| Pretrained        | DADA                                      | 0.65121           | 0.76478           | 0.89866           |
| Pretrained        | TimeRCD                                   | 0.53235           | 0.64086           | 0.90940           |
| Normal statistics | Level deviation                           | 0.65555           | 0.64378           | 0.85445           |
| Target normal     | LEFT                                      | 0.78491           | 0.80910           | 0.91732           |
| Target normal     | CATCH                                     | 0.69557 ± 0.00667 | NA                | NA                |
| Target normal     | PCA                                       | 0.76573           | NA                | NA                |
| Source normal FIT | Constrained persistence                   | 0.59628           | 0.76387           | 0.81870           |
| Source normal     | Anchored decoupled                        | 0.58448 ± 0.00501 | 0.79220 ± 0.00434 | 0.82544 ± 0.00285 |
| Source normal     | Anchored joint NLL                        | 0.59252 ± 0.00086 | 0.78713 ± 0.00144 | 0.84098 ± 0.00983 |
| Source normal     | Receiver mean and network precision       | 0.59109 ± 0.01128 | 0.78397 ± 0.00405 | 0.77770 ± 0.01920 |
| Source normal     | Same mean and simple precision            | 0.60680 ± 0.00189 | 0.76315 ± 0.00100 | 0.83692 ± 0.00172 |
| Source normal     | Same mean and relation scale              | 0.60877 ± 0.00719 | 0.78081 ± 0.00226 | 0.86310 ± 0.00269 |
| Source normal     | Time-coordinate parent and relation scale | 0.59205 ± 0.00802 | 0.77534 ± 0.00590 | 0.84258 ± 0.00991 |

## Paired differences — AP

| Panel   | Contrast                                    | PSM                | SWaT               | SMD               |
|:--------|:--------------------------------------------|:-------------------|:-------------------|:------------------|
| Public  | endpoint_conditional minus endpoint_network | -0.00982 ± 0.01479 | -0.00040 ± 0.00401 | 0.09546 ± 0.01372 |
| Public  | endpoint_conditional minus endpoint_simple  | -0.04640 ± 0.00364 | -0.00737 ± 0.00038 | 0.02646 ± 0.00202 |
| Public  | endpoint_conditional minus persistence      | -0.03668 ± 0.00520 | -0.00783 ± 0.00036 | 0.04087 ± 0.00186 |
| Public  | endpoint_conditional minus time_conditional | 0.00858 ± 0.00956  | -0.00019 ± 0.00387 | 0.04640 ± 0.01345 |
| Public  | endpoint_simple minus endpoint_network      | 0.03659 ± 0.01218  | 0.00697 ± 0.00364  | 0.06900 ± 0.01170 |
| Public  | endpoint_simple minus persistence           | 0.00972 ± 0.00198  | -0.00046 ± 0.00008 | 0.01441 ± 0.00020 |

## Paired differences — ROC-AUC

| Panel   | Contrast                                    | PSM                | SWaT               | SMD               |
|:--------|:--------------------------------------------|:-------------------|:-------------------|:------------------|
| Public  | endpoint_conditional minus endpoint_network | 0.00741 ± 0.00949  | -0.00614 ± 0.00099 | 0.10091 ± 0.02515 |
| Public  | endpoint_conditional minus endpoint_simple  | -0.03213 ± 0.00644 | -0.00817 ± 0.00111 | 0.01091 ± 0.00385 |
| Public  | endpoint_conditional minus persistence      | -0.02052 ± 0.00794 | -0.00988 ± 0.00121 | 0.03587 ± 0.00198 |
| Public  | endpoint_conditional minus time_conditional | 0.01130 ± 0.01169  | 0.00179 ± 0.00165  | 0.02052 ± 0.01105 |
| Public  | endpoint_simple minus endpoint_network      | 0.03954 ± 0.01009  | 0.00204 ± 0.00202  | 0.09000 ± 0.02840 |
| Public  | endpoint_simple minus persistence           | 0.01160 ± 0.00162  | -0.00171 ± 0.00020 | 0.02496 ± 0.00195 |

## Paired differences — VUS-PR

| Panel   | Contrast                                    | PSM                | SWaT               | SMD               |
|:--------|:--------------------------------------------|:-------------------|:-------------------|:------------------|
| Public  | endpoint_conditional minus endpoint_network | 0.00241 ± 0.01072  | 0.00112 ± 0.00463  | 0.10883 ± 0.01237 |
| Public  | endpoint_conditional minus endpoint_simple  | -0.00659 ± 0.00411 | 0.02671 ± 0.00221  | 0.02167 ± 0.00178 |
| Public  | endpoint_conditional minus persistence      | 0.00017 ± 0.00499  | 0.02666 ± 0.00167  | 0.04293 ± 0.00105 |
| Public  | endpoint_conditional minus time_conditional | 0.01190 ± 0.00904  | 0.00575 ± 0.00191  | 0.04307 ± 0.01556 |
| Public  | endpoint_simple minus endpoint_network      | 0.00900 ± 0.00918  | -0.02560 ± 0.00282 | 0.08716 ± 0.01118 |
| Public  | endpoint_simple minus persistence           | 0.00676 ± 0.00090  | -0.00005 ± 0.00056 | 0.02125 ± 0.00077 |

## Paired differences — VUS-ROC

| Panel   | Contrast                                    | PSM               | SWaT               | SMD               |
|:--------|:--------------------------------------------|:------------------|:-------------------|:------------------|
| Public  | endpoint_conditional minus endpoint_network | 0.01768 ± 0.01041 | -0.00316 ± 0.00382 | 0.08540 ± 0.01699 |
| Public  | endpoint_conditional minus endpoint_simple  | 0.00198 ± 0.00532 | 0.01766 ± 0.00144  | 0.02619 ± 0.00441 |
| Public  | endpoint_conditional minus persistence      | 0.01250 ± 0.00719 | 0.01694 ± 0.00226  | 0.04440 ± 0.00269 |
| Public  | endpoint_conditional minus time_conditional | 0.01673 ± 0.01417 | 0.00548 ± 0.00386  | 0.02052 ± 0.01098 |
| Public  | endpoint_simple minus endpoint_network      | 0.01570 ± 0.01034 | -0.02082 ± 0.00424 | 0.05921 ± 0.02071 |
| Public  | endpoint_simple minus persistence           | 0.01052 ± 0.00189 | -0.00072 ± 0.00100 | 0.01822 ± 0.00172 |
