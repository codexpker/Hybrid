# Public detection, normal-reference controls and adaptation

Each cell gives the mean and sample SD across three training seeds where available. Fixed references and single runs have no repeat SD. Within each seed SMD weights each machine equally. The public and mixed panels retain separate time axes. SMD uses 28 machines for public/Z/U and ten for F comparisons. All scores are available at the last observed point of the eight-point block. External rows retain their original context and training permissions. Values are in original 0–1 units.

## Public common endpoints — AP

| Training permission      | Method                     | PSM               | SWaT              | SMD               |
|:-------------------------|:---------------------------|:------------------|:------------------|:------------------|
| Official pretrained      | TimeRadar                  | 0.49407           | 0.73418           | 0.44502           |
| Official pretrained      | DADA                       | 0.39664           | 0.50777           | 0.41522           |
| Official pretrained      | TimeRCD                    | 0.30321           | 0.21739           | 0.47404           |
| Normal statistics        | Level deviation            | 0.43926           | 0.74480           | 0.42206           |
| Target normal            | LEFT                       | 0.57741           | 0.54388           | 0.49928           |
| Target normal            | CATCH                      | 0.43728 ± 0.00844 | NA                | NA                |
| Target normal            | PCA                        | 0.53469           | NA                | NA                |
| Normal source Z          | Previous complete          | 0.30706 ± 0.00108 | 0.11132 ± 0.02426 | 0.10008 ± 0.00103 |
| Normal source Z          | Supported normal reference | 0.36285 ± 0.01138 | 0.72227 ± 0.00118 | 0.10214 ± 0.00319 |
| Source + target normal N | Previous model             | 0.30882 ± 0.00226 | 0.07818 ± 0.00092 | 0.14055 ± 0.00202 |
| Source + target normal N | Supported normal reference | 0.39699 ± 0.00264 | 0.70350 ± 0.03216 | 0.13696 ± 0.00372 |

## Public common endpoints — ROC_AUC

| Training permission      | Method                     | PSM               | SWaT              | SMD               |
|:-------------------------|:---------------------------|:------------------|:------------------|:------------------|
| Official pretrained      | TimeRadar                  | 0.71466           | 0.83964           | 0.81190           |
| Official pretrained      | DADA                       | 0.60411           | 0.79934           | 0.85033           |
| Official pretrained      | TimeRCD                    | 0.47647           | 0.67652           | 0.85920           |
| Normal statistics        | Level deviation            | 0.65373           | 0.83160           | 0.78987           |
| Target normal            | LEFT                       | 0.77542           | 0.82067           | 0.87759           |
| Target normal            | CATCH                      | 0.64611 ± 0.00608 | NA                | NA                |
| Target normal            | PCA                        | 0.79204           | NA                | NA                |
| Normal source Z          | Previous complete          | 0.53285 ± 0.00053 | 0.46979 ± 0.14675 | 0.67972 ± 0.00393 |
| Normal source Z          | Supported normal reference | 0.58523 ± 0.00594 | 0.82336 ± 0.00160 | 0.64705 ± 0.00885 |
| Source + target normal N | Previous model             | 0.52299 ± 0.00694 | 0.23626 ± 0.00832 | 0.68335 ± 0.00274 |
| Source + target normal N | Supported normal reference | 0.59800 ± 0.00424 | 0.82314 ± 0.00373 | 0.63551 ± 0.01106 |

## Public common endpoints — VUS_PR

| Training permission      | Method                     | PSM               | SWaT              | SMD               |
|:-------------------------|:---------------------------|:------------------|:------------------|:------------------|
| Official pretrained      | TimeRadar                  | 0.46238           | 0.47547           | 0.46744           |
| Official pretrained      | DADA                       | 0.44051           | 0.43490           | 0.47564           |
| Official pretrained      | TimeRCD                    | 0.34991           | 0.20888           | 0.51689           |
| Normal statistics        | Level deviation            | 0.44819           | 0.46424           | 0.42066           |
| Target normal            | LEFT                       | 0.57461           | 0.53472           | 0.54262           |
| Target normal            | CATCH                      | 0.52762 ± 0.00866 | NA                | NA                |
| Target normal            | PCA                        | 0.52924           | NA                | NA                |
| Normal source Z          | Previous complete          | 0.34607 ± 0.00256 | 0.11482 ± 0.02467 | 0.13287 ± 0.00250 |
| Normal source Z          | Supported normal reference | 0.36315 ± 0.00527 | 0.62857 ± 0.00398 | 0.13066 ± 0.00490 |
| Source + target normal N | Previous model             | 0.35270 ± 0.00282 | 0.08177 ± 0.00092 | 0.16629 ± 0.00190 |
| Source + target normal N | Supported normal reference | 0.41238 ± 0.00346 | 0.62383 ± 0.00575 | 0.15575 ± 0.00331 |

## Public common endpoints — VUS_ROC

| Training permission      | Method                     | PSM               | SWaT              | SMD               |
|:-------------------------|:---------------------------|:------------------|:------------------|:------------------|
| Official pretrained      | TimeRadar                  | 0.65406           | 0.67138           | 0.86879           |
| Official pretrained      | DADA                       | 0.65121           | 0.76478           | 0.89866           |
| Official pretrained      | TimeRCD                    | 0.53235           | 0.64086           | 0.90940           |
| Normal statistics        | Level deviation            | 0.65555           | 0.64378           | 0.85445           |
| Target normal            | LEFT                       | 0.78491           | 0.80910           | 0.91732           |
| Target normal            | CATCH                      | 0.69557 ± 0.00667 | NA                | NA                |
| Target normal            | PCA                        | 0.76573           | NA                | NA                |
| Normal source Z          | Previous complete          | 0.58255 ± 0.00253 | 0.48052 ± 0.14554 | 0.77275 ± 0.00157 |
| Normal source Z          | Supported normal reference | 0.58876 ± 0.00420 | 0.78315 ± 0.00532 | 0.73553 ± 0.00757 |
| Source + target normal N | Previous model             | 0.57649 ± 0.00695 | 0.24965 ± 0.00830 | 0.77944 ± 0.00297 |
| Source + target normal N | Supported normal reference | 0.62357 ± 0.00625 | 0.78556 ± 0.00855 | 0.72194 ± 0.00785 |

## Mechanism controls on the public axis — AP

| Training permission   | Method                                     | PSM               | SWaT              | SMD               |
|:----------------------|:-------------------------------------------|:------------------|:------------------|:------------------|
| Source Z              | Previous weights, maximum NLL              | 0.35370 ± 0.00400 | 0.07876 ± 0.00052 | 0.12633 ± 0.00370 |
| Source Z              | Previous weights, two-sided                | 0.30706 ± 0.00108 | 0.11132 ± 0.02426 | 0.10008 ± 0.00103 |
| Source Z              | Previous weights, one-sided                | 0.29986 ± 0.00461 | 0.13560 ± 0.02876 | 0.09204 ± 0.00131 |
| Source Z              | Supported affine only, one-sided           | 0.29865 ± 0.00509 | 0.10387 ± 0.00636 | 0.09145 ± 0.00135 |
| Source Z              | Normal interval only, one-sided (one seed) | 0.36663           | 0.72423           | 0.10302           |
| Source Z              | Full weights, maximum NLL                  | 0.39247 ± 0.00795 | 0.28982 ± 0.16773 | 0.12720 ± 0.00631 |
| Source Z              | Full weights, two-sided                    | 0.36438 ± 0.01093 | 0.72152 ± 0.00125 | 0.11115 ± 0.00470 |
| Source Z              | Full, one-sided                            | 0.36285 ± 0.01138 | 0.72227 ± 0.00118 | 0.10214 ± 0.00319 |
| Source Z              | Matched time coordinates                   | 0.36602 ± 0.01684 | 0.72065 ± 0.00725 | 0.10201 ± 0.00960 |
| Source Z              | Matched Fourier coordinates                | 0.35398 ± 0.01234 | 0.72592 ± 0.00429 | 0.09744 ± 0.00100 |

## Mechanism controls on the public axis — ROC_AUC

| Training permission   | Method                                     | PSM               | SWaT              | SMD               |
|:----------------------|:-------------------------------------------|:------------------|:------------------|:------------------|
| Source Z              | Previous weights, maximum NLL              | 0.60457 ± 0.00226 | 0.22572 ± 0.00216 | 0.77016 ± 0.00827 |
| Source Z              | Previous weights, two-sided                | 0.53285 ± 0.00053 | 0.46979 ± 0.14675 | 0.67972 ± 0.00393 |
| Source Z              | Previous weights, one-sided                | 0.51785 ± 0.01125 | 0.57154 ± 0.09965 | 0.62735 ± 0.01931 |
| Source Z              | Supported affine only, one-sided           | 0.51521 ± 0.01022 | 0.45759 ± 0.03896 | 0.62066 ± 0.01789 |
| Source Z              | Normal interval only, one-sided (one seed) | 0.58516           | 0.82243           | 0.65509           |
| Source Z              | Full weights, maximum NLL                  | 0.60665 ± 0.00808 | 0.72326 ± 0.06397 | 0.67841 ± 0.00740 |
| Source Z              | Full weights, two-sided                    | 0.59296 ± 0.00736 | 0.82238 ± 0.00124 | 0.68338 ± 0.00815 |
| Source Z              | Full, one-sided                            | 0.58523 ± 0.00594 | 0.82336 ± 0.00160 | 0.64705 ± 0.00885 |
| Source Z              | Matched time coordinates                   | 0.58986 ± 0.02168 | 0.82367 ± 0.00264 | 0.64938 ± 0.03400 |
| Source Z              | Matched Fourier coordinates                | 0.58156 ± 0.00919 | 0.82480 ± 0.00103 | 0.62864 ± 0.00656 |

## Mechanism controls on the public axis — VUS_PR

| Training permission   | Method                                     | PSM               | SWaT              | SMD               |
|:----------------------|:-------------------------------------------|:------------------|:------------------|:------------------|
| Source Z              | Previous weights, maximum NLL              | 0.40532 ± 0.00445 | 0.08349 ± 0.00062 | 0.16620 ± 0.00399 |
| Source Z              | Previous weights, two-sided                | 0.34607 ± 0.00256 | 0.11482 ± 0.02467 | 0.13287 ± 0.00250 |
| Source Z              | Previous weights, one-sided                | 0.33326 ± 0.00368 | 0.13942 ± 0.02937 | 0.12215 ± 0.00056 |
| Source Z              | Supported affine only, one-sided           | 0.33104 ± 0.00404 | 0.10699 ± 0.00645 | 0.12052 ± 0.00082 |
| Source Z              | Normal interval only, one-sided (one seed) | 0.36675           | 0.63596           | 0.13323           |
| Source Z              | Full weights, maximum NLL                  | 0.40733 ± 0.00847 | 0.27664 ± 0.15052 | 0.15796 ± 0.00763 |
| Source Z              | Full weights, two-sided                    | 0.36689 ± 0.00628 | 0.62797 ± 0.00475 | 0.14184 ± 0.00634 |
| Source Z              | Full, one-sided                            | 0.36315 ± 0.00527 | 0.62857 ± 0.00398 | 0.13066 ± 0.00490 |
| Source Z              | Matched time coordinates                   | 0.36423 ± 0.01201 | 0.62739 ± 0.00103 | 0.13135 ± 0.00975 |
| Source Z              | Matched Fourier coordinates                | 0.35846 ± 0.00695 | 0.62903 ± 0.00480 | 0.12559 ± 0.00099 |

## Mechanism controls on the public axis — VUS_ROC

| Training permission   | Method                                     | PSM               | SWaT              | SMD               |
|:----------------------|:-------------------------------------------|:------------------|:------------------|:------------------|
| Source Z              | Previous weights, maximum NLL              | 0.65548 ± 0.00212 | 0.24238 ± 0.00223 | 0.83567 ± 0.00645 |
| Source Z              | Previous weights, two-sided                | 0.58255 ± 0.00253 | 0.48052 ± 0.14554 | 0.77275 ± 0.00157 |
| Source Z              | Previous weights, one-sided                | 0.56034 ± 0.00963 | 0.58063 ± 0.09895 | 0.73625 ± 0.01285 |
| Source Z              | Supported affine only, one-sided           | 0.55716 ± 0.00860 | 0.46735 ± 0.03854 | 0.73093 ± 0.01187 |
| Source Z              | Normal interval only, one-sided (one seed) | 0.59131           | 0.78734           | 0.74275           |
| Source Z              | Full weights, maximum NLL                  | 0.62942 ± 0.00706 | 0.64829 ± 0.06643 | 0.75009 ± 0.00684 |
| Source Z              | Full weights, two-sided                    | 0.59725 ± 0.00668 | 0.78217 ± 0.00549 | 0.76315 ± 0.00703 |
| Source Z              | Full, one-sided                            | 0.58876 ± 0.00420 | 0.78315 ± 0.00532 | 0.73553 ± 0.00757 |
| Source Z              | Matched time coordinates                   | 0.58794 ± 0.01599 | 0.78419 ± 0.00516 | 0.73427 ± 0.02324 |
| Source Z              | Matched Fourier coordinates                | 0.58370 ± 0.00787 | 0.78558 ± 0.00139 | 0.72056 ± 0.00552 |

## Isolated QUERY; SMD all machines — AP

| Training permission   | Method                     | PSM               | SWaT              | SMD               |
|:----------------------|:---------------------------|:------------------|:------------------|:------------------|
| Source Z              | Frozen model               | 0.37176 ± 0.01468 | 0.79233 ± 0.00144 | 0.11734 ± 0.00348 |
| Mixed U               | Ordinary prediction update | 0.37182 ± 0.01465 | 0.79238 ± 0.00141 | 0.11738 ± 0.00348 |
| Mixed U + source      | Ordinary prediction replay | 0.37180 ± 0.01468 | 0.79235 ± 0.00144 | 0.11746 ± 0.00347 |
| Mixed U + source      | Robust prediction replay   | 0.37181 ± 0.01466 | 0.79237 ± 0.00144 | 0.11747 ± 0.00349 |

## Isolated QUERY; SMD all machines — ROC_AUC

| Training permission   | Method                     | PSM               | SWaT              | SMD               |
|:----------------------|:---------------------------|:------------------|:------------------|:------------------|
| Source Z              | Frozen model               | 0.59881 ± 0.00436 | 0.85774 ± 0.00189 | 0.62657 ± 0.01102 |
| Mixed U               | Ordinary prediction update | 0.59883 ± 0.00435 | 0.85778 ± 0.00186 | 0.62682 ± 0.01104 |
| Mixed U + source      | Ordinary prediction replay | 0.59883 ± 0.00436 | 0.85776 ± 0.00187 | 0.62667 ± 0.01105 |
| Mixed U + source      | Robust prediction replay   | 0.59883 ± 0.00435 | 0.85777 ± 0.00186 | 0.62677 ± 0.01104 |

## Isolated QUERY; SMD all machines — VUS_PR

| Training permission   | Method                     | PSM               | SWaT              | SMD               |
|:----------------------|:---------------------------|:------------------|:------------------|:------------------|
| Source Z              | Frozen model               | 0.36579 ± 0.00821 | 0.72762 ± 0.00987 | 0.14479 ± 0.00514 |
| Mixed U               | Ordinary prediction update | 0.36582 ± 0.00818 | 0.72748 ± 0.01007 | 0.14485 ± 0.00515 |
| Mixed U + source      | Ordinary prediction replay | 0.36581 ± 0.00822 | 0.72764 ± 0.00989 | 0.14487 ± 0.00513 |
| Mixed U + source      | Robust prediction replay   | 0.36582 ± 0.00819 | 0.72765 ± 0.00990 | 0.14487 ± 0.00512 |

## Isolated QUERY; SMD all machines — VUS_ROC

| Training permission   | Method                     | PSM               | SWaT              | SMD               |
|:----------------------|:---------------------------|:------------------|:------------------|:------------------|
| Source Z              | Frozen model               | 0.59217 ± 0.00389 | 0.83910 ± 0.00879 | 0.71765 ± 0.00933 |
| Mixed U               | Ordinary prediction update | 0.59217 ± 0.00390 | 0.83913 ± 0.00883 | 0.71774 ± 0.00931 |
| Mixed U + source      | Ordinary prediction replay | 0.59218 ± 0.00390 | 0.83912 ± 0.00882 | 0.71770 ± 0.00932 |
| Mixed U + source      | Robust prediction replay   | 0.59218 ± 0.00390 | 0.83914 ± 0.00883 | 0.71776 ± 0.00934 |

## Isolated QUERY; matched F eligibility — AP

| Training permission     | Method                   | PSM               | SWaT              | SMD               |
|:------------------------|:-------------------------|:------------------|:------------------|:------------------|
| Source Z                | Frozen model             | 0.37176 ± 0.01468 | 0.79233 ± 0.00144 | 0.14184 ± 0.00604 |
| Mixed U + source        | Robust prediction replay | 0.37181 ± 0.01466 | 0.79237 ± 0.00144 | 0.14187 ± 0.00603 |
| Normal support + source | Normal continuation      | 0.37182 ± 0.01464 | 0.79234 ± 0.00145 | 0.14177 ± 0.00602 |
| One event + source      | Event-ranked F           | 0.37185 ± 0.01461 | 0.79190 ± 0.00153 | 0.14195 ± 0.00625 |

## Isolated QUERY; matched F eligibility — ROC_AUC

| Training permission     | Method                   | PSM               | SWaT              | SMD               |
|:------------------------|:-------------------------|:------------------|:------------------|:------------------|
| Source Z                | Frozen model             | 0.59881 ± 0.00436 | 0.85774 ± 0.00189 | 0.66177 ± 0.01648 |
| Mixed U + source        | Robust prediction replay | 0.59883 ± 0.00435 | 0.85777 ± 0.00186 | 0.66201 ± 0.01648 |
| Normal support + source | Normal continuation      | 0.59879 ± 0.00435 | 0.85775 ± 0.00188 | 0.66154 ± 0.01643 |
| One event + source      | Event-ranked F           | 0.59878 ± 0.00438 | 0.85729 ± 0.00231 | 0.66267 ± 0.01721 |

## Isolated QUERY; matched F eligibility — VUS_PR

| Training permission     | Method                   | PSM               | SWaT              | SMD               |
|:------------------------|:-------------------------|:------------------|:------------------|:------------------|
| Source Z                | Frozen model             | 0.36579 ± 0.00821 | 0.72762 ± 0.00987 | 0.17814 ± 0.00819 |
| Mixed U + source        | Robust prediction replay | 0.36582 ± 0.00819 | 0.72765 ± 0.00990 | 0.17811 ± 0.00811 |
| Normal support + source | Normal continuation      | 0.36582 ± 0.00819 | 0.72759 ± 0.00991 | 0.17797 ± 0.00806 |
| One event + source      | Event-ranked F           | 0.36581 ± 0.00816 | 0.72776 ± 0.00987 | 0.17818 ± 0.00840 |

## Isolated QUERY; matched F eligibility — VUS_ROC

| Training permission     | Method                   | PSM               | SWaT              | SMD               |
|:------------------------|:-------------------------|:------------------|:------------------|:------------------|
| Source Z                | Frozen model             | 0.59217 ± 0.00389 | 0.83910 ± 0.00879 | 0.77387 ± 0.01596 |
| Mixed U + source        | Robust prediction replay | 0.59218 ± 0.00390 | 0.83914 ± 0.00883 | 0.77391 ± 0.01596 |
| Normal support + source | Normal continuation      | 0.59210 ± 0.00388 | 0.83906 ± 0.00880 | 0.77356 ± 0.01593 |
| One event + source      | Event-ranked F           | 0.59209 ± 0.00393 | 0.83870 ± 0.00825 | 0.77431 ± 0.01661 |
