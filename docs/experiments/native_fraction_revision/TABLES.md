# Public detection, adaptation and mechanism controls

All four metrics are in 0–1 units. Entries with ± give mean and sample SD across three paired training seeds. SMD is macro-averaged per seed before repeat statistics. Single archived references have no fabricated SD. CATCH aggregates its three archived runs. The non-causal external window scores retain their original availability; the new score is available at the eighth observed endpoint. External methods retain their original statistical permissions. F uses one event per eligible task. [Entity metrics](entity.csv) · [Individual paired contrasts](entity_pairs.csv) · [Seed and cohort identity](seed_macro.csv)

## Public common points; archived training permissions — AP

|                       | PSM               | SWaT    | SMD     |
|:----------------------|:------------------|:--------|:--------|
| Official TimeRadar    | 0.49407           | 0.73418 | 0.44502 |
| DADA                  | 0.39664           | 0.50777 | 0.41522 |
| TimeRCD               | 0.30321           | 0.21739 | 0.47404 |
| Level deviation       | 0.43926           | 0.74480 | 0.42206 |
| LEFT (target normal)  | 0.57741           | 0.54388 | 0.49928 |
| CATCH (target normal) | 0.43728 ± 0.00844 | NA      | NA      |
| PCA (target normal)   | 0.53469           | NA      | NA      |

## Public common points; archived training permissions — ROC-AUC

|                       | PSM               | SWaT    | SMD     |
|:----------------------|:------------------|:--------|:--------|
| Official TimeRadar    | 0.71466           | 0.83964 | 0.81190 |
| DADA                  | 0.60411           | 0.79934 | 0.85033 |
| TimeRCD               | 0.47647           | 0.67652 | 0.85920 |
| Level deviation       | 0.65373           | 0.83160 | 0.78987 |
| LEFT (target normal)  | 0.77542           | 0.82067 | 0.87759 |
| CATCH (target normal) | 0.64611 ± 0.00608 | NA      | NA      |
| PCA (target normal)   | 0.79204           | NA      | NA      |

## Public common points; archived training permissions — VUS-PR

|                       | PSM               | SWaT    | SMD     |
|:----------------------|:------------------|:--------|:--------|
| Official TimeRadar    | 0.46238           | 0.47547 | 0.46744 |
| DADA                  | 0.44051           | 0.43490 | 0.47564 |
| TimeRCD               | 0.34991           | 0.20888 | 0.51689 |
| Level deviation       | 0.44819           | 0.46424 | 0.42066 |
| LEFT (target normal)  | 0.57461           | 0.53472 | 0.54262 |
| CATCH (target normal) | 0.52762 ± 0.00866 | NA      | NA      |
| PCA (target normal)   | 0.52924           | NA      | NA      |

## Public common points; archived training permissions — VUS-ROC

|                       | PSM               | SWaT    | SMD     |
|:----------------------|:------------------|:--------|:--------|
| Official TimeRadar    | 0.65406           | 0.67138 | 0.86879 |
| DADA                  | 0.65121           | 0.76478 | 0.89866 |
| TimeRCD               | 0.53235           | 0.64086 | 0.90940 |
| Level deviation       | 0.65555           | 0.64378 | 0.85445 |
| LEFT (target normal)  | 0.78491           | 0.80910 | 0.91732 |
| CATCH (target normal) | 0.69557 ± 0.00667 | NA      | NA      |
| PCA (target normal)   | 0.76573           | NA      | NA      |

## Public common points; normal sources only — AP

|                        | PSM               | SWaT              | SMD               |
|:-----------------------|:------------------|:------------------|:------------------|
| Prior adaptive density | 0.35058 ± 0.00667 | 0.07946 ± 0.00013 | 0.13546 ± 0.00296 |
| Revised time           | 0.30389 ± 0.00320 | 0.08405 ± 0.00956 | 0.10188 ± 0.00397 |
| Revised Fourier        | 0.30090 ± 0.00490 | 0.08965 ± 0.01787 | 0.09950 ± 0.00109 |
| Revised adaptive       | 0.30706 ± 0.00108 | 0.11132 ± 0.02426 | 0.10008 ± 0.00103 |

## Public common points; normal sources only — ROC-AUC

|                        | PSM               | SWaT              | SMD               |
|:-----------------------|:------------------|:------------------|:------------------|
| Prior adaptive density | 0.60199 ± 0.00624 | 0.22720 ± 0.00033 | 0.76672 ± 0.00923 |
| Revised time           | 0.52799 ± 0.00855 | 0.29617 ± 0.08780 | 0.69186 ± 0.00838 |
| Revised Fourier        | 0.52322 ± 0.00678 | 0.32019 ± 0.12182 | 0.67636 ± 0.01022 |
| Revised adaptive       | 0.53285 ± 0.00053 | 0.46979 ± 0.14675 | 0.67972 ± 0.00393 |

## Public common points; normal sources only — VUS-PR

|                        | PSM               | SWaT              | SMD               |
|:-----------------------|:------------------|:------------------|:------------------|
| Prior adaptive density | 0.40030 ± 0.00860 | 0.08409 ± 0.00024 | 0.17289 ± 0.00420 |
| Revised time           | 0.34116 ± 0.00347 | 0.08738 ± 0.00941 | 0.13777 ± 0.00557 |
| Revised Fourier        | 0.33901 ± 0.00726 | 0.09316 ± 0.01793 | 0.13221 ± 0.00120 |
| Revised adaptive       | 0.34607 ± 0.00256 | 0.11482 ± 0.02467 | 0.13287 ± 0.00250 |

## Public common points; normal sources only — VUS-ROC

|                        | PSM               | SWaT              | SMD               |
|:-----------------------|:------------------|:------------------|:------------------|
| Prior adaptive density | 0.65221 ± 0.00639 | 0.24402 ± 0.00046 | 0.83313 ± 0.00758 |
| Revised time           | 0.57576 ± 0.00921 | 0.30880 ± 0.08673 | 0.78478 ± 0.00787 |
| Revised Fourier        | 0.57304 ± 0.00861 | 0.33306 ± 0.12020 | 0.76887 ± 0.00879 |
| Revised adaptive       | 0.58255 ± 0.00253 | 0.48052 ± 0.14554 | 0.77275 ± 0.00157 |

## Public common points; target normal FIT and SELECT — AP

|                             | PSM               | SWaT              | SMD               |
|:----------------------------|:------------------|:------------------|:------------------|
| Fresh target training       | 0.31849 ± 0.00190 | 0.07846 ± 0.00130 | 0.13716 ± 0.00027 |
| Source then target training | 0.30882 ± 0.00226 | 0.07818 ± 0.00092 | 0.14055 ± 0.00202 |

## Public common points; target normal FIT and SELECT — ROC-AUC

|                             | PSM               | SWaT              | SMD               |
|:----------------------------|:------------------|:------------------|:------------------|
| Fresh target training       | 0.53944 ± 0.00189 | 0.24222 ± 0.01132 | 0.68565 ± 0.00383 |
| Source then target training | 0.52299 ± 0.00694 | 0.23626 ± 0.00832 | 0.68335 ± 0.00274 |

## Public common points; target normal FIT and SELECT — VUS-PR

|                             | PSM               | SWaT              | SMD               |
|:----------------------------|:------------------|:------------------|:------------------|
| Fresh target training       | 0.36575 ± 0.00264 | 0.08186 ± 0.00127 | 0.16483 ± 0.00049 |
| Source then target training | 0.35270 ± 0.00282 | 0.08177 ± 0.00092 | 0.16629 ± 0.00190 |

## Public common points; target normal FIT and SELECT — VUS-ROC

|                             | PSM               | SWaT              | SMD               |
|:----------------------------|:------------------|:------------------|:------------------|
| Fresh target training       | 0.59354 ± 0.00199 | 0.25561 ± 0.01086 | 0.78273 ± 0.00304 |
| Source then target training | 0.57649 ± 0.00695 | 0.24965 ± 0.00830 | 0.77944 ± 0.00297 |

## Mechanism ablation; same normal-source budget — AP

|                                          | PSM               | SWaT              | SMD               |
|:-----------------------------------------|:------------------|:------------------|:------------------|
| Original mean, capped precision, NLL max | 0.35058 ± 0.00667 | 0.07946 ± 0.00013 | 0.13546 ± 0.00296 |
| Precision alone                          | 0.35418 ± 0.00348 | 0.07890 ± 0.00055 | 0.12976 ± 0.00150 |
| Readout alone                            | 0.31208 ± 0.00368 | 0.10240 ± 0.02534 | 0.10909 ± 0.00236 |
| Precision + readout                      | 0.30603 ± 0.00258 | 0.09209 ± 0.01548 | 0.10092 ± 0.00237 |
| Aligned mean alone                       | 0.35033 ± 0.00601 | 0.07959 ± 0.00014 | 0.13223 ± 0.00149 |
| Aligned mean + readout                   | 0.31201 ± 0.00186 | 0.08715 ± 0.00811 | 0.11008 ± 0.00241 |
| Aligned mean + precision                 | 0.35370 ± 0.00400 | 0.07876 ± 0.00052 | 0.12633 ± 0.00370 |
| Complete revision                        | 0.30706 ± 0.00108 | 0.11132 ± 0.02426 | 0.10008 ± 0.00103 |

## Mechanism ablation; same normal-source budget — ROC-AUC

|                                          | PSM               | SWaT              | SMD               |
|:-----------------------------------------|:------------------|:------------------|:------------------|
| Original mean, capped precision, NLL max | 0.60199 ± 0.00624 | 0.22720 ± 0.00033 | 0.76672 ± 0.00923 |
| Precision alone                          | 0.60576 ± 0.00174 | 0.22640 ± 0.00196 | 0.77100 ± 0.00820 |
| Readout alone                            | 0.54309 ± 0.00769 | 0.41149 ± 0.13904 | 0.69309 ± 0.00048 |
| Precision + readout                      | 0.53098 ± 0.00275 | 0.35823 ± 0.12598 | 0.67517 ± 0.00469 |
| Aligned mean alone                       | 0.60052 ± 0.00538 | 0.22660 ± 0.00077 | 0.76461 ± 0.00588 |
| Aligned mean + readout                   | 0.54152 ± 0.00313 | 0.31819 ± 0.07817 | 0.69806 ± 0.00530 |
| Aligned mean + precision                 | 0.60457 ± 0.00226 | 0.22572 ± 0.00216 | 0.77016 ± 0.00827 |
| Complete revision                        | 0.53285 ± 0.00053 | 0.46979 ± 0.14675 | 0.67972 ± 0.00393 |

## Mechanism ablation; same normal-source budget — VUS-PR

|                                          | PSM               | SWaT              | SMD               |
|:-----------------------------------------|:------------------|:------------------|:------------------|
| Original mean, capped precision, NLL max | 0.40030 ± 0.00860 | 0.08409 ± 0.00024 | 0.17289 ± 0.00420 |
| Precision alone                          | 0.40523 ± 0.00386 | 0.08361 ± 0.00062 | 0.16648 ± 0.00171 |
| Readout alone                            | 0.35122 ± 0.00349 | 0.10595 ± 0.02577 | 0.14294 ± 0.00182 |
| Precision + readout                      | 0.34399 ± 0.00326 | 0.09535 ± 0.01537 | 0.13257 ± 0.00352 |
| Aligned mean alone                       | 0.40039 ± 0.00780 | 0.08419 ± 0.00024 | 0.17282 ± 0.00220 |
| Aligned mean + readout                   | 0.35219 ± 0.00147 | 0.09069 ± 0.00796 | 0.14514 ± 0.00166 |
| Aligned mean + precision                 | 0.40532 ± 0.00445 | 0.08349 ± 0.00062 | 0.16620 ± 0.00399 |
| Complete revision                        | 0.34607 ± 0.00256 | 0.11482 ± 0.02467 | 0.13287 ± 0.00250 |

## Mechanism ablation; same normal-source budget — VUS-ROC

|                                          | PSM               | SWaT              | SMD               |
|:-----------------------------------------|:------------------|:------------------|:------------------|
| Original mean, capped precision, NLL max | 0.65221 ± 0.00639 | 0.24402 ± 0.00046 | 0.83313 ± 0.00758 |
| Precision alone                          | 0.65650 ± 0.00177 | 0.24311 ± 0.00204 | 0.83558 ± 0.00604 |
| Readout alone                            | 0.59266 ± 0.00639 | 0.42345 ± 0.13760 | 0.78434 ± 0.00071 |
| Precision + readout                      | 0.58041 ± 0.00364 | 0.36985 ± 0.12418 | 0.76866 ± 0.00226 |
| Aligned mean alone                       | 0.65123 ± 0.00558 | 0.24345 ± 0.00086 | 0.83202 ± 0.00476 |
| Aligned mean + readout                   | 0.59178 ± 0.00257 | 0.33130 ± 0.07732 | 0.78844 ± 0.00329 |
| Aligned mean + precision                 | 0.65548 ± 0.00212 | 0.24238 ± 0.00223 | 0.83567 ± 0.00645 |
| Complete revision                        | 0.58255 ± 0.00253 | 0.48052 ± 0.14554 | 0.77275 ± 0.00157 |

## Full isolated QUERY (SMD 28) — AP

|          | PSM               | SWaT              | SMD               |
|:---------|:------------------|:------------------|:------------------|
| Source Z | 0.30398 ± 0.00417 | 0.12886 ± 0.03172 | 0.12449 ± 0.00032 |
| Mixed U  | 0.29801 ± 0.00577 | 0.17526 ± 0.04226 | 0.11193 ± 0.00048 |

## Full isolated QUERY (SMD 28) — ROC-AUC

|          | PSM               | SWaT              | SMD               |
|:---------|:------------------|:------------------|:------------------|
| Source Z | 0.54779 ± 0.00400 | 0.46406 ± 0.16990 | 0.69757 ± 0.00406 |
| Mixed U  | 0.53747 ± 0.00913 | 0.61440 ± 0.10355 | 0.64843 ± 0.00963 |

## Full isolated QUERY (SMD 28) — VUS-PR

|          | PSM               | SWaT              | SMD               |
|:---------|:------------------|:------------------|:------------------|
| Source Z | 0.34122 ± 0.00270 | 0.13185 ± 0.03217 | 0.15702 ± 0.00178 |
| Mixed U  | 0.33076 ± 0.00346 | 0.17889 ± 0.04309 | 0.14063 ± 0.00081 |

## Full isolated QUERY (SMD 28) — VUS-ROC

|          | PSM               | SWaT              | SMD               |
|:---------|:------------------|:------------------|:------------------|
| Source Z | 0.59426 ± 0.00256 | 0.47217 ± 0.16893 | 0.78780 ± 0.00254 |
| Mixed U  | 0.57936 ± 0.00641 | 0.62093 ± 0.10322 | 0.74738 ± 0.00723 |

## Support-eligible QUERY (SMD 10) — AP

|                            | PSM               | SWaT              | SMD               |
|:---------------------------|:------------------|:------------------|:------------------|
| Z                          | 0.30398 ± 0.00417 | 0.12886 ± 0.03172 | 0.13018 ± 0.00190 |
| U                          | 0.29801 ± 0.00577 | 0.17526 ± 0.04226 | 0.11965 ± 0.00117 |
| F                          | 0.30342 ± 0.00486 | 0.09554 ± 0.01834 | 0.13872 ± 0.00353 |
| Normal support alone       | 0.29824 ± 0.00521 | 0.08455 ± 0.00092 | 0.13466 ± 0.00197 |
| Fresh-network F, seed 2025 | 0.30018           | 0.08453           | 0.15610           |

## Support-eligible QUERY (SMD 10) — ROC-AUC

|                            | PSM               | SWaT              | SMD               |
|:---------------------------|:------------------|:------------------|:------------------|
| Z                          | 0.54779 ± 0.00400 | 0.46406 ± 0.16990 | 0.72027 ± 0.00247 |
| U                          | 0.53747 ± 0.00913 | 0.61440 ± 0.10355 | 0.67789 ± 0.00456 |
| F                          | 0.54686 ± 0.00499 | 0.26681 ± 0.15013 | 0.75544 ± 0.01468 |
| Normal support alone       | 0.53784 ± 0.00791 | 0.17608 ± 0.00803 | 0.73570 ± 0.00362 |
| Fresh-network F, seed 2025 | 0.53529           | 0.17171           | 0.75583           |

## Support-eligible QUERY (SMD 10) — VUS-PR

|                            | PSM               | SWaT              | SMD               |
|:---------------------------|:------------------|:------------------|:------------------|
| Z                          | 0.34122 ± 0.00270 | 0.13185 ± 0.03217 | 0.17284 ± 0.00415 |
| U                          | 0.33076 ± 0.00346 | 0.17889 ± 0.04309 | 0.15899 ± 0.00307 |
| F                          | 0.33885 ± 0.00376 | 0.09861 ± 0.01805 | 0.18405 ± 0.00556 |
| Normal support alone       | 0.33095 ± 0.00254 | 0.08777 ± 0.00091 | 0.17910 ± 0.00376 |
| Fresh-network F, seed 2025 | 0.34230           | 0.08809           | 0.20869           |

## Support-eligible QUERY (SMD 10) — VUS-ROC

|                            | PSM               | SWaT              | SMD               |
|:---------------------------|:------------------|:------------------|:------------------|
| Z                          | 0.59426 ± 0.00256 | 0.47217 ± 0.16893 | 0.81629 ± 0.00376 |
| U                          | 0.57936 ± 0.00641 | 0.62093 ± 0.10322 | 0.78492 ± 0.00462 |
| F                          | 0.59114 ± 0.00324 | 0.27553 ± 0.14570 | 0.83911 ± 0.01207 |
| Normal support alone       | 0.57959 ± 0.00496 | 0.18737 ± 0.00778 | 0.82492 ± 0.00136 |
| Fresh-network F, seed 2025 | 0.58603           | 0.18407           | 0.83867           |
