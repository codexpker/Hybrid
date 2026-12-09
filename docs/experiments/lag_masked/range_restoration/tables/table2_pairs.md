Absolute metrics use [0,1]. New and strict paired results use only network seed2025; no training-seed SD is invented. SMD averages all28 device metrics equally. Device dispersion is not seed dispersion. QUERY labels are post-seal explanation only.

| task   | left             | right            | contrast                                 |        AP |   ROC-AUC |    VUS-PR |   VUS-ROC |
|:-------|:-----------------|:-----------------|:-----------------------------------------|----------:|----------:|----------:|----------:|
| PSM    | A/U              | A/Z              | U minus Z                                |  0.021389 |  0.029997 |  0.023681 |  0.031381 |
| PSM    | A/U              | A/S              | U minus S                                |  0.014745 |  0.025534 |  0.016053 |  0.026695 |
| PSM    | A/F              | A/normal_support | F minus normal_support                   |  0.108024 |  0.075033 |  0.112430 |  0.072610 |
| PSM    | B/U              | B/Z              | U minus Z                                | -0.007111 |  0.005559 | -0.002686 |  0.006760 |
| PSM    | B/U              | B/S              | U minus S                                | -0.010910 | -0.001209 | -0.003750 |  0.001142 |
| PSM    | B/F              | B/normal_support | F minus normal_support                   |  0.052731 |  0.035384 |  0.051195 |  0.033554 |
| PSM    | C/U              | C/Z              | U minus Z                                |  0.005250 |  0.012682 |  0.010070 |  0.013154 |
| PSM    | C/U              | C/S              | U minus S                                | -0.006314 |  0.002781 | -0.000310 |  0.004593 |
| PSM    | C/F              | C/normal_support | F minus normal_support                   |  0.032209 |  0.025155 |  0.028206 |  0.021553 |
| PSM    | C/F              | C/scratch_F      | Source initialization                    |  0.068074 |  0.057047 |  0.106028 |  0.088789 |
| PSM    | C/Z              | B/Z              | Architecture at same training permission | -0.005294 |  0.000499 | -0.007283 |  0.000132 |
| PSM    | C/Z              | A/Z              | Architecture at same training permission |  0.056354 |  0.048867 |  0.064937 |  0.050244 |
| PSM    | C/S              | B/S              | Architecture at same training permission |  0.002471 |  0.003633 |  0.002033 |  0.003074 |
| PSM    | C/S              | A/S              | Architecture at same training permission |  0.061273 |  0.054306 |  0.067689 |  0.054118 |
| PSM    | C/U              | B/U              | Architecture at same training permission |  0.007068 |  0.007622 |  0.005473 |  0.006526 |
| PSM    | C/U              | A/U              | Architecture at same training permission |  0.040215 |  0.031552 |  0.051326 |  0.032017 |
| PSM    | C/F              | B/F              | Architecture at same training permission | -0.011897 | -0.006651 | -0.016189 | -0.008962 |
| PSM    | C/F              | A/F              | Architecture at same training permission | -0.052224 | -0.028839 | -0.056487 | -0.029638 |
| PSM    | C/normal_support | B/normal_support | Architecture at same training permission |  0.008624 |  0.003578 |  0.006801 |  0.003039 |
| PSM    | C/normal_support | A/normal_support | Architecture at same training permission |  0.023591 |  0.021039 |  0.027737 |  0.021419 |
| SWaT   | A/U              | A/Z              | U minus Z                                | -0.002565 | -0.002080 |  0.008434 |  0.005864 |
| SWaT   | A/U              | A/S              | U minus S                                | -0.002107 | -0.000536 |  0.015120 |  0.018931 |
| SWaT   | A/N              | A/Z              | N minus Z                                | -0.001794 | -0.002420 |  0.007077 |  0.003508 |
| SWaT   | A/N              | A/S              | N minus S                                | -0.001337 | -0.000877 |  0.013763 |  0.016575 |
| SWaT   | A/N              | A/U              | N minus U                                |  0.000770 | -0.000341 | -0.001357 | -0.002356 |
| SWaT   | A/F              | A/normal_support | F minus normal_support                   | -0.003370 | -0.007704 | -0.091885 | -0.049082 |
| SWaT   | B/U              | B/Z              | U minus Z                                | -0.002947 |  0.003831 |  0.114130 |  0.072162 |
| SWaT   | B/U              | B/S              | U minus S                                | -0.002882 |  0.006341 |  0.110254 |  0.073018 |
| SWaT   | B/N              | B/Z              | N minus Z                                | -0.016771 | -0.004787 |  0.057982 |  0.031516 |
| SWaT   | B/N              | B/S              | N minus S                                | -0.016706 | -0.002278 |  0.054106 |  0.032371 |
| SWaT   | B/N              | B/U              | N minus U                                | -0.013824 | -0.008619 | -0.056148 | -0.040647 |
| SWaT   | B/F              | B/normal_support | F minus normal_support                   | -0.026763 | -0.027617 | -0.082107 | -0.080830 |
| SWaT   | C/U              | C/Z              | U minus Z                                | -0.000885 | -0.005988 | -0.003171 | -0.001779 |
| SWaT   | C/U              | C/S              | U minus S                                |  0.001664 | -0.003461 | -0.003279 | -0.000921 |
| SWaT   | C/N              | C/Z              | N minus Z                                | -0.007636 | -0.005777 | -0.006423 | -0.002423 |
| SWaT   | C/N              | C/S              | N minus S                                | -0.005087 | -0.003251 | -0.006531 | -0.001566 |
| SWaT   | C/N              | C/U              | N minus U                                | -0.006751 |  0.000211 | -0.003252 | -0.000645 |
| SWaT   | C/F              | C/normal_support | F minus normal_support                   | -0.014613 | -0.008977 | -0.059477 | -0.030997 |
| SWaT   | C/F              | C/scratch_F      | Source initialization                    | -0.042358 | -0.034731 | -0.046855 | -0.052749 |
| SWaT   | C/Z              | B/Z              | Architecture at same training permission |  0.007540 | -0.009045 |  0.066893 |  0.018293 |
| SWaT   | C/Z              | A/Z              | Architecture at same training permission |  0.002811 |  0.003840 | -0.004921 | -0.024437 |
| SWaT   | C/S              | B/S              | Architecture at same training permission |  0.005056 | -0.009062 |  0.063126 |  0.018291 |
| SWaT   | C/S              | A/S              | Architecture at same training permission |  0.000720 |  0.002857 |  0.001873 | -0.012228 |
| SWaT   | C/U              | B/U              | Architecture at same training permission |  0.009602 | -0.018864 | -0.050408 | -0.055648 |
| SWaT   | C/U              | A/U              | Architecture at same training permission |  0.004491 | -0.000068 | -0.016526 | -0.032079 |
| SWaT   | C/N              | B/N              | Architecture at same training permission |  0.016675 | -0.010034 |  0.002488 | -0.015647 |
| SWaT   | C/N              | A/N              | Architecture at same training permission | -0.003031 |  0.000483 | -0.018421 | -0.030368 |
| SWaT   | C/F              | B/F              | Architecture at same training permission |  0.025713 |  0.011842 |  0.099505 |  0.079031 |
| SWaT   | C/F              | A/F              | Architecture at same training permission | -0.007323 |  0.006145 |  0.030839 |  0.017650 |
| SWaT   | C/normal_support | B/normal_support | Architecture at same training permission |  0.013562 | -0.006798 |  0.076876 |  0.029198 |
| SWaT   | C/normal_support | A/normal_support | Architecture at same training permission |  0.003920 |  0.007417 | -0.001569 | -0.000435 |
