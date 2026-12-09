Target learning uses network seed2025. The SMD28 and eligible SMD10 rows use distinct matched cohorts. Metrics use [0,1]. QUERY labels are opened after sealing.

| cohort   | arm   | mode           | training                                                             |       AP |   ROC-AUC |   VUS-PR |   VUS-ROC |   devices |   seed |
|:---------|:------|:---------------|:---------------------------------------------------------------------|---------:|----------:|---------:|----------:|----------:|-------:|
| PSM      | A     | F              | Fixed event and normal support plus normal source replay             | 0.572026 |  0.746525 | 0.616767 |  0.784574 |         1 |   2025 |
| PSM      | A     | S              | Source-only continuation                                             | 0.439721 |  0.646310 | 0.480707 |  0.687442 |         1 |   2025 |
| PSM      | A     | U              | Mixed U-FIT plus normal source replay                                | 0.454465 |  0.671845 | 0.496760 |  0.714137 |         1 |   2025 |
| PSM      | A     | Z              | Normal TEP+HAI source; existing target preprocessing                 | 0.433076 |  0.641847 | 0.473079 |  0.682757 |         1 |   2025 |
| PSM      | A     | normal_support | Normal support plus normal source replay                             | 0.464002 |  0.671492 | 0.504336 |  0.711964 |         1 |   2025 |
| PSM      | B     | F              | Fixed event and normal support plus normal source replay             | 0.531699 |  0.724337 | 0.576468 |  0.763899 |         1 |   2025 |
| PSM      | B     | S              | Source-only continuation                                             | 0.498523 |  0.696983 | 0.546362 |  0.738486 |         1 |   2025 |
| PSM      | B     | U              | Mixed U-FIT plus normal source replay                                | 0.487613 |  0.695775 | 0.542613 |  0.739628 |         1 |   2025 |
| PSM      | B     | Z              | Normal TEP+HAI source; existing target preprocessing                 | 0.494724 |  0.690216 | 0.545299 |  0.732868 |         1 |   2025 |
| PSM      | B     | normal_support | Normal support plus normal source replay                             | 0.478969 |  0.688953 | 0.525273 |  0.730345 |         1 |   2025 |
| PSM      | C     | F              | Fixed event and normal support plus normal source replay             | 0.519802 |  0.717686 | 0.560279 |  0.754936 |         1 |   2025 |
| PSM      | C     | S              | Source-only continuation                                             | 0.500994 |  0.700616 | 0.548396 |  0.741561 |         1 |   2025 |
| PSM      | C     | U              | Mixed U-FIT plus normal source replay                                | 0.494680 |  0.703396 | 0.548086 |  0.746154 |         1 |   2025 |
| PSM      | C     | Z              | Normal TEP+HAI source; existing target preprocessing                 | 0.489430 |  0.690714 | 0.538016 |  0.733000 |         1 |   2025 |
| PSM      | C     | normal_support | Normal support plus normal source replay                             | 0.487593 |  0.692531 | 0.532073 |  0.733383 |         1 |   2025 |
| PSM      | C     | scratch_F      | Random network, fixed event and normal support, normal source replay | 0.451728 |  0.660639 | 0.454252 |  0.666147 |         1 |   2025 |
| SMD10    | A     | F              | Fixed event and normal support plus normal source replay             | 0.535337 |  0.842165 | 0.498811 |  0.884717 |        10 |   2025 |
| SMD10    | A     | S              | Source-only continuation                                             | 0.537930 |  0.832914 | 0.527070 |  0.890984 |        10 |   2025 |
| SMD10    | A     | U              | Mixed U-FIT plus normal source replay                                | 0.543555 |  0.832130 | 0.539745 |  0.894505 |        10 |   2025 |
| SMD10    | A     | Z              | Normal TEP+HAI source; existing target preprocessing                 | 0.538257 |  0.834611 | 0.526767 |  0.892214 |        10 |   2025 |
| SMD10    | A     | normal_support | Normal support plus normal source replay                             | 0.536415 |  0.836272 | 0.524242 |  0.891975 |        10 |   2025 |
| SMD10    | C     | F              | Fixed event and normal support plus normal source replay             | 0.584506 |  0.854535 | 0.585534 |  0.902774 |        10 |   2025 |
| SMD10    | C     | S              | Source-only continuation                                             | 0.557231 |  0.833738 | 0.565979 |  0.897469 |        10 |   2025 |
| SMD10    | C     | U              | Mixed U-FIT plus normal source replay                                | 0.578252 |  0.848526 | 0.591165 |  0.907597 |        10 |   2025 |
| SMD10    | C     | Z              | Normal TEP+HAI source; existing target preprocessing                 | 0.558802 |  0.834878 | 0.567964 |  0.898816 |        10 |   2025 |
| SMD10    | C     | normal_support | Normal support plus normal source replay                             | 0.558328 |  0.843482 | 0.567771 |  0.902084 |        10 |   2025 |
| SMD10    | C     | scratch_F      | Random network, fixed event and normal support, normal source replay | 0.526048 |  0.837366 | 0.497112 |  0.879010 |        10 |   2025 |
| SMD28    | A     | S              | Source-only continuation                                             | 0.497743 |  0.841299 | 0.526642 |  0.898525 |        28 |   2025 |
| SMD28    | A     | U              | Mixed U-FIT plus normal source replay                                | 0.508494 |  0.851837 | 0.542466 |  0.906999 |        28 |   2025 |
| SMD28    | A     | Z              | Normal TEP+HAI source; existing target preprocessing                 | 0.497474 |  0.842224 | 0.526289 |  0.899447 |        28 |   2025 |
| SMD28    | C     | S              | Source-only continuation                                             | 0.511264 |  0.852280 | 0.544338 |  0.907692 |        28 |   2025 |
| SMD28    | C     | U              | Mixed U-FIT plus normal source replay                                | 0.528672 |  0.869168 | 0.567425 |  0.919756 |        28 |   2025 |
| SMD28    | C     | Z              | Normal TEP+HAI source; existing target preprocessing                 | 0.511601 |  0.851560 | 0.544228 |  0.906766 |        28 |   2025 |
| SWaT     | A     | F              | Fixed event and normal support plus normal source replay             | 0.781505 |  0.834733 | 0.544350 |  0.697810 |         1 |   2025 |
| SWaT     | A     | N              | Known normal FIT plus normal source replay                           | 0.783603 |  0.847486 | 0.655799 |  0.789733 |         1 |   2025 |
| SWaT     | A     | S              | Source-only continuation                                             | 0.784940 |  0.848363 | 0.642036 |  0.773158 |         1 |   2025 |
| SWaT     | A     | U              | Mixed U-FIT plus normal source replay                                | 0.782833 |  0.847827 | 0.657156 |  0.792089 |         1 |   2025 |
| SWaT     | A     | Z              | Normal TEP+HAI source; existing target preprocessing                 | 0.785397 |  0.849907 | 0.648722 |  0.786225 |         1 |   2025 |
| SWaT     | A     | normal_support | Normal support plus normal source replay                             | 0.784875 |  0.842437 | 0.636235 |  0.746893 |         1 |   2025 |
| SWaT     | B     | F              | Fixed event and normal support plus normal source replay             | 0.748470 |  0.829035 | 0.475684 |  0.636430 |         1 |   2025 |
| SWaT     | B     | N              | Known normal FIT plus normal source replay                           | 0.763897 |  0.858003 | 0.634890 |  0.775012 |         1 |   2025 |
| SWaT     | B     | S              | Source-only continuation                                             | 0.780603 |  0.860281 | 0.580784 |  0.742640 |         1 |   2025 |
| SWaT     | B     | U              | Mixed U-FIT plus normal source replay                                | 0.777722 |  0.866622 | 0.691038 |  0.815658 |         1 |   2025 |
| SWaT     | B     | Z              | Normal TEP+HAI source; existing target preprocessing                 | 0.780669 |  0.862791 | 0.576908 |  0.743496 |         1 |   2025 |
| SWaT     | B     | normal_support | Normal support plus normal source replay                             | 0.775233 |  0.856653 | 0.557790 |  0.717260 |         1 |   2025 |
| SWaT     | C     | F              | Fixed event and normal support plus normal source replay             | 0.774182 |  0.840877 | 0.575188 |  0.715460 |         1 |   2025 |
| SWaT     | C     | N              | Known normal FIT plus normal source replay                           | 0.780573 |  0.847969 | 0.637378 |  0.759365 |         1 |   2025 |
| SWaT     | C     | S              | Source-only continuation                                             | 0.785660 |  0.851220 | 0.643909 |  0.760931 |         1 |   2025 |
| SWaT     | C     | U              | Mixed U-FIT plus normal source replay                                | 0.787323 |  0.847759 | 0.640630 |  0.760010 |         1 |   2025 |
| SWaT     | C     | Z              | Normal TEP+HAI source; existing target preprocessing                 | 0.788208 |  0.853746 | 0.643801 |  0.761788 |         1 |   2025 |
| SWaT     | C     | normal_support | Normal support plus normal source replay                             | 0.788795 |  0.849854 | 0.634666 |  0.746457 |         1 |   2025 |
| SWaT     | C     | scratch_F      | Random network, fixed event and normal support, normal source replay | 0.816541 |  0.875608 | 0.622044 |  0.768209 |         1 |   2025 |
