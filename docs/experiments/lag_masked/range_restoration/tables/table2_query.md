Absolute metrics use [0,1]. New and strict paired results use only network seed2025; no training-seed SD is invented. SMD averages all28 device metrics equally. Device dispersion is not seed dispersion. QUERY labels are post-seal explanation only.

| task   | arm   | mode           | training                                                             |   start |   stop |   positives |       AP |   ROC-AUC |   VUS-PR |   VUS-ROC |
|:-------|:------|:---------------|:---------------------------------------------------------------------|--------:|-------:|------------:|---------:|----------:|---------:|----------:|
| PSM    | A     | Z              | Normal TEP+HAI source; existing target preprocessing                 |   23115 |  87744 |       17320 | 0.433076 |  0.641847 | 0.473079 |  0.682757 |
| PSM    | B     | Z              | Normal TEP+HAI source; existing target preprocessing                 |   23115 |  87744 |       17320 | 0.494724 |  0.690216 | 0.545299 |  0.732868 |
| PSM    | C     | Z              | Normal TEP+HAI source; existing target preprocessing                 |   23115 |  87744 |       17320 | 0.489430 |  0.690714 | 0.538016 |  0.733000 |
| SWaT   | A     | Z              | Normal TEP+HAI source; existing target preprocessing                 |  608634 | 944856 |       47777 | 0.785397 |  0.849907 | 0.648722 |  0.786225 |
| SWaT   | B     | Z              | Normal TEP+HAI source; existing target preprocessing                 |  608634 | 944856 |       47777 | 0.780669 |  0.862791 | 0.576908 |  0.743496 |
| SWaT   | C     | Z              | Normal TEP+HAI source; existing target preprocessing                 |  608634 | 944856 |       47777 | 0.788208 |  0.853746 | 0.643801 |  0.761788 |
| PSM    | A     | S              | Source-only continuation                                             |   23115 |  87744 |       17320 | 0.439721 |  0.646310 | 0.480707 |  0.687442 |
| SWaT   | A     | S              | Source-only continuation                                             |  608634 | 944856 |       47777 | 0.784940 |  0.848363 | 0.642036 |  0.773158 |
| SWaT   | A     | N              | Known normal FIT plus normal source replay                           |  608634 | 944856 |       47777 | 0.783603 |  0.847486 | 0.655799 |  0.789733 |
| PSM    | A     | U              | Mixed U-FIT plus normal source replay                                |   23115 |  87744 |       17320 | 0.454465 |  0.671845 | 0.496760 |  0.714137 |
| PSM    | A     | F              | Fixed event and normal support plus normal source replay             |   23115 |  87744 |       17320 | 0.572026 |  0.746525 | 0.616767 |  0.784574 |
| PSM    | A     | normal_support | Normal support plus normal source replay                             |   23115 |  87744 |       17320 | 0.464002 |  0.671492 | 0.504336 |  0.711964 |
| SWaT   | A     | U              | Mixed U-FIT plus normal source replay                                |  608634 | 944856 |       47777 | 0.782833 |  0.847827 | 0.657156 |  0.792089 |
| SWaT   | A     | F              | Fixed event and normal support plus normal source replay             |  608634 | 944856 |       47777 | 0.781505 |  0.834733 | 0.544350 |  0.697810 |
| SWaT   | A     | normal_support | Normal support plus normal source replay                             |  608634 | 944856 |       47777 | 0.784875 |  0.842437 | 0.636235 |  0.746893 |
| PSM    | B     | S              | Source-only continuation                                             |   23115 |  87744 |       17320 | 0.498523 |  0.696983 | 0.546362 |  0.738486 |
| SWaT   | B     | S              | Source-only continuation                                             |  608634 | 944856 |       47777 | 0.780603 |  0.860281 | 0.580784 |  0.742640 |
| SWaT   | B     | N              | Known normal FIT plus normal source replay                           |  608634 | 944856 |       47777 | 0.763897 |  0.858003 | 0.634890 |  0.775012 |
| PSM    | B     | U              | Mixed U-FIT plus normal source replay                                |   23115 |  87744 |       17320 | 0.487613 |  0.695775 | 0.542613 |  0.739628 |
| PSM    | B     | F              | Fixed event and normal support plus normal source replay             |   23115 |  87744 |       17320 | 0.531699 |  0.724337 | 0.576468 |  0.763899 |
| PSM    | B     | normal_support | Normal support plus normal source replay                             |   23115 |  87744 |       17320 | 0.478969 |  0.688953 | 0.525273 |  0.730345 |
| SWaT   | B     | U              | Mixed U-FIT plus normal source replay                                |  608634 | 944856 |       47777 | 0.777722 |  0.866622 | 0.691038 |  0.815658 |
| SWaT   | B     | F              | Fixed event and normal support plus normal source replay             |  608634 | 944856 |       47777 | 0.748470 |  0.829035 | 0.475684 |  0.636430 |
| SWaT   | B     | normal_support | Normal support plus normal source replay                             |  608634 | 944856 |       47777 | 0.775233 |  0.856653 | 0.557790 |  0.717260 |
| PSM    | C     | S              | Source-only continuation                                             |   23115 |  87744 |       17320 | 0.500994 |  0.700616 | 0.548396 |  0.741561 |
| SWaT   | C     | S              | Source-only continuation                                             |  608634 | 944856 |       47777 | 0.785660 |  0.851220 | 0.643909 |  0.760931 |
| SWaT   | C     | N              | Known normal FIT plus normal source replay                           |  608634 | 944856 |       47777 | 0.780573 |  0.847969 | 0.637378 |  0.759365 |
| PSM    | C     | U              | Mixed U-FIT plus normal source replay                                |   23115 |  87744 |       17320 | 0.494680 |  0.703396 | 0.548086 |  0.746154 |
| PSM    | C     | F              | Fixed event and normal support plus normal source replay             |   23115 |  87744 |       17320 | 0.519802 |  0.717686 | 0.560279 |  0.754936 |
| PSM    | C     | normal_support | Normal support plus normal source replay                             |   23115 |  87744 |       17320 | 0.487593 |  0.692531 | 0.532073 |  0.733383 |
| SWaT   | C     | U              | Mixed U-FIT plus normal source replay                                |  608634 | 944856 |       47777 | 0.787323 |  0.847759 | 0.640630 |  0.760010 |
| SWaT   | C     | F              | Fixed event and normal support plus normal source replay             |  608634 | 944856 |       47777 | 0.774182 |  0.840877 | 0.575188 |  0.715460 |
| SWaT   | C     | normal_support | Normal support plus normal source replay                             |  608634 | 944856 |       47777 | 0.788795 |  0.849854 | 0.634666 |  0.746457 |
| PSM    | C     | scratch_F      | Random network, fixed event and normal support, normal source replay |   23115 |  87744 |       17320 | 0.451728 |  0.660639 | 0.454252 |  0.666147 |
| SWaT   | C     | scratch_F      | Random network, fixed event and normal support, normal source replay |  608634 | 944856 |       47777 | 0.816541 |  0.875608 | 0.622044 |  0.768209 |
