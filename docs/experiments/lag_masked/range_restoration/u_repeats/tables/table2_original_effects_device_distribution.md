Differences are averaged within device over the three matched seeds before summarizing across devices.

| domain   | contrast                                                       | metric   |   devices |      mean |    median |   wins |   ties |   losses |   max_positive_share |
|:---------|:---------------------------------------------------------------|:---------|----------:|----------:|----------:|-------:|-------:|---------:|---------------------:|
| PSM      | C-U minus A-U                                                  | AP       |         1 |  0.035608 |  0.035608 |      1 |      0 |        0 |             1.000000 |
| PSM      | C-U minus A-U                                                  | ROC_AUC  |         1 |  0.025353 |  0.025353 |      1 |      0 |        0 |             1.000000 |
| PSM      | C-U minus A-U                                                  | VUS_PR   |         1 |  0.044111 |  0.044111 |      1 |      0 |        0 |             1.000000 |
| PSM      | C-U minus A-U                                                  | VUS_ROC  |         1 |  0.025874 |  0.025874 |      1 |      0 |        0 |             1.000000 |
| PSM      | C-U minus C-S                                                  | AP       |         1 | -0.013631 | -0.013631 |      0 |      0 |        1 |           nan        |
| PSM      | C-U minus C-S                                                  | ROC_AUC  |         1 | -0.004299 | -0.004299 |      0 |      0 |        1 |           nan        |
| PSM      | C-U minus C-S                                                  | VUS_PR   |         1 | -0.006918 | -0.006918 |      0 |      0 |        1 |           nan        |
| PSM      | C-U minus C-S                                                  | VUS_ROC  |         1 | -0.001205 | -0.001205 |      0 |      0 |        1 |           nan        |
| PSM      | C-U minus C-Z                                                  | AP       |         1 | -0.006729 | -0.006729 |      0 |      0 |        1 |           nan        |
| PSM      | C-U minus C-Z                                                  | ROC_AUC  |         1 |  0.002171 |  0.002171 |      1 |      0 |        0 |             1.000000 |
| PSM      | C-U minus C-Z                                                  | VUS_PR   |         1 | -0.000857 | -0.000857 |      0 |      0 |        1 |           nan        |
| PSM      | C-U minus C-Z                                                  | VUS_ROC  |         1 |  0.004582 |  0.004582 |      1 |      0 |        0 |             1.000000 |
| PSM      | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | AP       |         1 | -0.033919 | -0.033919 |      0 |      0 |        1 |           nan        |
| PSM      | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | ROC_AUC  |         1 | -0.030059 | -0.030059 |      0 |      0 |        1 |           nan        |
| PSM      | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | VUS_PR   |         1 | -0.028365 | -0.028365 |      0 |      0 |        1 |           nan        |
| PSM      | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | VUS_ROC  |         1 | -0.028421 | -0.028421 |      0 |      0 |        1 |           nan        |
| SMD      | C-U minus A-U                                                  | AP       |        28 |  0.017613 |  0.011958 |     18 |      0 |       10 |             0.282918 |
| SMD      | C-U minus A-U                                                  | ROC_AUC  |        28 |  0.015222 |  0.007722 |     21 |      0 |        7 |             0.198366 |
| SMD      | C-U minus A-U                                                  | VUS_PR   |        28 |  0.023651 |  0.017608 |     21 |      0 |        7 |             0.232301 |
| SMD      | C-U minus A-U                                                  | VUS_ROC  |        28 |  0.010355 |  0.005178 |     24 |      0 |        4 |             0.173894 |
| SMD      | C-U minus C-S                                                  | AP       |        28 |  0.013922 |  0.008129 |     18 |      0 |       10 |             0.127338 |
| SMD      | C-U minus C-S                                                  | ROC_AUC  |        28 |  0.015358 |  0.008966 |     20 |      0 |        8 |             0.194994 |
| SMD      | C-U minus C-S                                                  | VUS_PR   |        28 |  0.020047 |  0.015687 |     20 |      0 |        8 |             0.184732 |
| SMD      | C-U minus C-S                                                  | VUS_ROC  |        28 |  0.009476 |  0.003074 |     19 |      0 |        9 |             0.146111 |
| SMD      | C-U minus C-Z                                                  | AP       |        28 |  0.012323 |  0.008213 |     18 |      0 |       10 |             0.143641 |
| SMD      | C-U minus C-Z                                                  | ROC_AUC  |        28 |  0.016931 |  0.007792 |     20 |      0 |        8 |             0.269613 |
| SMD      | C-U minus C-Z                                                  | VUS_PR   |        28 |  0.017825 |  0.014246 |     19 |      0 |        9 |             0.167846 |
| SMD      | C-U minus C-Z                                                  | VUS_ROC  |        28 |  0.010387 |  0.002216 |     19 |      0 |        9 |             0.215361 |
| SMD      | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | AP       |        28 |  0.003439 |  0.003920 |     15 |      0 |       13 |             0.185260 |
| SMD      | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | ROC_AUC  |        28 |  0.005605 |  0.000089 |     15 |      0 |       13 |             0.396181 |
| SMD      | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | VUS_PR   |        28 |  0.006327 |  0.004802 |     16 |      0 |       12 |             0.208690 |
| SMD      | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | VUS_ROC  |        28 |  0.002154 | -0.000140 |     13 |      0 |       15 |             0.317741 |
| SWaT     | C-U minus A-U                                                  | AP       |         1 |  0.002406 |  0.002406 |      1 |      0 |        0 |             1.000000 |
| SWaT     | C-U minus A-U                                                  | ROC_AUC  |         1 |  0.001298 |  0.001298 |      1 |      0 |        0 |             1.000000 |
| SWaT     | C-U minus A-U                                                  | VUS_PR   |         1 | -0.013612 | -0.013612 |      0 |      0 |        1 |           nan        |
| SWaT     | C-U minus A-U                                                  | VUS_ROC  |         1 | -0.020098 | -0.020098 |      0 |      0 |        1 |           nan        |
| SWaT     | C-U minus C-S                                                  | AP       |         1 |  0.000264 |  0.000264 |      1 |      0 |        0 |             1.000000 |
| SWaT     | C-U minus C-S                                                  | ROC_AUC  |         1 | -0.004393 | -0.004393 |      0 |      0 |        1 |           nan        |
| SWaT     | C-U minus C-S                                                  | VUS_PR   |         1 |  0.003344 |  0.003344 |      1 |      0 |        0 |             1.000000 |
| SWaT     | C-U minus C-S                                                  | VUS_ROC  |         1 |  0.011508 |  0.011508 |      1 |      0 |        0 |             1.000000 |
| SWaT     | C-U minus C-Z                                                  | AP       |         1 |  0.000066 |  0.000066 |      1 |      0 |        0 |             1.000000 |
| SWaT     | C-U minus C-Z                                                  | ROC_AUC  |         1 | -0.004910 | -0.004910 |      0 |      0 |        1 |           nan        |
| SWaT     | C-U minus C-Z                                                  | VUS_PR   |         1 |  0.007899 |  0.007899 |      1 |      0 |        0 |             1.000000 |
| SWaT     | C-U minus C-Z                                                  | VUS_ROC  |         1 |  0.013964 |  0.013964 |      1 |      0 |        0 |             1.000000 |
| SWaT     | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | AP       |         1 |  0.002976 |  0.002976 |      1 |      0 |        0 |             1.000000 |
| SWaT     | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | ROC_AUC  |         1 | -0.003187 | -0.003187 |      0 |      0 |        1 |           nan        |
| SWaT     | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | VUS_PR   |         1 | -0.001004 | -0.001004 |      0 |      0 |        1 |           nan        |
| SWaT     | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | VUS_ROC  |         1 |  0.006516 |  0.006516 |      1 |      0 |        0 |             1.000000 |
