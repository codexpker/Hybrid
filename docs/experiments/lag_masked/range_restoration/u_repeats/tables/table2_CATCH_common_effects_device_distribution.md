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
| SMD      | C-U minus A-U                                                  | AP       |        28 |  0.017697 |  0.012248 |     18 |      0 |       10 |             0.281813 |
| SMD      | C-U minus A-U                                                  | ROC_AUC  |        28 |  0.015270 |  0.007711 |     21 |      0 |        7 |             0.197960 |
| SMD      | C-U minus A-U                                                  | VUS_PR   |        28 |  0.023947 |  0.019864 |     22 |      0 |        6 |             0.229979 |
| SMD      | C-U minus A-U                                                  | VUS_ROC  |        28 |  0.010447 |  0.005127 |     24 |      0 |        4 |             0.173340 |
| SMD      | C-U minus C-S                                                  | AP       |        28 |  0.013958 |  0.008161 |     18 |      0 |       10 |             0.127308 |
| SMD      | C-U minus C-S                                                  | ROC_AUC  |        28 |  0.015401 |  0.009068 |     20 |      0 |        8 |             0.193987 |
| SMD      | C-U minus C-S                                                  | VUS_PR   |        28 |  0.020194 |  0.015581 |     20 |      0 |        8 |             0.183975 |
| SMD      | C-U minus C-S                                                  | VUS_ROC  |        28 |  0.009490 |  0.003111 |     19 |      0 |        9 |             0.146503 |
| SMD      | C-U minus C-Z                                                  | AP       |        28 |  0.012402 |  0.008247 |     18 |      0 |       10 |             0.143629 |
| SMD      | C-U minus C-Z                                                  | ROC_AUC  |        28 |  0.016996 |  0.007854 |     20 |      0 |        8 |             0.268710 |
| SMD      | C-U minus C-Z                                                  | VUS_PR   |        28 |  0.017838 |  0.014172 |     19 |      0 |        9 |             0.165835 |
| SMD      | C-U minus C-Z                                                  | VUS_ROC  |        28 |  0.010423 |  0.002233 |     19 |      0 |        9 |             0.215522 |
| SMD      | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | AP       |        28 |  0.003435 |  0.003901 |     15 |      0 |       13 |             0.185150 |
| SMD      | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | ROC_AUC  |        28 |  0.005584 |  0.000091 |     15 |      0 |       13 |             0.395958 |
| SMD      | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | VUS_PR   |        28 |  0.006578 |  0.004823 |     15 |      0 |       13 |             0.206571 |
| SMD      | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | VUS_ROC  |        28 |  0.002153 | -0.000145 |     13 |      0 |       15 |             0.317946 |
| SWaT     | C-U minus A-U                                                  | AP       |         1 |  0.002490 |  0.002490 |      1 |      0 |        0 |             1.000000 |
| SWaT     | C-U minus A-U                                                  | ROC_AUC  |         1 |  0.001325 |  0.001325 |      1 |      0 |        0 |             1.000000 |
| SWaT     | C-U minus A-U                                                  | VUS_PR   |         1 | -0.013745 | -0.013745 |      0 |      0 |        1 |           nan        |
| SWaT     | C-U minus A-U                                                  | VUS_ROC  |         1 | -0.019986 | -0.019986 |      0 |      0 |        1 |           nan        |
| SWaT     | C-U minus C-S                                                  | AP       |         1 |  0.000430 |  0.000430 |      1 |      0 |        0 |             1.000000 |
| SWaT     | C-U minus C-S                                                  | ROC_AUC  |         1 | -0.004320 | -0.004320 |      0 |      0 |        1 |           nan        |
| SWaT     | C-U minus C-S                                                  | VUS_PR   |         1 |  0.004829 |  0.004829 |      1 |      0 |        0 |             1.000000 |
| SWaT     | C-U minus C-S                                                  | VUS_ROC  |         1 |  0.011986 |  0.011986 |      1 |      0 |        0 |             1.000000 |
| SWaT     | C-U minus C-Z                                                  | AP       |         1 |  0.000234 |  0.000234 |      1 |      0 |        0 |             1.000000 |
| SWaT     | C-U minus C-Z                                                  | ROC_AUC  |         1 | -0.004816 | -0.004816 |      0 |      0 |        1 |           nan        |
| SWaT     | C-U minus C-Z                                                  | VUS_PR   |         1 |  0.007944 |  0.007944 |      1 |      0 |        0 |             1.000000 |
| SWaT     | C-U minus C-Z                                                  | VUS_ROC  |         1 |  0.014230 |  0.014230 |      1 |      0 |        0 |             1.000000 |
| SWaT     | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | AP       |         1 |  0.003112 |  0.003112 |      1 |      0 |        0 |             1.000000 |
| SWaT     | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | ROC_AUC  |         1 | -0.003133 | -0.003133 |      0 |      0 |        1 |           nan        |
| SWaT     | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | VUS_PR   |         1 | -0.000214 | -0.000214 |      0 |      0 |        1 |           nan        |
| SWaT     | Target data interaction: (C-U minus C-S) minus (A-U minus A-S) | VUS_ROC  |         1 |  0.006839 |  0.006839 |      1 |      0 |        0 |             1.000000 |
