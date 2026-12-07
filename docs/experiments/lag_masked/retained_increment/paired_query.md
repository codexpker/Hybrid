Absolute metrics use [0,1]. New and strict paired results use only network seed2025; no training-seed SD is invented. SMD averages all28 device metrics equally. Device dispersion is not seed dispersion. QUERY labels are post-seal explanation only.

| domain   | contrast                |   devices |        AP |   ROC-AUC |    VUS-PR |   VUS-ROC |
|:---------|:------------------------|----------:|----------:|----------:|----------:|----------:|
| PSM      | retained_U - base_U     |         1 |  0.054474 |  0.041760 |  0.068455 |  0.043301 |
| PSM      | retained_U - old_full_U |         1 |  0.045772 |  0.020694 |  0.041352 |  0.017687 |
| PSM      | retained_U - retained_S |         1 | -0.000675 |  0.010587 | -0.001277 |  0.011092 |
| PSM      | retained_U - source_Z   |         1 | -0.007206 |  0.006147 | -0.006820 |  0.006991 |
| SMD      | retained_U - base_U     |        28 | -0.015407 |  0.002790 |  0.023014 | -0.005415 |
| SMD      | retained_U - old_full_U |        28 | -0.006623 | -0.018293 | -0.009491 | -0.017548 |
| SMD      | retained_U - retained_S |        28 |  0.000522 |  0.002565 |  0.005667 |  0.005959 |
| SMD      | retained_U - source_Z   |        28 |  0.001103 |  0.002677 |  0.006739 |  0.006275 |
| SWaT     | retained_U - base_U     |         1 | -0.005935 |  0.014839 | -0.038268 | -0.023918 |
| SWaT     | retained_U - old_full_U |         1 |  0.142296 |  0.004311 |  0.018081 | -0.051644 |
| SWaT     | retained_U - retained_S |         1 | -0.002991 | -0.000136 | -0.002151 | -0.001591 |
| SWaT     | retained_U - source_Z   |         1 | -0.001778 |  0.000218 | -0.003180 | -0.002660 |
