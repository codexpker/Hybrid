Absolute metrics use [0,1]. New and strict paired results use only network seed2025; no training-seed SD is invented. SMD averages all28 device metrics equally. Device dispersion is not seed dispersion. QUERY labels are post-seal explanation only.

| setting   | task   | effect              |        AP |   ROC-AUC |    VUS-PR |   VUS-ROC |
|:----------|:-------|:--------------------|----------:|----------:|----------:|----------:|
| PSM_U     | PSM    | rec given patch off | -0.009071 | -0.005414 | -0.005852 | -0.003225 |
| PSM_U     | PSM    | rec given patch on  | -0.011717 | -0.006533 | -0.008738 | -0.004394 |
| PSM_U     | PSM    | patch given rec off |  0.002921 |  0.001246 |  0.003208 |  0.001316 |
| PSM_U     | PSM    | patch given rec on  |  0.000275 |  0.000127 |  0.000322 |  0.000147 |
| PSM_U     | PSM    | rec × patch         | -0.002646 | -0.001119 | -0.002886 | -0.001169 |
| SWAT_U    | SWaT   | rec given patch off | -0.124231 | -0.001923 | -0.008269 |  0.054876 |
| SWAT_U    | SWaT   | rec given patch on  | -0.134539 | -0.006605 | -0.017859 |  0.050044 |
| SWAT_U    | SWaT   | patch given rec off |  0.000951 |  0.003323 |  0.000494 |  0.003583 |
| SWAT_U    | SWaT   | patch given rec on  | -0.009357 | -0.001359 | -0.009096 | -0.001250 |
| SWAT_U    | SWaT   | rec × patch         | -0.010308 | -0.004681 | -0.009590 | -0.004832 |
| SWAT_N    | SWaT   | rec given patch off | -0.188884 | -0.018537 | -0.093758 |  0.021096 |
| SWAT_N    | SWaT   | rec given patch on  | -0.172226 | -0.020668 | -0.080381 |  0.018266 |
| SWAT_N    | SWaT   | patch given rec off |  0.000090 |  0.000510 |  0.000060 |  0.000264 |
| SWAT_N    | SWaT   | patch given rec on  |  0.016747 | -0.001621 |  0.013437 | -0.002566 |
| SWAT_N    | SWaT   | rec × patch         |  0.016657 | -0.002131 |  0.013377 | -0.002830 |
