Absolute metrics use [0,1]. New and strict paired results use only network seed2025; no training-seed SD is invented. SMD averages all28 device metrics equally. Device dispersion is not seed dispersion. QUERY labels are post-seal explanation only.

| setting   | task   | axis   |   seed | arm   | permission                                        |   start |   stop |   points |   positives |       AP |   ROC-AUC |   VUS-PR |   VUS-ROC |
|:----------|:-------|:-------|-------:|:------|:--------------------------------------------------|--------:|-------:|---------:|------------:|---------:|----------:|---------:|----------:|
| PSM_U     | PSM    | QUERY  |   2025 | Z     | source normal                                     |   23115 |  87744 |    64629 |       17320 | 0.481962 |  0.696012 | 0.538129 |  0.738544 |
| PSM_U     | PSM    | QUERY  |   2025 | 00    | source normal                                     |   23115 |  87744 |    64629 |       17320 | 0.487338 |  0.694578 | 0.543392 |  0.737184 |
| PSM_U     | PSM    | QUERY  |   2025 | 11    | mixed unlabeled target FIT + normal source replay |   23115 |  87744 |    64629 |       17320 | 0.478542 |  0.689291 | 0.537861 |  0.734105 |
| PSM_U     | PSM    | QUERY  |   2025 | 10    | mixed unlabeled target FIT + normal source replay |   23115 |  87744 |    64629 |       17320 | 0.478267 |  0.689164 | 0.537540 |  0.733959 |
| PSM_U     | PSM    | QUERY  |   2025 | 01    | mixed unlabeled target FIT + normal source replay |   23115 |  87744 |    64629 |       17320 | 0.490259 |  0.695824 | 0.546600 |  0.738499 |
| SWAT_U    | SWaT   | QUERY  |   2025 | Z     | source normal                                     |  608634 | 944856 |   336222 |       47777 | 0.773748 |  0.848537 | 0.613126 |  0.742840 |
| SWAT_U    | SWaT   | QUERY  |   2025 | 00    | source normal                                     |  608634 | 944856 |   336222 |       47777 | 0.779451 |  0.855992 | 0.627863 |  0.759991 |
| SWAT_U    | SWaT   | QUERY  |   2025 | 11    | mixed unlabeled target FIT + normal source replay |  608634 | 944856 |   336222 |       47777 | 0.645863 |  0.852710 | 0.610498 |  0.813618 |
| SWAT_U    | SWaT   | QUERY  |   2025 | 10    | mixed unlabeled target FIT + normal source replay |  608634 | 944856 |   336222 |       47777 | 0.655220 |  0.854069 | 0.619594 |  0.814867 |
| SWAT_U    | SWaT   | QUERY  |   2025 | 01    | mixed unlabeled target FIT + normal source replay |  608634 | 944856 |   336222 |       47777 | 0.780402 |  0.859315 | 0.628357 |  0.763574 |
| SWAT_N    | SWaT   | QUERY  |   2025 | Z     | source normal                                     |  608634 | 944856 |   336222 |       47777 | 0.773748 |  0.848537 | 0.613126 |  0.742840 |
| SWAT_N    | SWaT   | QUERY  |   2025 | 00    | source normal                                     |  608634 | 944856 |   336222 |       47777 | 0.779451 |  0.855992 | 0.627863 |  0.759991 |
| SWAT_N    | SWaT   | QUERY  |   2025 | 11    | known target normal FIT + normal source replay    |  608634 | 944856 |   336222 |       47777 | 0.607315 |  0.835834 | 0.547543 |  0.778521 |
| SWAT_N    | SWaT   | QUERY  |   2025 | 10    | known target normal FIT + normal source replay    |  608634 | 944856 |   336222 |       47777 | 0.590568 |  0.837455 | 0.534106 |  0.781087 |
| SWAT_N    | SWaT   | QUERY  |   2025 | 01    | known target normal FIT + normal source replay    |  608634 | 944856 |   336222 |       47777 | 0.779542 |  0.856502 | 0.627924 |  0.760255 |
