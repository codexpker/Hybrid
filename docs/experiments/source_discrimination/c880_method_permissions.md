| arm                             | archive_arm         | permission_group    | training                                                        | availability                                        |
|:--------------------------------|:--------------------|:--------------------|:----------------------------------------------------------------|:----------------------------------------------------|
| C880                            | C880                | shared source       | source high-dose relation learning; existing target scaler only | eight-point block end                               |
| A                               | A                   | shared source       | source normal continuation, target scaler only                  | eight-point block end                               |
| B                               | B                   | shared source       | source normal + relation proxy labels, target scaler only       | eight-point block end                               |
| G                               | G                   | shared source       | source normal + generic proxy labels, target scaler only        | eight-point block end                               |
| working parent 2025             | working parent 2025 | shared source       | archived source normal, target scaler only                      | eight-point block end                               |
| CATCH                           | CATCH               | target-normal train | Target normal FIT and SELECT; FIT-only scaler                   | Offline W192; score available at window end         |
| DADA                            | DADA                | external pretrained | Official checkpoint, target full normal training scaler only    | Offline W100; score available at window end         |
| LEFT                            | LEFT                | target-normal train | Target-normal FIT and SELECT with full normal-prefix scaler     | Offline W192; score available at window end         |
| Level deviation                 | Level deviation     | normal-statistics   | No learned parameters; uses TimeRadar's target-normal scaler    | Per timestamp                                       |
| PCA                             | PCA                 | target-normal train | Target normal FIT-only scaler and PCA                           | Per timestamp                                       |
| TimeRCD                         | TimeRCD             | external pretrained | Official checkpoint, target FIT-only scaler                     | Offline W5000; score available at actual window end |
| TimeRadar (official pretrained) | official            | external pretrained | Official pretrained TimeRadar, target normal scaler only        | Causal at TimeRadar W100 endpoint                   |
