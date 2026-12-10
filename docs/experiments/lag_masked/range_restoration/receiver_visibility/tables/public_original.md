Matched network seed 2025. SMD is the equal-device mean over all 28 machines. This revision was evaluated on public Z only.

| domain   | arm                    | training                                                                         |       AP |   ROC-AUC |   VUS-PR |   VUS-ROC |   devices |
|:---------|:-----------------------|:---------------------------------------------------------------------------------|---------:|----------:|---------:|----------:|----------:|
| PSM      | A                      | Normal TEP+HAI source; existing target preprocessing                             | 0.438228 |  0.610215 | 0.474569 |  0.651830 |         1 |
| PSM      | C                      | Normal TEP+HAI source; existing target preprocessing                             | 0.483507 |  0.654548 | 0.525662 |  0.697787 |         1 |
| PSM      | C_receiver_conditioned | Normal TEP+HAI source; receiver-conditioned masks; archived target preprocessing | 0.486124 |  0.644792 | 0.527449 |  0.687003 |         1 |
| SMD      | A                      | Normal TEP+HAI source; existing target preprocessing                             | 0.453248 |  0.839766 | 0.486234 |  0.895756 |        28 |
| SMD      | C                      | Normal TEP+HAI source; existing target preprocessing                             | 0.474388 |  0.858807 | 0.514624 |  0.909352 |        28 |
| SMD      | C_receiver_conditioned | Normal TEP+HAI source; receiver-conditioned masks; archived target preprocessing | 0.478003 |  0.861940 | 0.520668 |  0.913014 |        28 |
| SWaT     | A                      | Normal TEP+HAI source; existing target preprocessing                             | 0.718716 |  0.816712 | 0.510602 |  0.701565 |         1 |
| SWaT     | C                      | Normal TEP+HAI source; existing target preprocessing                             | 0.720586 |  0.816711 | 0.501072 |  0.680583 |         1 |
| SWaT     | C_receiver_conditioned | Normal TEP+HAI source; receiver-conditioned masks; archived target preprocessing | 0.716454 |  0.817983 | 0.497535 |  0.678598 |         1 |
