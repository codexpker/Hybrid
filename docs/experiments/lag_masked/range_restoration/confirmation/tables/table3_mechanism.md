Averages cover the three original mechanism banks and fixed strata for each of three network seeds. Metrics use [0,1]. QUERY labels are opened after sealing.

| arm   | unit                      | scenario       | comparison           |      AUC |   paired_mean |      win |   AUC_sd |   paired_mean_sd |   win_sd |
|:------|:--------------------------|:---------------|:---------------------|---------:|--------------:|---------:|---------:|-----------------:|---------:|
| A     | known_receiver_diagnostic | platform       | propagated-clean     | 0.741416 |      0.333037 | 0.799769 | 0.012427 |         0.058414 | 0.022323 |
| A     | known_receiver_diagnostic | platform       | violation-propagated | 0.458297 |     -0.060598 | 0.457176 | 0.004910 |         0.016489 | 0.005304 |
| A     | known_receiver_diagnostic | short_response | delay-propagated     | 0.743389 |      0.702796 | 0.884066 | 0.001768 |         0.007587 | 0.000668 |
| A     | known_receiver_diagnostic | short_response | propagated-clean     | 0.623738 |      0.255923 | 0.658951 | 0.008691 |         0.017262 | 0.009758 |
| A     | known_receiver_diagnostic | short_response | weak-clean           | 0.504423 |      0.007876 | 0.534336 | 0.000680 |         0.000978 | 0.003341 |
| A     | system                    | platform       | propagated-clean     | 0.878376 |      0.217801 | 0.943287 | 0.031095 |         0.023297 | 0.011162 |
| A     | system                    | platform       | violation-propagated | 0.485412 |     -0.007575 | 0.457176 | 0.002778 |         0.002061 | 0.005304 |
| A     | system                    | short_response | delay-propagated     | 0.618375 |      0.087850 | 0.884066 | 0.000741 |         0.000948 | 0.000668 |
| A     | system                    | short_response | propagated-clean     | 0.555662 |      0.039789 | 0.675540 | 0.003411 |         0.002545 | 0.006188 |
| A     | system                    | short_response | weak-clean           | 0.501672 |      0.000984 | 0.534336 | 0.000266 |         0.000122 | 0.003341 |
| B     | known_receiver_diagnostic | platform       | propagated-clean     | 0.794307 |      0.615853 | 0.809028 | 0.082792 |         0.271811 | 0.072751 |
| B     | known_receiver_diagnostic | platform       | violation-propagated | 0.612244 |      0.295901 | 0.587963 | 0.016745 |         0.045658 | 0.022323 |
| B     | known_receiver_diagnostic | short_response | delay-propagated     | 0.742875 |      0.692889 | 0.882909 | 0.000997 |         0.009177 | 0.001768 |
| B     | known_receiver_diagnostic | short_response | propagated-clean     | 0.619237 |      0.241757 | 0.656250 | 0.021711 |         0.041306 | 0.014211 |
| B     | known_receiver_diagnostic | short_response | weak-clean           | 0.503691 |      0.006248 | 0.529321 | 0.001818 |         0.003220 | 0.009620 |
| B     | system                    | platform       | propagated-clean     | 0.926601 |      0.569848 | 0.917824 | 0.034753 |         0.241603 | 0.029936 |
| B     | system                    | platform       | violation-propagated | 0.537097 |      0.052696 | 0.579861 | 0.008316 |         0.022940 | 0.033123 |
| B     | system                    | short_response | delay-propagated     | 0.617971 |      0.087180 | 0.881752 | 0.000846 |         0.001124 | 0.001456 |
| B     | system                    | short_response | propagated-clean     | 0.555379 |      0.039239 | 0.673225 | 0.007844 |         0.005721 | 0.015227 |
| B     | system                    | short_response | weak-clean           | 0.501268 |      0.000803 | 0.529514 | 0.000463 |         0.000352 | 0.009095 |
| C     | known_receiver_diagnostic | platform       | propagated-clean     | 0.744141 |      0.590754 | 0.731481 | 0.172384 |         0.543854 | 0.194610 |
| C     | known_receiver_diagnostic | platform       | violation-propagated | 0.609062 |      0.284030 | 0.596065 | 0.014638 |         0.044280 | 0.017476 |
| C     | known_receiver_diagnostic | short_response | delay-propagated     | 0.742171 |      0.693142 | 0.883295 | 0.002234 |         0.020639 | 0.009550 |
| C     | known_receiver_diagnostic | short_response | propagated-clean     | 0.624248 |      0.253038 | 0.656443 | 0.004714 |         0.012725 | 0.013352 |
| C     | known_receiver_diagnostic | short_response | weak-clean           | 0.503848 |      0.006532 | 0.529128 | 0.000891 |         0.001791 | 0.014226 |
| C     | system                    | platform       | propagated-clean     | 0.884717 |      0.561463 | 0.888889 | 0.107121 |         0.474168 | 0.087635 |
| C     | system                    | platform       | violation-propagated | 0.537917 |      0.051623 | 0.565972 | 0.006011 |         0.033919 | 0.059232 |
| C     | system                    | short_response | delay-propagated     | 0.617370 |      0.087097 | 0.882523 | 0.002405 |         0.002465 | 0.008525 |
| C     | system                    | short_response | propagated-clean     | 0.556958 |      0.040744 | 0.673611 | 0.003992 |         0.003309 | 0.013485 |
| C     | system                    | short_response | weak-clean           | 0.501347 |      0.000830 | 0.529321 | 0.000533 |         0.000208 | 0.013893 |
