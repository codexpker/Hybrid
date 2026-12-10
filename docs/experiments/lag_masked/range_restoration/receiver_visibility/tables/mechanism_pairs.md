Paired system-score differences. Percentile intervals resample shared base records, not masks.

| bank                    | scenario   | comparison           | contrast                                |   AUC_delta |    AUC_lo |    AUC_hi |   paired_margin_delta |   margin_lo |   margin_hi |
|:------------------------|:-----------|:---------------------|:----------------------------------------|------------:|----------:|----------:|----------------------:|------------:|------------:|
| sealed_warmup_discarded | pulse      | delay-propagated     | receiver-conditioned C minus C          |    0.000778 | -0.006601 |  0.008120 |              0.000196 |   -0.003445 |    0.003959 |
| sealed_warmup_discarded | pulse      | delay-propagated     | receiver-conditioned C minus A          |   -0.001429 | -0.009568 |  0.007180 |             -0.002038 |   -0.006800 |    0.003097 |
| sealed_warmup_discarded | pulse      | delay-propagated     | receiver-conditioned C minus group_mean |    0.000561 | -0.007325 |  0.009333 |              0.000165 |   -0.004505 |    0.005164 |
| sealed_warmup_discarded | pulse      | weak-clean           | receiver-conditioned C minus C          |   -0.000181 | -0.002135 |  0.001484 |             -0.000176 |   -0.000513 |    0.000097 |
| sealed_warmup_discarded | pulse      | weak-clean           | receiver-conditioned C minus A          |   -0.001573 | -0.003961 |  0.000018 |             -0.000840 |   -0.001276 |   -0.000492 |
| sealed_warmup_discarded | pulse      | weak-clean           | receiver-conditioned C minus group_mean |   -0.001284 | -0.003455 |  0.000488 |             -0.000614 |   -0.001010 |   -0.000294 |
| sealed_warmup_discarded | pulse      | propagated-clean     | receiver-conditioned C minus C          |    0.012876 |  0.001680 |  0.023512 |              0.010756 |    0.003321 |    0.017648 |
| sealed_warmup_discarded | pulse      | propagated-clean     | receiver-conditioned C minus A          |    0.006963 | -0.004817 |  0.018157 |              0.005729 |   -0.002057 |    0.012897 |
| sealed_warmup_discarded | pulse      | propagated-clean     | receiver-conditioned C minus group_mean |    0.008048 | -0.004487 |  0.019533 |              0.006740 |   -0.001302 |    0.014012 |
| sealed_warmup_discarded | platform   | violation-propagated | receiver-conditioned C minus C          |   -0.014323 | -0.075198 |  0.047537 |             -0.001091 |   -0.041583 |    0.039278 |
| sealed_warmup_discarded | platform   | violation-propagated | receiver-conditioned C minus A          |    0.009983 | -0.022135 |  0.045247 |              0.001714 |   -0.018535 |    0.023447 |
| sealed_warmup_discarded | platform   | violation-propagated | receiver-conditioned C minus group_mean |    0.022461 | -0.019534 |  0.066862 |              0.005256 |   -0.018276 |    0.031224 |
| sealed_warmup_discarded | platform   | propagated-clean     | receiver-conditioned C minus C          |    0.225477 |  0.170679 |  0.286909 |              0.469029 |    0.417374 |    0.519453 |
| sealed_warmup_discarded | platform   | propagated-clean     | receiver-conditioned C minus A          |    0.174805 |  0.127713 |  0.218650 |              0.480273 |    0.449993 |    0.507780 |
| sealed_warmup_discarded | platform   | propagated-clean     | receiver-conditioned C minus group_mean |    0.258789 |  0.196715 |  0.320095 |              0.549438 |    0.514337 |    0.583888 |
| same_process_repeat     | pulse      | delay-propagated     | receiver-conditioned C minus C          |   -0.008988 | -0.015878 | -0.002115 |             -0.004006 |   -0.007469 |   -0.000554 |
| same_process_repeat     | pulse      | delay-propagated     | receiver-conditioned C minus A          |   -0.013075 | -0.020728 | -0.005859 |             -0.008057 |   -0.012616 |   -0.003754 |
| same_process_repeat     | pulse      | delay-propagated     | receiver-conditioned C minus group_mean |   -0.010652 | -0.018104 | -0.003183 |             -0.005172 |   -0.009650 |   -0.000882 |
| same_process_repeat     | pulse      | weak-clean           | receiver-conditioned C minus C          |    0.000723 | -0.000669 |  0.002116 |              0.000349 |    0.000114 |    0.000608 |
| same_process_repeat     | pulse      | weak-clean           | receiver-conditioned C minus A          |   -0.000579 | -0.002659 |  0.000633 |             -0.000419 |   -0.000729 |   -0.000156 |
| same_process_repeat     | pulse      | weak-clean           | receiver-conditioned C minus group_mean |    0.000199 | -0.001574 |  0.001555 |             -0.000240 |   -0.000538 |    0.000042 |
| same_process_repeat     | pulse      | propagated-clean     | receiver-conditioned C minus C          |    0.019477 |  0.011301 |  0.028972 |              0.015438 |    0.009887 |    0.021020 |
| same_process_repeat     | pulse      | propagated-clean     | receiver-conditioned C minus A          |    0.013274 |  0.004555 |  0.022191 |              0.009001 |    0.002865 |    0.014982 |
| same_process_repeat     | pulse      | propagated-clean     | receiver-conditioned C minus group_mean |    0.011972 |  0.003053 |  0.021397 |              0.009112 |    0.002959 |    0.015296 |
| same_process_repeat     | platform   | violation-propagated | receiver-conditioned C minus C          |   -0.040799 | -0.097664 |  0.018894 |             -0.005439 |   -0.043126 |    0.032988 |
| same_process_repeat     | platform   | violation-propagated | receiver-conditioned C minus A          |    0.019097 | -0.015194 |  0.052089 |              0.037673 |    0.002899 |    0.072959 |
| same_process_repeat     | platform   | violation-propagated | receiver-conditioned C minus group_mean |    0.012370 | -0.033643 |  0.059142 |              0.040820 |    0.000940 |    0.084460 |
| same_process_repeat     | platform   | propagated-clean     | receiver-conditioned C minus C          |    0.183594 |  0.137042 |  0.232756 |              0.460041 |    0.406497 |    0.510988 |
| same_process_repeat     | platform   | propagated-clean     | receiver-conditioned C minus A          |    0.121636 |  0.072046 |  0.169816 |              0.459608 |    0.414867 |    0.502123 |
| same_process_repeat     | platform   | propagated-clean     | receiver-conditioned C minus group_mean |    0.220378 |  0.151354 |  0.295698 |              0.505764 |    0.450009 |    0.558357 |
