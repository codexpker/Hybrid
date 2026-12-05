| contrast                       | domain   | panel   |   expected_entities |   training_seeds |   entities | AP             | ROC_AUC        | VUS_PR         | VUS_ROC        |
|:-------------------------------|:---------|:--------|--------------------:|-----------------:|-----------:|:---------------|:---------------|:---------------|:---------------|
| alpha0/Z - full/Z              | PSM      | public  |                   1 |                1 |          1 | -0.026163 ± NA | 0.000068 ± NA  | -0.027658 ± NA | 0.000115 ± NA  |
| alpha0/Z - full/Z              | PSM      | query   |                   1 |                1 |          1 | -0.035322 ± NA | -0.007289 ± NA | -0.039940 ± NA | -0.007222 ± NA |
| alpha0/Z - full/Z              | SMD      | public  |                  28 |                1 |         28 | -0.008557 ± NA | -0.001837 ± NA | -0.013234 ± NA | -0.006639 ± NA |
| alpha0/Z - full/Z              | SMD      | query   |                  28 |                1 |         28 | -0.000472 ± NA | -0.013257 ± NA | -0.002844 ± NA | -0.009922 ± NA |
| alpha0/Z - full/Z              | SWaT     | public  |                   1 |                1 |          1 | 0.005486 ± NA  | 0.004550 ± NA  | 0.086478 ± NA  | 0.073085 ± NA  |
| alpha0/Z - full/Z              | SWaT     | query   |                   1 |                1 |          1 | 0.003043 ± NA  | 0.000561 ± NA  | 0.060740 ± NA  | 0.052720 ± NA  |
| alpha1/Z - full/Z              | PSM      | public  |                   1 |                1 |          1 | -0.014420 ± NA | 0.004448 ± NA  | -0.015609 ± NA | 0.003592 ± NA  |
| alpha1/Z - full/Z              | PSM      | query   |                   1 |                1 |          1 | -0.020408 ± NA | -0.001501 ± NA | -0.023036 ± NA | -0.002085 ± NA |
| alpha1/Z - full/Z              | SMD      | public  |                  28 |                1 |         28 | -0.014040 ± NA | -0.003090 ± NA | -0.009039 ± NA | -0.001224 ± NA |
| alpha1/Z - full/Z              | SMD      | query   |                  28 |                1 |         28 | -0.008257 ± NA | -0.002854 ± NA | -0.008772 ± NA | -0.000390 ± NA |
| alpha1/Z - full/Z              | SWaT     | public  |                   1 |                1 |          1 | -0.007364 ± NA | 0.000684 ± NA  | 0.018342 ± NA  | 0.026092 ± NA  |
| alpha1/Z - full/Z              | SWaT     | query   |                   1 |                1 |          1 | -0.010367 ± NA | -0.002682 ± NA | 0.001752 ± NA  | 0.007925 ± NA  |
| base/F - base/Z                | PSM      | query   |                   1 |                1 |          1 | 0.089388 ± NA  | 0.102364 ± NA  | 0.089640 ± NA  | 0.095266 ± NA  |
| base/F - base/Z                | SMD      | query   |                  10 |                0 |          0 | NA             | NA             | NA             | NA             |
| base/F - base/Z                | SWaT     | query   |                   1 |                1 |          1 | -0.013068 ± NA | -0.025139 ± NA | -0.098322 ± NA | -0.100804 ± NA |
| base/F - base/normal_support   | PSM      | query   |                   1 |                1 |          1 | 0.085768 ± NA  | 0.089964 ± NA  | 0.089431 ± NA  | 0.083634 ± NA  |
| base/F - base/normal_support   | SMD      | query   |                  10 |                0 |          0 | NA             | NA             | NA             | NA             |
| base/F - base/normal_support   | SWaT     | query   |                   1 |                1 |          1 | -0.013085 ± NA | -0.022109 ± NA | -0.095720 ± NA | -0.087699 ± NA |
| base/F - base/scratch_F        | PSM      | query   |                   1 |                1 |          1 | 0.085469 ± NA  | 0.064822 ± NA  | 0.113442 ± NA  | 0.091627 ± NA  |
| base/F - base/scratch_F        | SMD      | query   |                  10 |                0 |          0 | NA             | NA             | NA             | NA             |
| base/F - base/scratch_F        | SWaT     | query   |                   1 |                1 |          1 | -0.012926 ± NA | -0.016802 ± NA | 0.012405 ± NA  | -0.001949 ± NA |
| base/U - base/S                | PSM      | query   |                   1 |                1 |          1 | -0.007740 ± NA | 0.010290 ± NA  | -0.011248 ± NA | 0.010060 ± NA  |
| base/U - base/S                | SMD      | query   |                  28 |                0 |          0 | NA             | NA             | NA             | NA             |
| base/U - base/S                | SWaT     | query   |                   1 |                1 |          1 | -0.001758 ± NA | -0.001950 ± NA | -0.002964 ± NA | -0.009748 ± NA |
| base/U - base/Z                | PSM      | query   |                   1 |                1 |          1 | -0.012407 ± NA | 0.007156 ± NA  | -0.017021 ± NA | 0.006720 ± NA  |
| base/U - base/Z                | SMD      | query   |                  28 |                0 |          0 | NA             | NA             | NA             | NA             |
| base/U - base/Z                | SWaT     | query   |                   1 |                1 |          1 | -0.003784 ± NA | -0.005235 ± NA | -0.004468 ± NA | -0.011898 ± NA |
| base/normal_support - base/Z   | PSM      | query   |                   1 |                1 |          1 | 0.003620 ± NA  | 0.012401 ± NA  | 0.000209 ± NA  | 0.011632 ± NA  |
| base/normal_support - base/Z   | SMD      | query   |                  10 |                0 |          0 | NA             | NA             | NA             | NA             |
| base/normal_support - base/Z   | SWaT     | query   |                   1 |                1 |          1 | 0.000017 ± NA  | -0.003030 ± NA | -0.002602 ± NA | -0.013105 ± NA |
| full/F - full/Z                | PSM      | query   |                   1 |                1 |          1 | 0.063893 ± NA  | 0.055399 ± NA  | 0.056936 ± NA  | 0.051922 ± NA  |
| full/F - full/Z                | SMD      | query   |                  10 |                0 |          0 | NA             | NA             | NA             | NA             |
| full/F - full/Z                | SWaT     | query   |                   1 |                1 |          1 | -0.123361 ± NA | -0.023709 ± NA | -0.076001 ± NA | -0.022476 ± NA |
| full/F - full/normal_support   | PSM      | query   |                   1 |                1 |          1 | 0.066692 ± NA  | 0.060726 ± NA  | 0.063852 ± NA  | 0.057306 ± NA  |
| full/F - full/normal_support   | SMD      | query   |                  10 |                0 |          0 | NA             | NA             | NA             | NA             |
| full/F - full/normal_support   | SWaT     | query   |                   1 |                1 |          1 | -0.124462 ± NA | -0.025836 ± NA | -0.059355 ± NA | -0.021004 ± NA |
| full/F - full/scratch_F        | PSM      | query   |                   1 |                1 |          1 | 0.139779 ± NA  | 0.098050 ± NA  | 0.169175 ± NA  | 0.122347 ± NA  |
| full/F - full/scratch_F        | SMD      | query   |                  10 |                0 |          0 | NA             | NA             | NA             | NA             |
| full/F - full/scratch_F        | SWaT     | query   |                   1 |                1 |          1 | -0.118218 ± NA | -0.004602 ± NA | 0.007744 ± NA  | 0.047167 ± NA  |
| full/U - base/U                | PSM      | query   |                   1 |                1 |          1 | 0.008702 ± NA  | 0.021066 ± NA  | 0.027103 ± NA  | 0.025614 ± NA  |
| full/U - base/U                | SMD      | query   |                  28 |                0 |          0 | NA             | NA             | NA             | NA             |
| full/U - base/U                | SWaT     | query   |                   1 |                1 |          1 | -0.148230 ± NA | 0.010528 ± NA  | -0.056348 ± NA | 0.027726 ± NA  |
| full/U - full/S                | PSM      | query   |                   1 |                1 |          1 | -0.033307 ± NA | -0.003171 ± NA | -0.028026 ± NA | 0.000260 ± NA  |
| full/U - full/S                | SMD      | query   |                  28 |                0 |          0 | NA             | NA             | NA             | NA             |
| full/U - full/S                | SWaT     | query   |                   1 |                1 |          1 | -0.143480 ± NA | -0.006581 ± NA | -0.009118 ± NA | 0.052563 ± NA  |
| full/U - full/Z                | PSM      | query   |                   1 |                1 |          1 | -0.052977 ± NA | -0.014547 ± NA | -0.048172 ± NA | -0.010696 ± NA |
| full/U - full/Z                | SMD      | query   |                  28 |                0 |          0 | NA             | NA             | NA             | NA             |
| full/U - full/Z                | SWaT     | query   |                   1 |                1 |          1 | -0.144074 ± NA | -0.004093 ± NA | -0.021260 ± NA | 0.048984 ± NA  |
| full/Z - base/Z                | PSM      | public  |                   1 |                1 |          1 | 0.029586 ± NA  | 0.031044 ± NA  | 0.040283 ± NA  | 0.033528 ± NA  |
| full/Z - base/Z                | PSM      | query   |                   1 |                1 |          1 | 0.049272 ± NA  | 0.042770 ± NA  | 0.058254 ± NA  | 0.043030 ± NA  |
| full/Z - base/Z                | SMD      | public  |                  28 |                1 |         28 | 0.000032 ± NA  | 0.021616 ± NA  | 0.028003 ± NA  | 0.006782 ± NA  |
| full/Z - base/Z                | SMD      | query   |                  28 |                1 |         28 | -0.007153 ± NA | 0.009005 ± NA  | 0.029575 ± NA  | -0.005451 ± NA |
| full/Z - base/Z                | SWaT     | public  |                   1 |                1 |          1 | -0.009718 ± NA | 0.006849 ± NA  | -0.046642 ± NA | -0.023941 ± NA |
| full/Z - base/Z                | SWaT     | query   |                   1 |                1 |          1 | -0.007941 ± NA | 0.009386 ± NA  | -0.039556 ± NA | -0.033156 ± NA |
| full/Z_alpha_override - full/Z | PSM      | public  |                   1 |                1 |          1 | 0.011774 ± NA  | 0.007431 ± NA  | 0.007697 ± NA  | 0.005916 ± NA  |
| full/Z_alpha_override - full/Z | PSM      | query   |                   1 |                1 |          1 | 0.019327 ± NA  | 0.005056 ± NA  | 0.011936 ± NA  | 0.003291 ± NA  |
| full/Z_alpha_override - full/Z | SMD      | public  |                  28 |                1 |         28 | 0.002086 ± NA  | -0.004033 ± NA | -0.003483 ± NA | -0.003175 ± NA |
| full/Z_alpha_override - full/Z | SMD      | query   |                  28 |                1 |         28 | 0.000269 ± NA  | 0.000253 ± NA  | -0.003525 ± NA | 0.000124 ± NA  |
| full/Z_alpha_override - full/Z | SWaT     | public  |                   1 |                1 |          1 | -0.020897 ± NA | -0.012595 ± NA | -0.029093 ± NA | -0.039562 ± NA |
| full/Z_alpha_override - full/Z | SWaT     | query   |                   1 |                1 |          1 | -0.023351 ± NA | -0.018150 ± NA | -0.011845 ± NA | -0.023901 ± NA |
| full/Z_break_kv - full/Z       | PSM      | public  |                   1 |                1 |          1 | 0.005781 ± NA  | -0.003959 ± NA | -0.006390 ± NA | -0.008016 ± NA |
| full/Z_break_kv - full/Z       | PSM      | query   |                   1 |                1 |          1 | 0.004793 ± NA  | -0.006883 ± NA | -0.005922 ± NA | -0.009730 ± NA |
| full/Z_break_kv - full/Z       | SMD      | public  |                  28 |                1 |         28 | 0.016174 ± NA  | -0.005817 ± NA | -0.001276 ± NA | -0.002405 ± NA |
| full/Z_break_kv - full/Z       | SMD      | query   |                  28 |                1 |         28 | 0.018283 ± NA  | -0.000909 ± NA | -0.000366 ± NA | 0.000339 ± NA  |
| full/Z_break_kv - full/Z       | SWaT     | public  |                   1 |                1 |          1 | 0.005706 ± NA  | -0.000081 ± NA | 0.022789 ± NA  | 0.002386 ± NA  |
| full/Z_break_kv - full/Z       | SWaT     | query   |                   1 |                1 |          1 | 0.003097 ± NA  | -0.003473 ± NA | 0.021684 ± NA  | 0.003238 ± NA  |
| full/normal_support - full/Z   | PSM      | query   |                   1 |                1 |          1 | -0.002799 ± NA | -0.005327 ± NA | -0.006916 ± NA | -0.005385 ± NA |
| full/normal_support - full/Z   | SMD      | query   |                  10 |                0 |          0 | NA             | NA             | NA             | NA             |
| full/normal_support - full/Z   | SWaT     | query   |                   1 |                1 |          1 | 0.001101 ± NA  | 0.002127 ± NA  | -0.016647 ± NA | -0.001472 ± NA |
| lag0/Z - full/Z                | PSM      | public  |                   1 |                1 |          1 | -0.016088 ± NA | -0.001125 ± NA | -0.025916 ± NA | -0.004225 ± NA |
| lag0/Z - full/Z                | PSM      | query   |                   1 |                1 |          1 | -0.021718 ± NA | -0.001122 ± NA | -0.034000 ± NA | -0.005109 ± NA |
| lag0/Z - full/Z                | SMD      | public  |                  28 |                1 |         28 | 0.018487 ± NA  | -0.009571 ± NA | -0.016232 ± NA | -0.010252 ± NA |
| lag0/Z - full/Z                | SMD      | query   |                  28 |                1 |         28 | 0.012670 ± NA  | -0.009451 ± NA | -0.025750 ± NA | -0.010110 ± NA |
| lag0/Z - full/Z                | SWaT     | public  |                   1 |                1 |          1 | 0.007715 ± NA  | 0.000971 ± NA  | 0.025563 ± NA  | 0.003486 ± NA  |
| lag0/Z - full/Z                | SWaT     | query   |                   1 |                1 |          1 | 0.007368 ± NA  | 0.003436 ± NA  | 0.024846 ± NA  | 0.009320 ± NA  |
| self/Z - full/Z                | PSM      | public  |                   1 |                1 |          1 | -0.051932 ± NA | -0.043759 ± NA | -0.061249 ± NA | -0.044890 ± NA |
| self/Z - full/Z                | PSM      | query   |                   1 |                1 |          1 | -0.075648 ± NA | -0.058882 ± NA | -0.084304 ± NA | -0.057801 ± NA |
| self/Z - full/Z                | SMD      | public  |                  28 |                1 |         28 | 0.007432 ± NA  | -0.016974 ± NA | -0.011710 ± NA | -0.002859 ± NA |
| self/Z - full/Z                | SMD      | query   |                  28 |                1 |         28 | 0.018107 ± NA  | -0.003518 ± NA | -0.013315 ± NA | 0.009892 ± NA  |
| self/Z - full/Z                | SWaT     | public  |                   1 |                1 |          1 | 0.007929 ± NA  | -0.001256 ± NA | 0.092878 ± NA  | 0.070215 ± NA  |
| self/Z - full/Z                | SWaT     | query   |                   1 |                1 |          1 | 0.004622 ± NA  | -0.004810 ± NA | 0.059274 ± NA  | 0.051140 ± NA  |
