| contrast          | domain   | panel   |   expected_entities |   training_seeds |   entities | AP             | ROC_AUC        | VUS_PR         | VUS_ROC        |
|:------------------|:---------|:--------|--------------------:|-----------------:|-----------:|:---------------|:---------------|:---------------|:---------------|
| alpha0/Z - full/Z | PSM      | public  |                   1 |                1 |          1 | -0.026163 ± NA | 0.000068 ± NA  | -0.027658 ± NA | 0.000115 ± NA  |
| alpha0/Z - full/Z | PSM      | query   |                   1 |                1 |          1 | -0.035322 ± NA | -0.007289 ± NA | -0.039940 ± NA | -0.007222 ± NA |
| alpha0/Z - full/Z | SMD      | public  |                  28 |                1 |         28 | -0.008557 ± NA | -0.001837 ± NA | -0.013234 ± NA | -0.006639 ± NA |
| alpha0/Z - full/Z | SMD      | query   |                  28 |                1 |         28 | -0.000472 ± NA | -0.013257 ± NA | -0.002844 ± NA | -0.009922 ± NA |
| alpha0/Z - full/Z | SWaT     | public  |                   1 |                1 |          1 | 0.005486 ± NA  | 0.004550 ± NA  | 0.086478 ± NA  | 0.073085 ± NA  |
| alpha0/Z - full/Z | SWaT     | query   |                   1 |                1 |          1 | 0.003043 ± NA  | 0.000561 ± NA  | 0.060740 ± NA  | 0.052720 ± NA  |
| alpha1/Z - full/Z | PSM      | public  |                   1 |                1 |          1 | -0.014420 ± NA | 0.004448 ± NA  | -0.015609 ± NA | 0.003592 ± NA  |
| alpha1/Z - full/Z | PSM      | query   |                   1 |                1 |          1 | -0.020408 ± NA | -0.001501 ± NA | -0.023036 ± NA | -0.002085 ± NA |
| alpha1/Z - full/Z | SMD      | public  |                  28 |                1 |         28 | -0.014040 ± NA | -0.003090 ± NA | -0.009039 ± NA | -0.001224 ± NA |
| alpha1/Z - full/Z | SMD      | query   |                  28 |                1 |         28 | -0.008257 ± NA | -0.002854 ± NA | -0.008772 ± NA | -0.000390 ± NA |
| alpha1/Z - full/Z | SWaT     | public  |                   1 |                1 |          1 | -0.007364 ± NA | 0.000684 ± NA  | 0.018342 ± NA  | 0.026092 ± NA  |
| alpha1/Z - full/Z | SWaT     | query   |                   1 |                1 |          1 | -0.010367 ± NA | -0.002682 ± NA | 0.001752 ± NA  | 0.007925 ± NA  |
| base/U - base/Z   | PSM      | query   |                   1 |                1 |          1 | -0.012407 ± NA | 0.007156 ± NA  | -0.017021 ± NA | 0.006720 ± NA  |
| full/Z - base/Z   | PSM      | public  |                   1 |                1 |          1 | 0.029586 ± NA  | 0.031044 ± NA  | 0.040283 ± NA  | 0.033528 ± NA  |
| full/Z - base/Z   | PSM      | query   |                   1 |                1 |          1 | 0.049272 ± NA  | 0.042770 ± NA  | 0.058254 ± NA  | 0.043030 ± NA  |
| full/Z - base/Z   | SMD      | public  |                  28 |                1 |         28 | 0.000032 ± NA  | 0.021616 ± NA  | 0.028003 ± NA  | 0.006782 ± NA  |
| full/Z - base/Z   | SMD      | query   |                  28 |                1 |         28 | -0.007153 ± NA | 0.009005 ± NA  | 0.029575 ± NA  | -0.005451 ± NA |
| full/Z - base/Z   | SWaT     | public  |                   1 |                1 |          1 | -0.009718 ± NA | 0.006849 ± NA  | -0.046642 ± NA | -0.023941 ± NA |
| full/Z - base/Z   | SWaT     | query   |                   1 |                1 |          1 | -0.007941 ± NA | 0.009386 ± NA  | -0.039556 ± NA | -0.033156 ± NA |
| lag0/Z - full/Z   | PSM      | public  |                   1 |                1 |          1 | -0.016088 ± NA | -0.001125 ± NA | -0.025916 ± NA | -0.004225 ± NA |
| lag0/Z - full/Z   | PSM      | query   |                   1 |                1 |          1 | -0.021718 ± NA | -0.001122 ± NA | -0.034000 ± NA | -0.005109 ± NA |
| lag0/Z - full/Z   | SMD      | public  |                  28 |                0 |          0 | NA             | NA             | NA             | NA             |
| lag0/Z - full/Z   | SMD      | query   |                  28 |                0 |          0 | NA             | NA             | NA             | NA             |
| self/Z - full/Z   | PSM      | public  |                   1 |                1 |          1 | -0.051932 ± NA | -0.043759 ± NA | -0.061249 ± NA | -0.044890 ± NA |
| self/Z - full/Z   | PSM      | query   |                   1 |                1 |          1 | -0.075648 ± NA | -0.058882 ± NA | -0.084304 ± NA | -0.057801 ± NA |
| self/Z - full/Z   | SMD      | public  |                  28 |                1 |         28 | 0.007432 ± NA  | -0.016974 ± NA | -0.011710 ± NA | -0.002859 ± NA |
| self/Z - full/Z   | SMD      | query   |                  28 |                1 |         28 | 0.018107 ± NA  | -0.003518 ± NA | -0.013315 ± NA | 0.009892 ± NA  |
| self/Z - full/Z   | SWaT     | public  |                   1 |                1 |          1 | 0.007929 ± NA  | -0.001256 ± NA | 0.092878 ± NA  | 0.070215 ± NA  |
| self/Z - full/Z   | SWaT     | query   |                   1 |                1 |          1 | 0.004622 ± NA  | -0.004810 ± NA | 0.059274 ± NA  | 0.051140 ± NA  |
