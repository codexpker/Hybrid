| contrast          | domain   | panel   |   expected_entities |   training_seeds |   entities | AP             | ROC_AUC       | VUS_PR         | VUS_ROC        |
|:------------------|:---------|:--------|--------------------:|-----------------:|-----------:|:---------------|:--------------|:---------------|:---------------|
| alpha0/Z - full/Z | SMD      | public  |                  28 |                0 |          0 | NA             | NA            | NA             | NA             |
| alpha0/Z - full/Z | SMD      | query   |                  28 |                0 |          0 | NA             | NA            | NA             | NA             |
| full/Z - base/Z   | PSM      | public  |                   1 |                1 |          1 | 0.029586 ± NA  | 0.031044 ± NA | 0.040283 ± NA  | 0.033528 ± NA  |
| full/Z - base/Z   | PSM      | query   |                   1 |                1 |          1 | 0.049272 ± NA  | 0.042770 ± NA | 0.058254 ± NA  | 0.043030 ± NA  |
| full/Z - base/Z   | SMD      | public  |                  28 |                1 |         28 | 0.000032 ± NA  | 0.021616 ± NA | 0.028003 ± NA  | 0.006782 ± NA  |
| full/Z - base/Z   | SMD      | query   |                  28 |                1 |         28 | -0.007153 ± NA | 0.009005 ± NA | 0.029575 ± NA  | -0.005451 ± NA |
| full/Z - base/Z   | SWaT     | public  |                   1 |                1 |          1 | -0.009718 ± NA | 0.006849 ± NA | -0.046642 ± NA | -0.023941 ± NA |
| full/Z - base/Z   | SWaT     | query   |                   1 |                1 |          1 | -0.007941 ± NA | 0.009386 ± NA | -0.039556 ± NA | -0.033156 ± NA |
