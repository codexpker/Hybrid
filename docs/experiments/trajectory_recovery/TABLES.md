# Protected trajectory results

SMD averages devices within each project seed, then reports the mean and sample SD over three seeds. Archived single runs have no seed SD. Eligibility and time panels are fixed. The 18 ineligible SMD machines have NA for F.

## table1

| model              | rights                                                       | availability                                        | domain   |   entities |   seeds | AP              | ROC_AUC         | VUS_PR          | VUS_ROC         |
|:-------------------|:-------------------------------------------------------------|:----------------------------------------------------|:---------|-----------:|--------:|:----------------|:----------------|:----------------|:----------------|
| Z                  | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | PSM      |          1 |       3 | 0.4179 ± 0.0074 | 0.6754 ± 0.0152 | 0.4499 ± 0.0046 | 0.6957 ± 0.0143 |
| joint_previous     | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | PSM      |          1 |       3 | 0.3482 ± 0.0015 | 0.5600 ± 0.0010 | 0.4059 ± 0.0044 | 0.6166 ± 0.0006 |
| no_peer            | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | PSM      |          1 |       3 | 0.4163 ± 0.0063 | 0.6728 ± 0.0171 | 0.4476 ± 0.0036 | 0.6912 ± 0.0161 |
| receiver_reference | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | PSM      |          1 |       3 | 0.4326 ± 0.0121 | 0.6405 ± 0.0046 | 0.4599 ± 0.0103 | 0.6682 ± 0.0035 |
| Z                  | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | SMD      |         28 |       3 | 0.1822 ± 0.0104 | 0.7050 ± 0.0178 | 0.2248 ± 0.0109 | 0.7911 ± 0.0159 |
| joint_previous     | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | SMD      |         28 |       3 | 0.1773 ± 0.0094 | 0.7194 ± 0.0010 | 0.2321 ± 0.0063 | 0.8072 ± 0.0038 |
| no_peer            | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | SMD      |         28 |       3 | 0.1846 ± 0.0114 | 0.7050 ± 0.0177 | 0.2270 ± 0.0119 | 0.7910 ± 0.0161 |
| receiver_reference | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | SMD      |         28 |       3 | 0.2886 ± 0.0197 | 0.7675 ± 0.0123 | 0.3035 ± 0.0202 | 0.8377 ± 0.0103 |
| Z                  | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | SWAT     |          1 |       3 | 0.1581 ± 0.0002 | 0.6275 ± 0.0043 | 0.1666 ± 0.0017 | 0.5705 ± 0.0060 |
| joint_previous     | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | SWAT     |          1 |       3 | 0.0778 ± 0.0003 | 0.2024 ± 0.0026 | 0.0823 ± 0.0002 | 0.2194 ± 0.0027 |
| no_peer            | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | SWAT     |          1 |       3 | 0.1566 ± 0.0013 | 0.6265 ± 0.0050 | 0.1647 ± 0.0013 | 0.5626 ± 0.0042 |
| receiver_reference | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | SWAT     |          1 |       3 | 0.7362 ± 0.0011 | 0.8332 ± 0.0010 | 0.6291 ± 0.0021 | 0.7640 ± 0.0014 |
| official           | Official pretrained TimeRadar, target normal scaler only     | Causal at TimeRadar W100 endpoint                   | PSM      |          1 |       1 | 0.4941          | 0.7147          | 0.4624          | 0.6541          |
| official           | Official pretrained TimeRadar, target normal scaler only     | Causal at TimeRadar W100 endpoint                   | SWAT     |          1 |       1 | 0.7342          | 0.8396          | 0.4755          | 0.6714          |
| official           | Official pretrained TimeRadar, target normal scaler only     | Causal at TimeRadar W100 endpoint                   | SMD      |         28 |       1 | 0.4450          | 0.8119          | 0.4674          | 0.8688          |
| DADA               | Official checkpoint, target full normal training scaler only | Offline W100; score available at window end         | PSM      |          1 |       1 | 0.3966          | 0.6041          | 0.4405          | 0.6512          |
| DADA               | Official checkpoint, target full normal training scaler only | Offline W100; score available at window end         | SWAT     |          1 |       1 | 0.5078          | 0.7993          | 0.4349          | 0.7648          |
| DADA               | Official checkpoint, target full normal training scaler only | Offline W100; score available at window end         | SMD      |         28 |       1 | 0.4152          | 0.8503          | 0.4756          | 0.8987          |
| TimeRCD            | Official checkpoint, target FIT-only scaler                  | Offline W5000; score available at actual window end | PSM      |          1 |       1 | 0.3032          | 0.4765          | 0.3499          | 0.5323          |
| TimeRCD            | Official checkpoint, target FIT-only scaler                  | Offline W5000; score available at actual window end | SWAT     |          1 |       1 | 0.2174          | 0.6765          | 0.2089          | 0.6409          |
| TimeRCD            | Official checkpoint, target FIT-only scaler                  | Offline W5000; score available at actual window end | SMD      |         28 |       1 | 0.4740          | 0.8592          | 0.5169          | 0.9094          |
| LEFT               | Target-normal FIT and SELECT with full normal-prefix scaler  | Offline W192; score available at window end         | PSM      |          1 |       1 | 0.5774          | 0.7754          | 0.5746          | 0.7849          |
| LEFT               | Target-normal FIT and SELECT with full normal-prefix scaler  | Offline W192; score available at window end         | SWAT     |          1 |       1 | 0.5439          | 0.8207          | 0.5347          | 0.8091          |
| LEFT               | Target-normal FIT and SELECT with full normal-prefix scaler  | Offline W192; score available at window end         | SMD      |         28 |       1 | 0.4993          | 0.8776          | 0.5426          | 0.9173          |
| CATCH              | Target normal FIT and SELECT; FIT-only scaler                | Offline W192; score available at window end         | PSM      |          1 |       3 | 0.4373 ± 0.0084 | 0.6461 ± 0.0061 | 0.5276 ± 0.0087 | 0.6956 ± 0.0067 |
| CATCH              | Target normal FIT and SELECT; FIT-only scaler                | Offline W192; score available at window end         | SWAT     |          1 |       0 | nan             | nan             | nan             | nan             |
| CATCH              | Target normal FIT and SELECT; FIT-only scaler                | Offline W192; score available at window end         | SMD      |         28 |       0 | nan             | nan             | nan             | nan             |
| PCA                | Target normal FIT-only scaler and PCA                        | Per timestamp                                       | PSM      |          1 |       1 | 0.5347          | 0.7920          | 0.5292          | 0.7657          |
| PCA                | Target normal FIT-only scaler and PCA                        | Per timestamp                                       | SWAT     |          1 |       0 | nan             | nan             | nan             | nan             |
| PCA                | Target normal FIT-only scaler and PCA                        | Per timestamp                                       | SMD      |         28 |       0 | nan             | nan             | nan             | nan             |
| Level deviation    | No learned parameters; uses TimeRadar's target-normal scaler | Per timestamp                                       | PSM      |          1 |       1 | 0.4393          | 0.6537          | 0.4482          | 0.6555          |
| Level deviation    | No learned parameters; uses TimeRadar's target-normal scaler | Per timestamp                                       | SWAT     |          1 |       1 | 0.7448          | 0.8316          | 0.4642          | 0.6438          |
| Level deviation    | No learned parameters; uses TimeRadar's target-normal scaler | Per timestamp                                       | SMD      |         28 |       1 | 0.4221          | 0.7899          | 0.4207          | 0.8544          |
| persistence        | Normal source reference / target scaler                      | Last observation of eight-point block               | PSM      |          1 |       1 | 0.3917          | 0.6132          | 0.3705          | 0.5963          |
| persistence        | Normal source reference / target scaler                      | Last observation of eight-point block               | SWAT     |          1 |       1 | 0.7308          | 0.8280          | 0.6062          | 0.7639          |
| persistence        | Normal source reference / target scaler                      | Last observation of eight-point block               | SMD      |         28 |       1 | 0.1732          | 0.7696          | 0.2142          | 0.8187          |

## table2

| model              | domain   | cohort   |   entities |   seeds | AP              | ROC_AUC         | VUS_PR          | VUS_ROC         |
|:-------------------|:---------|:---------|-----------:|--------:|:----------------|:----------------|:----------------|:----------------|
| U                  | PSM      | all      |          1 |       3 | 0.3282 ± 0.0520 | 0.5685 ± 0.0545 | 0.3587 ± 0.0541 | 0.5963 ± 0.0521 |
| Z                  | PSM      | all      |          1 |       3 | 0.3923 ± 0.0245 | 0.6533 ± 0.0036 | 0.4214 ± 0.0212 | 0.6709 ± 0.0058 |
| joint_previous     | PSM      | all      |          1 |       3 | 0.3582 ± 0.0056 | 0.6037 ± 0.0051 | 0.4155 ± 0.0083 | 0.6553 ± 0.0058 |
| receiver_reference | PSM      | all      |          1 |       3 | 0.4399 ± 0.0192 | 0.6726 ± 0.0121 | 0.4711 ± 0.0184 | 0.6993 ± 0.0108 |
| replay             | PSM      | all      |          1 |       3 | 0.3389 ± 0.0389 | 0.5812 ± 0.0405 | 0.3687 ± 0.0394 | 0.6079 ± 0.0378 |
| U                  | SMD      | all      |         28 |       3 | 0.1903 ± 0.0171 | 0.6908 ± 0.0361 | 0.2295 ± 0.0176 | 0.7870 ± 0.0241 |
| Z                  | SMD      | all      |         28 |       3 | 0.2047 ± 0.0129 | 0.7124 ± 0.0153 | 0.2429 ± 0.0132 | 0.7985 ± 0.0119 |
| joint_previous     | SMD      | all      |         28 |       3 | 0.2081 ± 0.0104 | 0.7096 ± 0.0041 | 0.2562 ± 0.0062 | 0.8001 ± 0.0075 |
| receiver_reference | SMD      | all      |         28 |       3 | 0.3377 ± 0.0271 | 0.7735 ± 0.0153 | 0.3509 ± 0.0282 | 0.8457 ± 0.0113 |
| replay             | SMD      | all      |         28 |       3 | 0.1850 ± 0.0197 | 0.6888 ± 0.0326 | 0.2245 ± 0.0197 | 0.7843 ± 0.0251 |
| U                  | SWAT     | all      |          1 |       3 | 0.1472 ± 0.0035 | 0.5359 ± 0.0165 | 0.1553 ± 0.0057 | 0.5111 ± 0.0153 |
| Z                  | SWAT     | all      |          1 |       3 | 0.1559 ± 0.0003 | 0.5632 ± 0.0063 | 0.1640 ± 0.0002 | 0.5331 ± 0.0065 |
| joint_previous     | SWAT     | all      |          1 |       3 | 0.0832 ± 0.0001 | 0.1480 ± 0.0023 | 0.0867 ± 0.0001 | 0.1603 ± 0.0025 |
| receiver_reference | SWAT     | all      |          1 |       3 | 0.8096 ± 0.0014 | 0.8809 ± 0.0018 | 0.7447 ± 0.0020 | 0.8491 ± 0.0021 |
| replay             | SWAT     | all      |          1 |       3 | 0.1410 ± 0.0058 | 0.5137 ± 0.0253 | 0.1483 ± 0.0077 | 0.4906 ± 0.0254 |
| F                  | PSM      | eligible |          1 |       3 | 0.3342 ± 0.0712 | 0.5548 ± 0.0541 | 0.3618 ± 0.0720 | 0.5803 ± 0.0503 |
| U                  | PSM      | eligible |          1 |       3 | 0.3282 ± 0.0520 | 0.5685 ± 0.0545 | 0.3587 ± 0.0541 | 0.5963 ± 0.0521 |
| Z                  | PSM      | eligible |          1 |       3 | 0.3923 ± 0.0245 | 0.6533 ± 0.0036 | 0.4214 ± 0.0212 | 0.6709 ± 0.0058 |
| joint_previous     | PSM      | eligible |          1 |       3 | 0.3582 ± 0.0056 | 0.6037 ± 0.0051 | 0.4155 ± 0.0083 | 0.6553 ± 0.0058 |
| normal_support     | PSM      | eligible |          1 |       3 | 0.3157 ± 0.0586 | 0.5421 ± 0.0512 | 0.3441 ± 0.0600 | 0.5688 ± 0.0472 |
| random_F           | PSM      | eligible |          1 |       3 | 0.3766 ± 0.0116 | 0.6128 ± 0.0253 | 0.3676 ± 0.0146 | 0.5591 ± 0.0301 |
| receiver_reference | PSM      | eligible |          1 |       3 | 0.4399 ± 0.0192 | 0.6726 ± 0.0121 | 0.4711 ± 0.0184 | 0.6993 ± 0.0108 |
| replay             | PSM      | eligible |          1 |       3 | 0.3389 ± 0.0389 | 0.5812 ± 0.0405 | 0.3687 ± 0.0394 | 0.6079 ± 0.0378 |
| F                  | SMD      | eligible |         10 |       3 | 0.2180 ± 0.0261 | 0.7228 ± 0.0172 | 0.2573 ± 0.0239 | 0.8296 ± 0.0154 |
| U                  | SMD      | eligible |         10 |       3 | 0.2130 ± 0.0293 | 0.7096 ± 0.0607 | 0.2548 ± 0.0318 | 0.8268 ± 0.0391 |
| Z                  | SMD      | eligible |         10 |       3 | 0.2173 ± 0.0226 | 0.7343 ± 0.0189 | 0.2559 ± 0.0214 | 0.8323 ± 0.0141 |
| joint_previous     | SMD      | eligible |         10 |       3 | 0.2299 ± 0.0177 | 0.6787 ± 0.0088 | 0.2748 ± 0.0131 | 0.7960 ± 0.0101 |
| normal_support     | SMD      | eligible |         10 |       3 | 0.2182 ± 0.0277 | 0.7172 ± 0.0281 | 0.2576 ± 0.0250 | 0.8279 ± 0.0200 |
| random_F           | SMD      | eligible |         10 |       3 | 0.1471 ± 0.0014 | 0.5693 ± 0.0138 | 0.1592 ± 0.0037 | 0.6878 ± 0.0185 |
| receiver_reference | SMD      | eligible |         10 |       3 | 0.3835 ± 0.0490 | 0.7854 ± 0.0209 | 0.3985 ± 0.0524 | 0.8645 ± 0.0132 |
| replay             | SMD      | eligible |         10 |       3 | 0.1965 ± 0.0292 | 0.6854 ± 0.0582 | 0.2392 ± 0.0323 | 0.8065 ± 0.0404 |
| F                  | SWAT     | eligible |          1 |       3 | 0.1443 ± 0.0030 | 0.5265 ± 0.0151 | 0.1524 ± 0.0050 | 0.5019 ± 0.0141 |
| U                  | SWAT     | eligible |          1 |       3 | 0.1472 ± 0.0035 | 0.5359 ± 0.0165 | 0.1553 ± 0.0057 | 0.5111 ± 0.0153 |
| Z                  | SWAT     | eligible |          1 |       3 | 0.1559 ± 0.0003 | 0.5632 ± 0.0063 | 0.1640 ± 0.0002 | 0.5331 ± 0.0065 |
| joint_previous     | SWAT     | eligible |          1 |       3 | 0.0832 ± 0.0001 | 0.1480 ± 0.0023 | 0.0867 ± 0.0001 | 0.1603 ± 0.0025 |
| normal_support     | SWAT     | eligible |          1 |       3 | 0.1447 ± 0.0029 | 0.5280 ± 0.0147 | 0.1529 ± 0.0050 | 0.5033 ± 0.0139 |
| random_F           | SWAT     | eligible |          1 |       3 | 0.1125 ± 0.0135 | 0.3230 ± 0.1057 | 0.1138 ± 0.0210 | 0.2893 ± 0.0961 |
| receiver_reference | SWAT     | eligible |          1 |       3 | 0.8096 ± 0.0014 | 0.8809 ± 0.0018 | 0.7447 ± 0.0020 | 0.8491 ± 0.0021 |
| replay             | SWAT     | eligible |          1 |       3 | 0.1410 ± 0.0058 | 0.5137 ± 0.0253 | 0.1483 ± 0.0077 | 0.4906 ± 0.0254 |

## table3

| model          | domain   |   entities |   seeds | AP              | ROC_AUC         | VUS_PR          | VUS_ROC         |
|:---------------|:---------|-----------:|--------:|:----------------|:----------------|:----------------|:----------------|
| Z              | PSM      |          1 |       3 | 0.4179 ± 0.0074 | 0.6754 ± 0.0152 | 0.4499 ± 0.0046 | 0.6957 ± 0.0143 |
| initial_noise  | PSM      |          1 |       3 | 0.4010 ± 0.0022 | 0.6500 ± 0.0042 | 0.4280 ± 0.0027 | 0.6692 ± 0.0047 |
| no_peer        | PSM      |          1 |       3 | 0.4163 ± 0.0063 | 0.6728 ± 0.0171 | 0.4476 ± 0.0036 | 0.6912 ± 0.0161 |
| normal_NLL     | PSM      |          1 |       3 | 0.4604 ± 0.0141 | 0.6570 ± 0.0056 | 0.4959 ± 0.0106 | 0.6861 ± 0.0036 |
| raw_background | PSM      |          1 |       3 | 0.4486 ± 0.0194 | 0.6514 ± 0.0082 | 0.4890 ± 0.0161 | 0.6851 ± 0.0056 |
| rolling        | PSM      |          1 |       3 | 0.2892 ± 0.0010 | 0.5078 ± 0.0025 | 0.3241 ± 0.0017 | 0.5501 ± 0.0035 |
| Z              | SMD      |         28 |       3 | 0.1822 ± 0.0104 | 0.7050 ± 0.0178 | 0.2248 ± 0.0109 | 0.7911 ± 0.0159 |
| initial_noise  | SMD      |         28 |       3 | 0.1852 ± 0.0085 | 0.7141 ± 0.0114 | 0.2257 ± 0.0092 | 0.7966 ± 0.0094 |
| no_peer        | SMD      |         28 |       3 | 0.1846 ± 0.0114 | 0.7050 ± 0.0177 | 0.2270 ± 0.0119 | 0.7910 ± 0.0161 |
| normal_NLL     | SMD      |         28 |       3 | 0.2514 ± 0.0157 | 0.7986 ± 0.0083 | 0.3016 ± 0.0173 | 0.8570 ± 0.0082 |
| raw_background | SMD      |         28 |       3 | 0.2389 ± 0.0169 | 0.7801 ± 0.0115 | 0.2894 ± 0.0184 | 0.8471 ± 0.0105 |
| rolling        | SMD      |         28 |       3 | 0.1219 ± 0.0028 | 0.6196 ± 0.0031 | 0.1610 ± 0.0025 | 0.7289 ± 0.0033 |
| Z              | SWAT     |          1 |       3 | 0.1581 ± 0.0002 | 0.6275 ± 0.0043 | 0.1666 ± 0.0017 | 0.5705 ± 0.0060 |
| initial_noise  | SWAT     |          1 |       3 | 0.1584 ± 0.0021 | 0.6313 ± 0.0050 | 0.1662 ± 0.0018 | 0.5687 ± 0.0047 |
| no_peer        | SWAT     |          1 |       3 | 0.1566 ± 0.0013 | 0.6265 ± 0.0050 | 0.1647 ± 0.0013 | 0.5626 ± 0.0042 |
| normal_NLL     | SWAT     |          1 |       3 | 0.6911 ± 0.0014 | 0.8095 ± 0.0006 | 0.5483 ± 0.0090 | 0.7027 ± 0.0028 |
| raw_background | SWAT     |          1 |       3 | 0.6758 ± 0.0050 | 0.8075 ± 0.0003 | 0.5480 ± 0.0082 | 0.7101 ± 0.0020 |
| rolling        | SWAT     |          1 |       3 | 0.1945 ± 0.0323 | 0.6302 ± 0.0541 | 0.2012 ± 0.0334 | 0.6406 ± 0.0533 |

## Controlled comparisons

The six lag/noise settings receive equal weight within each seed.

| bank     | family   |   end | contrast             | unit    |   mean |    std |
|:---------|:---------|------:|:---------------------|:--------|-------:|-------:|
| archived | platform |   120 | propagated-clean     | local   | 0.6326 | 0.0784 |
| archived | platform |   120 | propagated-clean     | local_B | 0.7763 | 0.019  |
| archived | platform |   120 | propagated-clean     | local_N | 0.7927 | 0.0105 |
| archived | platform |   120 | propagated-clean     | system  | 0.6164 | 0.077  |
| archived | platform |   120 | violation-clean      | local   | 0.7483 | 0.0506 |
| archived | platform |   120 | violation-clean      | local_B | 1      | 0      |
| archived | platform |   120 | violation-clean      | local_N | 1      | 0      |
| archived | platform |   120 | violation-clean      | system  | 0.6665 | 0.0705 |
| archived | platform |   120 | violation-propagated | local   | 0.6598 | 0.0369 |
| archived | platform |   120 | violation-propagated | local_B | 0.9983 | 0.0021 |
| archived | platform |   120 | violation-propagated | local_N | 0.9992 | 0.0009 |
| archived | platform |   120 | violation-propagated | system  | 0.5663 | 0.0204 |
| archived | platform |   191 | propagated-clean     | local   | 0.9862 | 0.0077 |
| archived | platform |   191 | propagated-clean     | local_B | 0.7572 | 0.1205 |
| archived | platform |   191 | propagated-clean     | local_N | 0.842  | 0.1117 |
| archived | platform |   191 | propagated-clean     | system  | 0.9769 | 0.0162 |
| archived | platform |   191 | violation-clean      | local   | 0.8464 | 0.1375 |
| archived | platform |   191 | violation-clean      | local_B | 1      | 0      |
| archived | platform |   191 | violation-clean      | local_N | 1      | 0      |
| archived | platform |   191 | violation-clean      | system  | 0.9875 | 0.0085 |
| archived | platform |   191 | violation-propagated | local   | 0.6772 | 0.1772 |
| archived | platform |   191 | violation-propagated | local_B | 0.9997 | 0.0003 |
| archived | platform |   191 | violation-propagated | local_N | 0.9997 | 0.0003 |
| archived | platform |   191 | violation-propagated | system  | 0.6748 | 0.1638 |
| archived | response |   191 | delay-clean          | local   | 0.8067 | 0.0276 |
| archived | response |   191 | delay-clean          | local_B | 0.9276 | 0.0117 |
| archived | response |   191 | delay-clean          | local_N | 0.9285 | 0.0115 |
| archived | response |   191 | delay-clean          | system  | 0.6788 | 0.0208 |
| archived | response |   191 | delay-propagated     | local   | 0.6822 | 0.059  |
| archived | response |   191 | delay-propagated     | local_B | 0.7263 | 0.0727 |
| archived | response |   191 | delay-propagated     | local_N | 0.7259 | 0.0736 |
| archived | response |   191 | delay-propagated     | system  | 0.6256 | 0.0309 |
| archived | response |   191 | propagated-clean     | local   | 0.6446 | 0.0413 |
| archived | response |   191 | propagated-clean     | local_B | 0.7867 | 0.0763 |
| archived | response |   191 | propagated-clean     | local_N | 0.787  | 0.0754 |
| archived | response |   191 | propagated-clean     | system  | 0.5625 | 0.0227 |
| archived | response |   191 | weak-clean           | local   | 0.504  | 0.0016 |
| archived | response |   191 | weak-clean           | local_B | 0.5109 | 0.0035 |
| archived | response |   191 | weak-clean           | local_N | 0.511  | 0.0034 |
| archived | response |   191 | weak-clean           | system  | 0.5017 | 0.001  |
| new_draw | platform |   120 | propagated-clean     | local   | 0.6418 | 0.0902 |
| new_draw | platform |   120 | propagated-clean     | local_B | 0.7501 | 0.0198 |
| new_draw | platform |   120 | propagated-clean     | local_N | 0.7601 | 0.0115 |
| new_draw | platform |   120 | propagated-clean     | system  | 0.6326 | 0.0869 |
| new_draw | platform |   120 | violation-clean      | local   | 0.7481 | 0.0698 |
| new_draw | platform |   120 | violation-clean      | local_B | 0.9995 | 0.0008 |
| new_draw | platform |   120 | violation-clean      | local_N | 0.9996 | 0.0006 |
| new_draw | platform |   120 | violation-clean      | system  | 0.6854 | 0.082  |
| new_draw | platform |   120 | violation-propagated | local   | 0.6392 | 0.0093 |
| new_draw | platform |   120 | violation-propagated | local_B | 0.9946 | 0.006  |
| new_draw | platform |   120 | violation-propagated | local_N | 0.9931 | 0.0077 |
| new_draw | platform |   120 | violation-propagated | system  | 0.5698 | 0.0123 |
| new_draw | platform |   191 | propagated-clean     | local   | 0.967  | 0.0117 |
| new_draw | platform |   191 | propagated-clean     | local_B | 0.7618 | 0.1287 |
| new_draw | platform |   191 | propagated-clean     | local_N | 0.8417 | 0.0979 |
| new_draw | platform |   191 | propagated-clean     | system  | 0.9561 | 0.0359 |
| new_draw | platform |   191 | violation-clean      | local   | 0.8394 | 0.1188 |
| new_draw | platform |   191 | violation-clean      | local_B | 1      | 0      |
| new_draw | platform |   191 | violation-clean      | local_N | 1      | 0      |
| new_draw | platform |   191 | violation-clean      | system  | 0.9801 | 0.0104 |
| new_draw | platform |   191 | violation-propagated | local   | 0.6884 | 0.1785 |
| new_draw | platform |   191 | violation-propagated | local_B | 0.9997 | 0.0002 |
| new_draw | platform |   191 | violation-propagated | local_N | 0.9997 | 0.0002 |
| new_draw | platform |   191 | violation-propagated | system  | 0.7101 | 0.1458 |
| new_draw | response |   191 | delay-clean          | local   | 0.8364 | 0.0321 |
| new_draw | response |   191 | delay-clean          | local_B | 0.9325 | 0.0115 |
| new_draw | response |   191 | delay-clean          | local_N | 0.932  | 0.0127 |
| new_draw | response |   191 | delay-clean          | system  | 0.7206 | 0.0262 |
| new_draw | response |   191 | delay-propagated     | local   | 0.7123 | 0.0657 |
| new_draw | response |   191 | delay-propagated     | local_B | 0.7622 | 0.0683 |
| new_draw | response |   191 | delay-propagated     | local_N | 0.7606 | 0.07   |
| new_draw | response |   191 | delay-propagated     | system  | 0.6537 | 0.0386 |
| new_draw | response |   191 | propagated-clean     | local   | 0.6695 | 0.0567 |
| new_draw | response |   191 | propagated-clean     | local_B | 0.7747 | 0.0773 |
| new_draw | response |   191 | propagated-clean     | local_N | 0.7763 | 0.0766 |
| new_draw | response |   191 | propagated-clean     | system  | 0.5865 | 0.0336 |
| new_draw | response |   191 | weak-clean           | local   | 0.5026 | 0.0037 |
| new_draw | response |   191 | weak-clean           | local_B | 0.5073 | 0.0038 |
| new_draw | response |   191 | weak-clean           | local_N | 0.5073 | 0.0041 |
| new_draw | response |   191 | weak-clean           | system  | 0.5018 | 0.0019 |

## Matched response controls

| bank     | contrast         | arm           |   mean |    std |
|:---------|:-----------------|:--------------|-------:|-------:|
| archived | delay-propagated | initial_noise | 0.6357 | 0.0389 |
| archived | delay-propagated | no_peer       | 0.4467 | 0.003  |
| archived | delay-propagated | protected     | 0.6256 | 0.0309 |
| archived | delay-propagated | rolling       | 0.5856 | 0.0403 |
| archived | weak-clean       | initial_noise | 0.5028 | 0.0016 |
| archived | weak-clean       | no_peer       | 0.5025 | 0.0011 |
| archived | weak-clean       | protected     | 0.5017 | 0.001  |
| archived | weak-clean       | rolling       | 0.5017 | 0.0006 |
| new_draw | delay-propagated | initial_noise | 0.6651 | 0.043  |
| new_draw | delay-propagated | no_peer       | 0.4618 | 0.0043 |
| new_draw | delay-propagated | protected     | 0.6537 | 0.0386 |
| new_draw | delay-propagated | rolling       | 0.6051 | 0.04   |
| new_draw | weak-clean       | initial_noise | 0.501  | 0.002  |
| new_draw | weak-clean       | no_peer       | 0.5012 | 0.0009 |
| new_draw | weak-clean       | protected     | 0.5018 | 0.0019 |
| new_draw | weak-clean       | rolling       | 0.5022 | 0.0009 |
