# Joint trajectory comparisons

Four metrics use raw 0–1 units. Each SMD row first averages machines within a seed. Dispersion is the sample SD of the matched training seeds. A single archived endpoint has no seed SD. All scores use the stated panel and release time.

## table1

| model                 | label                               | rights                                                       | availability                                        | domain   |   entities |   seeds | AP              | ROC_AUC         | VUS_PR          | VUS_ROC         |
|:----------------------|:------------------------------------|:-------------------------------------------------------------|:----------------------------------------------------|:---------|-----------:|--------:|:----------------|:----------------|:----------------|:----------------|
| official              | TimeRadar                           | Official pretrained TimeRadar, target normal scaler only     | Causal at TimeRadar W100 endpoint                   | PSM      |          1 |       1 | 0.4941          | 0.7147          | 0.4624          | 0.6541          |
| official              | TimeRadar                           | Official pretrained TimeRadar, target normal scaler only     | Causal at TimeRadar W100 endpoint                   | SWAT     |          1 |       1 | 0.7342          | 0.8396          | 0.4755          | 0.6714          |
| official              | TimeRadar                           | Official pretrained TimeRadar, target normal scaler only     | Causal at TimeRadar W100 endpoint                   | SMD      |         28 |       1 | 0.4450          | 0.8119          | 0.4674          | 0.8688          |
| DADA                  | DADA                                | Official checkpoint, target full normal training scaler only | Offline W100; score available at window end         | PSM      |          1 |       1 | 0.3966          | 0.6041          | 0.4405          | 0.6512          |
| DADA                  | DADA                                | Official checkpoint, target full normal training scaler only | Offline W100; score available at window end         | SWAT     |          1 |       1 | 0.5078          | 0.7993          | 0.4349          | 0.7648          |
| DADA                  | DADA                                | Official checkpoint, target full normal training scaler only | Offline W100; score available at window end         | SMD      |         28 |       1 | 0.4152          | 0.8503          | 0.4756          | 0.8987          |
| TimeRCD               | TimeRCD                             | Official checkpoint, target FIT-only scaler                  | Offline W5000; score available at actual window end | PSM      |          1 |       1 | 0.3032          | 0.4765          | 0.3499          | 0.5323          |
| TimeRCD               | TimeRCD                             | Official checkpoint, target FIT-only scaler                  | Offline W5000; score available at actual window end | SWAT     |          1 |       1 | 0.2174          | 0.6765          | 0.2089          | 0.6409          |
| TimeRCD               | TimeRCD                             | Official checkpoint, target FIT-only scaler                  | Offline W5000; score available at actual window end | SMD      |         28 |       1 | 0.4740          | 0.8592          | 0.5169          | 0.9094          |
| LEFT                  | LEFT                                | Target-normal FIT and SELECT with full normal-prefix scaler  | Offline W192; score available at window end         | PSM      |          1 |       1 | 0.5774          | 0.7754          | 0.5746          | 0.7849          |
| LEFT                  | LEFT                                | Target-normal FIT and SELECT with full normal-prefix scaler  | Offline W192; score available at window end         | SWAT     |          1 |       1 | 0.5439          | 0.8207          | 0.5347          | 0.8091          |
| LEFT                  | LEFT                                | Target-normal FIT and SELECT with full normal-prefix scaler  | Offline W192; score available at window end         | SMD      |         28 |       1 | 0.4993          | 0.8776          | 0.5426          | 0.9173          |
| CATCH                 | CATCH                               | Target normal FIT and SELECT; FIT-only scaler                | Offline W192; score available at window end         | PSM      |          1 |       3 | 0.4373 ± 0.0084 | 0.6461 ± 0.0061 | 0.5276 ± 0.0087 | 0.6956 ± 0.0067 |
| CATCH                 | CATCH                               | Target normal FIT and SELECT; FIT-only scaler                | Offline W192; score available at window end         | SWAT     |          1 |       0 | nan             | nan             | nan             | nan             |
| CATCH                 | CATCH                               | Target normal FIT and SELECT; FIT-only scaler                | Offline W192; score available at window end         | SMD      |         28 |       0 | nan             | nan             | nan             | nan             |
| PCA                   | PCA                                 | Target normal FIT-only scaler and PCA                        | Per timestamp                                       | PSM      |          1 |       1 | 0.5347          | 0.7920          | 0.5292          | 0.7657          |
| PCA                   | PCA                                 | Target normal FIT-only scaler and PCA                        | Per timestamp                                       | SWAT     |          1 |       0 | nan             | nan             | nan             | nan             |
| PCA                   | PCA                                 | Target normal FIT-only scaler and PCA                        | Per timestamp                                       | SMD      |         28 |       0 | nan             | nan             | nan             | nan             |
| Level deviation       | Level deviation                     | No learned parameters; uses TimeRadar's target-normal scaler | Per timestamp                                       | PSM      |          1 |       1 | 0.4393          | 0.6537          | 0.4482          | 0.6555          |
| Level deviation       | Level deviation                     | No learned parameters; uses TimeRadar's target-normal scaler | Per timestamp                                       | SWAT     |          1 |       1 | 0.7448          | 0.8316          | 0.4642          | 0.6438          |
| Level deviation       | Level deviation                     | No learned parameters; uses TimeRadar's target-normal scaler | Per timestamp                                       | SMD      |         28 |       1 | 0.4221          | 0.7899          | 0.4207          | 0.8544          |
| persistence           | Constrained persistence             | Normal source reference / target scaler                      | Last observation of eight-point block               | PSM      |          1 |       1 | 0.3917          | 0.6132          | 0.3705          | 0.5963          |
| persistence           | Constrained persistence             | Normal source reference / target scaler                      | Last observation of eight-point block               | SWAT     |          1 |       1 | 0.7308          | 0.8280          | 0.6062          | 0.7639          |
| persistence           | Constrained persistence             | Normal source reference / target scaler                      | Last observation of eight-point block               | SMD      |         28 |       1 | 0.1732          | 0.7696          | 0.2142          | 0.8187          |
| previous_state        | Prior predictive increment          | Normal sources / target scaler                               | Last observation of eight-point block               | PSM      |          1 |       3 | 0.4201 ± 0.0102 | 0.6375 ± 0.0036 | 0.4480 ± 0.0079 | 0.6651 ± 0.0025 |
| previous_state        | Prior predictive increment          | Normal sources / target scaler                               | Last observation of eight-point block               | SWAT     |          1 |       3 | 0.7361 ± 0.0013 | 0.8332 ± 0.0011 | 0.6292 ± 0.0022 | 0.7640 ± 0.0015 |
| previous_state        | Prior predictive increment          | Normal sources / target scaler                               | Last observation of eight-point block               | SMD      |         28 |       3 | 0.2484 ± 0.0142 | 0.7620 ± 0.0136 | 0.2815 ± 0.0160 | 0.8360 ± 0.0110 |
| endpoint_network      | Original receiver                   | Normal sources / target scaler                               | Last observation of eight-point block               | PSM      |          1 |       3 | 0.3648 ± 0.0126 | 0.5852 ± 0.0114 | 0.3683 ± 0.0093 | 0.5911 ± 0.0113 |
| endpoint_network      | Original receiver                   | Normal sources / target scaler                               | Last observation of eight-point block               | SWAT     |          1 |       3 | 0.7233 ± 0.0037 | 0.8243 ± 0.0021 | 0.6317 ± 0.0031 | 0.7840 ± 0.0041 |
| endpoint_network      | Original receiver                   | Normal sources / target scaler                               | Last observation of eight-point block               | SMD      |         28 |       3 | 0.1186 ± 0.0119 | 0.7045 ± 0.0265 | 0.1483 ± 0.0118 | 0.7777 ± 0.0192 |
| old_directional       | Directional projected-mean receiver | Normal sources / target scaler                               | Last observation of eight-point block               | PSM      |          1 |       3 | 0.3605 ± 0.0064 | 0.6092 ± 0.0043 | 0.3684 ± 0.0029 | 0.6018 ± 0.0035 |
| old_directional       | Directional projected-mean receiver | Normal sources / target scaler                               | Last observation of eight-point block               | SWAT     |          1 |       3 | 0.7315 ± 0.0009 | 0.8272 ± 0.0010 | 0.6261 ± 0.0014 | 0.7780 ± 0.0027 |
| old_directional       | Directional projected-mean receiver | Normal sources / target scaler                               | Last observation of eight-point block               | SMD      |         28 |       3 | 0.1947 ± 0.0141 | 0.7942 ± 0.0071 | 0.2357 ± 0.0128 | 0.8391 ± 0.0067 |
| envelope_full         | Source-supported peer response      | Normal sources / target scaler                               | Last observation of eight-point block               | PSM      |          1 |       3 | 0.4326 ± 0.0121 | 0.6405 ± 0.0046 | 0.4599 ± 0.0103 | 0.6682 ± 0.0035 |
| envelope_full         | Source-supported peer response      | Normal sources / target scaler                               | Last observation of eight-point block               | SWAT     |          1 |       3 | 0.7362 ± 0.0011 | 0.8332 ± 0.0010 | 0.6291 ± 0.0021 | 0.7640 ± 0.0014 |
| envelope_full         | Source-supported peer response      | Normal sources / target scaler                               | Last observation of eight-point block               | SMD      |         28 |       3 | 0.2886 ± 0.0197 | 0.7675 ± 0.0123 | 0.3035 ± 0.0202 | 0.8377 ± 0.0103 |
| Z                     | Joint normal trajectory             | Normal sources / target scaler; block end                    | Last observation of eight-point block               | PSM      |          1 |       3 | 0.3482 ± 0.0015 | 0.5600 ± 0.0010 | 0.4059 ± 0.0044 | 0.6166 ± 0.0006 |
| Z                     | Joint normal trajectory             | Normal sources / target scaler; block end                    | Last observation of eight-point block               | SMD      |         28 |       3 | 0.1773 ± 0.0094 | 0.7194 ± 0.0010 | 0.2321 ± 0.0063 | 0.8072 ± 0.0038 |
| Z                     | Joint normal trajectory             | Normal sources / target scaler; block end                    | Last observation of eight-point block               | SWAT     |          1 |       3 | 0.0778 ± 0.0003 | 0.2024 ± 0.0026 | 0.0823 ± 0.0002 | 0.2194 ± 0.0027 |
| independent_marginals | Product of receiver marginals       | Normal sources / target scaler; block end                    | Last observation of eight-point block               | PSM      |          1 |       3 | 0.3458 ± 0.0081 | 0.5456 ± 0.0139 | 0.4147 ± 0.0077 | 0.6052 ± 0.0126 |
| independent_marginals | Product of receiver marginals       | Normal sources / target scaler; block end                    | Last observation of eight-point block               | SMD      |         28 |       3 | 0.1937 ± 0.0105 | 0.7348 ± 0.0011 | 0.2553 ± 0.0082 | 0.8200 ± 0.0028 |
| independent_marginals | Product of receiver marginals       | Normal sources / target scaler; block end                    | Last observation of eight-point block               | SWAT     |          1 |       3 | 0.0781 ± 0.0007 | 0.1998 ± 0.0034 | 0.0828 ± 0.0006 | 0.2161 ± 0.0037 |

## table2

| model          | rights                                                  | domain   |   entities |   seeds | cohort   | AP              | ROC_AUC         | VUS_PR          | VUS_ROC         |
|:---------------|:--------------------------------------------------------|:---------|-----------:|--------:|:---------|:----------------|:----------------|:----------------|:----------------|
| F              | Fixed event + normal support + replay                   | PSM      |          1 |       3 | eligible | 0.3615 ± 0.0242 | 0.6057 ± 0.0288 | 0.4175 ± 0.0265 | 0.6570 ± 0.0283 |
| F              | Fixed event + normal support + replay                   | SMD      |         10 |       3 | eligible | 0.2269 ± 0.0188 | 0.6692 ± 0.0094 | 0.2715 ± 0.0144 | 0.7896 ± 0.0109 |
| F              | Fixed event + normal support + replay                   | SWAT     |          1 |       3 | eligible | 0.0828 ± 0.0003 | 0.1471 ± 0.0005 | 0.0862 ± 0.0003 | 0.1594 ± 0.0005 |
| U              | Mixed U + replay                                        | PSM      |          1 |       3 | all      | 0.3407 ± 0.0103 | 0.5780 ± 0.0136 | 0.3966 ± 0.0125 | 0.6306 ± 0.0135 |
| U              | Mixed U + replay                                        | PSM      |          1 |       3 | eligible | 0.3407 ± 0.0103 | 0.5780 ± 0.0136 | 0.3966 ± 0.0125 | 0.6306 ± 0.0135 |
| U              | Mixed U + replay                                        | SMD      |         28 |       3 | all      | 0.2101 ± 0.0124 | 0.7132 ± 0.0031 | 0.2605 ± 0.0088 | 0.8051 ± 0.0062 |
| U              | Mixed U + replay                                        | SMD      |         10 |       3 | eligible | 0.2250 ± 0.0208 | 0.6771 ± 0.0102 | 0.2710 ± 0.0162 | 0.7955 ± 0.0099 |
| U              | Mixed U + replay                                        | SWAT     |          1 |       3 | all      | 0.0829 ± 0.0003 | 0.1475 ± 0.0007 | 0.0864 ± 0.0003 | 0.1598 ± 0.0008 |
| U              | Mixed U + replay                                        | SWAT     |          1 |       3 | eligible | 0.0829 ± 0.0003 | 0.1475 ± 0.0007 | 0.0864 ± 0.0003 | 0.1598 ± 0.0008 |
| Z              | Frozen source                                           | PSM      |          1 |       3 | all      | 0.3582 ± 0.0056 | 0.6037 ± 0.0051 | 0.4155 ± 0.0083 | 0.6553 ± 0.0058 |
| Z              | Frozen source                                           | PSM      |          1 |       3 | eligible | 0.3582 ± 0.0056 | 0.6037 ± 0.0051 | 0.4155 ± 0.0083 | 0.6553 ± 0.0058 |
| Z              | Frozen source                                           | SMD      |         28 |       3 | all      | 0.2081 ± 0.0104 | 0.7096 ± 0.0041 | 0.2562 ± 0.0062 | 0.8001 ± 0.0075 |
| Z              | Frozen source                                           | SMD      |         10 |       3 | eligible | 0.2299 ± 0.0177 | 0.6787 ± 0.0088 | 0.2748 ± 0.0131 | 0.7960 ± 0.0101 |
| Z              | Frozen source                                           | SWAT     |          1 |       3 | all      | 0.0832 ± 0.0001 | 0.1480 ± 0.0023 | 0.0867 ± 0.0001 | 0.1603 ± 0.0025 |
| Z              | Frozen source                                           | SWAT     |          1 |       3 | eligible | 0.0832 ± 0.0001 | 0.1480 ± 0.0023 | 0.0867 ± 0.0001 | 0.1603 ± 0.0025 |
| normal_support | Normal support + replay                                 | PSM      |          1 |       3 | eligible | 0.3432 ± 0.0112 | 0.5816 ± 0.0148 | 0.3992 ± 0.0142 | 0.6340 ± 0.0151 |
| normal_support | Normal support + replay                                 | SMD      |         10 |       3 | eligible | 0.2279 ± 0.0199 | 0.6778 ± 0.0098 | 0.2735 ± 0.0156 | 0.7959 ± 0.0099 |
| normal_support | Normal support + replay                                 | SWAT     |          1 |       3 | eligible | 0.0829 ± 0.0003 | 0.1473 ± 0.0005 | 0.0864 ± 0.0003 | 0.1596 ± 0.0006 |
| random_F       | Initial network / fixed event + normal support + replay | PSM      |          1 |       3 | eligible | 0.4270 ± 0.0142 | 0.6345 ± 0.0097 | 0.4554 ± 0.0167 | 0.6618 ± 0.0160 |
| random_F       | Initial network / fixed event + normal support + replay | SMD      |         10 |       3 | eligible | 0.2445 ± 0.0058 | 0.6276 ± 0.0089 | 0.2730 ± 0.0071 | 0.7455 ± 0.0107 |
| random_F       | Initial network / fixed event + normal support + replay | SWAT     |          1 |       3 | eligible | 0.7702 ± 0.0092 | 0.8437 ± 0.0018 | 0.6783 ± 0.0156 | 0.7762 ± 0.0117 |
| replay         | Ordinary U + replay                                     | PSM      |          1 |       3 | all      | 0.3405 ± 0.0104 | 0.5779 ± 0.0136 | 0.3964 ± 0.0126 | 0.6305 ± 0.0135 |
| replay         | Ordinary U + replay                                     | PSM      |          1 |       3 | eligible | 0.3405 ± 0.0104 | 0.5779 ± 0.0136 | 0.3964 ± 0.0126 | 0.6305 ± 0.0135 |
| replay         | Ordinary U + replay                                     | SMD      |         28 |       3 | all      | 0.2112 ± 0.0124 | 0.7189 ± 0.0033 | 0.2615 ± 0.0088 | 0.8085 ± 0.0063 |
| replay         | Ordinary U + replay                                     | SMD      |         10 |       3 | eligible | 0.2292 ± 0.0188 | 0.6919 ± 0.0065 | 0.2763 ± 0.0142 | 0.8041 ± 0.0069 |
| replay         | Ordinary U + replay                                     | SWAT     |          1 |       3 | all      | 0.0829 ± 0.0003 | 0.1475 ± 0.0007 | 0.0864 ± 0.0003 | 0.1598 ± 0.0008 |
| replay         | Ordinary U + replay                                     | SWAT     |          1 |       3 | eligible | 0.0829 ± 0.0003 | 0.1475 ± 0.0007 | 0.0864 ± 0.0003 | 0.1598 ± 0.0008 |

## table3

| model                 | rights                                    | domain   |   entities |   seeds | AP              | ROC_AUC         | VUS_PR          | VUS_ROC         |
|:----------------------|:------------------------------------------|:---------|-----------:|--------:|:----------------|:----------------|:----------------|:----------------|
| Z                     | Normal sources / target scaler; block end | PSM      |          1 |       3 | 0.3482 ± 0.0015 | 0.5600 ± 0.0010 | 0.4059 ± 0.0044 | 0.6166 ± 0.0006 |
| Z                     | Normal sources / target scaler; block end | SMD      |         28 |       3 | 0.1773 ± 0.0094 | 0.7194 ± 0.0010 | 0.2321 ± 0.0063 | 0.8072 ± 0.0038 |
| Z                     | Normal sources / target scaler; block end | SWAT     |          1 |       3 | 0.0778 ± 0.0003 | 0.2024 ± 0.0026 | 0.0823 ± 0.0002 | 0.2194 ± 0.0027 |
| independent_marginals | Normal sources / target scaler; block end | PSM      |          1 |       3 | 0.3458 ± 0.0081 | 0.5456 ± 0.0139 | 0.4147 ± 0.0077 | 0.6052 ± 0.0126 |
| independent_marginals | Normal sources / target scaler; block end | SMD      |         28 |       3 | 0.1937 ± 0.0105 | 0.7348 ± 0.0011 | 0.2553 ± 0.0082 | 0.8200 ± 0.0028 |
| independent_marginals | Normal sources / target scaler; block end | SWAT     |          1 |       3 | 0.0781 ± 0.0007 | 0.1998 ± 0.0034 | 0.0828 ± 0.0006 | 0.2161 ± 0.0037 |
| time_encoding         | Normal sources / target scaler; block end | PSM      |          1 |       3 | 0.3527 ± 0.0054 | 0.5651 ± 0.0073 | 0.4122 ± 0.0080 | 0.6222 ± 0.0072 |
| time_encoding         | Normal sources / target scaler; block end | SMD      |         28 |       3 | 0.1824 ± 0.0092 | 0.7264 ± 0.0075 | 0.2360 ± 0.0077 | 0.8116 ± 0.0026 |
| time_encoding         | Normal sources / target scaler; block end | SWAT     |          1 |       3 | 0.0782 ± 0.0003 | 0.2052 ± 0.0050 | 0.0827 ± 0.0003 | 0.2221 ± 0.0052 |
| time_precision        | Normal sources / target scaler; block end | PSM      |          1 |       3 | 0.3472 ± 0.0022 | 0.5598 ± 0.0039 | 0.4041 ± 0.0034 | 0.6161 ± 0.0037 |
| time_precision        | Normal sources / target scaler; block end | SMD      |         28 |       3 | 0.1785 ± 0.0078 | 0.7219 ± 0.0042 | 0.2323 ± 0.0055 | 0.8087 ± 0.0058 |
| time_precision        | Normal sources / target scaler; block end | SWAT     |          1 |       3 | 0.0780 ± 0.0002 | 0.2024 ± 0.0025 | 0.0824 ± 0.0002 | 0.2194 ± 0.0026 |
| uniform_prior         | Normal sources / target scaler; block end | PSM      |          1 |       3 | 0.3483 ± 0.0015 | 0.5602 ± 0.0009 | 0.4058 ± 0.0043 | 0.6167 ± 0.0007 |
| uniform_prior         | Normal sources / target scaler; block end | SMD      |         28 |       3 | 0.1773 ± 0.0095 | 0.7192 ± 0.0010 | 0.2320 ± 0.0064 | 0.8070 ± 0.0038 |
| uniform_prior         | Normal sources / target scaler; block end | SWAT     |          1 |       3 | 0.0778 ± 0.0003 | 0.2024 ± 0.0026 | 0.0823 ± 0.0002 | 0.2194 ± 0.0027 |

## Controlled records

Response rows average the six fixed lag/noise settings inside each seed. Local uses the known affected receiver only for this diagnostic. The deployed score always includes all variables.

| bank     | family   |   end | contrast             | unit   |   mean |    std |
|:---------|:---------|------:|:---------------------|:-------|-------:|-------:|
| archived | platform |   120 | propagated-clean     | local  | 0.9143 | 0.0403 |
| archived | platform |   120 | propagated-clean     | system | 0.9992 | 0.0013 |
| archived | platform |   120 | violation-clean      | local  | 0.9948 | 0.0047 |
| archived | platform |   120 | violation-clean      | system | 0.9999 | 0.0001 |
| archived | platform |   120 | violation-propagated | local  | 0.8896 | 0.0384 |
| archived | platform |   120 | violation-propagated | system | 0.6694 | 0.0226 |
| archived | platform |   191 | propagated-clean     | local  | 0.5792 | 0.0774 |
| archived | platform |   191 | propagated-clean     | system | 0.8444 | 0.1541 |
| archived | platform |   191 | violation-clean      | local  | 0.613  | 0.0899 |
| archived | platform |   191 | violation-clean      | system | 0.8524 | 0.1623 |
| archived | platform |   191 | violation-propagated | local  | 0.5424 | 0.0249 |
| archived | platform |   191 | violation-propagated | system | 0.5092 | 0.0141 |
| archived | response |   191 | delay-clean          | local  | 0.9506 | 0.0064 |
| archived | response |   191 | delay-clean          | system | 0.734  | 0.0099 |
| archived | response |   191 | delay-propagated     | local  | 0.4828 | 0.0164 |
| archived | response |   191 | delay-propagated     | system | 0.4861 | 0.0074 |
| archived | response |   191 | propagated-clean     | local  | 0.9451 | 0.0017 |
| archived | response |   191 | propagated-clean     | system | 0.7435 | 0.0057 |
| archived | response |   191 | weak-clean           | local  | 0.5181 | 0.0033 |
| archived | response |   191 | weak-clean           | system | 0.5058 | 0.0012 |
| new_draw | platform |   120 | propagated-clean     | local  | 0.9263 | 0.0241 |
| new_draw | platform |   120 | propagated-clean     | system | 0.9999 | 0.0001 |
| new_draw | platform |   120 | violation-clean      | local  | 0.988  | 0.0088 |
| new_draw | platform |   120 | violation-clean      | system | 1      | 0      |
| new_draw | platform |   120 | violation-propagated | local  | 0.7986 | 0.0581 |
| new_draw | platform |   120 | violation-propagated | system | 0.6279 | 0.0297 |
| new_draw | platform |   191 | propagated-clean     | local  | 0.6236 | 0.0382 |
| new_draw | platform |   191 | propagated-clean     | system | 0.8288 | 0.1558 |
| new_draw | platform |   191 | violation-clean      | local  | 0.5659 | 0.0786 |
| new_draw | platform |   191 | violation-clean      | system | 0.8216 | 0.1695 |
| new_draw | platform |   191 | violation-propagated | local  | 0.4472 | 0.0438 |
| new_draw | platform |   191 | violation-propagated | system | 0.4896 | 0.012  |
| new_draw | response |   191 | delay-clean          | local  | 0.9389 | 0.0098 |
| new_draw | response |   191 | delay-clean          | system | 0.7536 | 0.0071 |
| new_draw | response |   191 | delay-propagated     | local  | 0.5057 | 0.0116 |
| new_draw | response |   191 | delay-propagated     | system | 0.4972 | 0.0063 |
| new_draw | response |   191 | propagated-clean     | local  | 0.9355 | 0.0051 |
| new_draw | response |   191 | propagated-clean     | system | 0.7586 | 0.0043 |
| new_draw | response |   191 | weak-clean           | local  | 0.5132 | 0.0035 |
| new_draw | response |   191 | weak-clean           | system | 0.5046 | 0.0008 |
