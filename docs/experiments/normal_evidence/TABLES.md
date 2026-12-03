# Absolute and paired results

SMD metrics average machines within seed. Sample standard deviations describe three matched model seeds. External single runs have no seed SD. F is unavailable for 18 SMD machines. The support-eligible panel includes its own Z and U. All scores use raw metric units.

## table1

| model                  | rights                                                       | availability                                        | domain   |   entities |   seeds | AP              | ROC_AUC         | VUS_PR          | VUS_ROC         |
|:-----------------------|:-------------------------------------------------------------|:----------------------------------------------------|:---------|-----------:|--------:|:----------------|:----------------|:----------------|:----------------|
| CATCH                  | Target normal FIT and SELECT; FIT-only scaler                | Offline W192; score available at window end         | PSM      |          1 |       3 | 0.4373 ± 0.0084 | 0.6461 ± 0.0061 | 0.5276 ± 0.0087 | 0.6956 ± 0.0067 |
| DADA                   | Official checkpoint, target full normal training scaler only | Offline W100; score available at window end         | PSM      |          1 |       1 | 0.3966          | 0.6041          | 0.4405          | 0.6512          |
| LEFT                   | Target-normal FIT and SELECT with full normal-prefix scaler  | Offline W192; score available at window end         | PSM      |          1 |       1 | 0.5774          | 0.7754          | 0.5746          | 0.7849          |
| Level deviation        | No learned parameters; uses TimeRadar's target-normal scaler | Per timestamp                                       | PSM      |          1 |       1 | 0.4393          | 0.6537          | 0.4482          | 0.6555          |
| PCA                    | Target normal FIT-only scaler and PCA                        | Per timestamp                                       | PSM      |          1 |       1 | 0.5347          | 0.7920          | 0.5292          | 0.7657          |
| TimeRCD                | Official checkpoint, target FIT-only scaler                  | Offline W5000; score available at actual window end | PSM      |          1 |       1 | 0.3032          | 0.4765          | 0.3499          | 0.5323          |
| archived_local_ratio_Z | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | PSM      |          1 |       3 | 0.4179 ± 0.0074 | 0.6754 ± 0.0152 | 0.4499 ± 0.0046 | 0.6957 ± 0.0143 |
| official               | Official pretrained TimeRadar, target normal scaler only     | Causal at TimeRadar W100 endpoint                   | PSM      |          1 |       1 | 0.4941          | 0.7147          | 0.4624          | 0.6541          |
| persistence            | Normal source reference / target scaler                      | Last observation of eight-point block               | PSM      |          1 |       1 | 0.3917          | 0.6132          | 0.3705          | 0.5963          |
| protected_joint_NLL_Z  | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | PSM      |          1 |       3 | 0.4604 ± 0.0141 | 0.6570 ± 0.0056 | 0.4959 ± 0.0106 | 0.6861 ± 0.0036 |
| receiver_reference     | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | PSM      |          1 |       3 | 0.4326 ± 0.0121 | 0.6405 ± 0.0046 | 0.4599 ± 0.0103 | 0.6682 ± 0.0035 |
| CATCH                  | Target normal FIT and SELECT; FIT-only scaler                | Offline W192; score available at window end         | SMD      |         28 |       0 | nan             | nan             | nan             | nan             |
| DADA                   | Official checkpoint, target full normal training scaler only | Offline W100; score available at window end         | SMD      |         28 |       1 | 0.4152          | 0.8503          | 0.4756          | 0.8987          |
| LEFT                   | Target-normal FIT and SELECT with full normal-prefix scaler  | Offline W192; score available at window end         | SMD      |         28 |       1 | 0.4993          | 0.8776          | 0.5426          | 0.9173          |
| Level deviation        | No learned parameters; uses TimeRadar's target-normal scaler | Per timestamp                                       | SMD      |         28 |       1 | 0.4221          | 0.7899          | 0.4207          | 0.8544          |
| PCA                    | Target normal FIT-only scaler and PCA                        | Per timestamp                                       | SMD      |         28 |       0 | nan             | nan             | nan             | nan             |
| TimeRCD                | Official checkpoint, target FIT-only scaler                  | Offline W5000; score available at actual window end | SMD      |         28 |       1 | 0.4740          | 0.8592          | 0.5169          | 0.9094          |
| archived_local_ratio_Z | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | SMD      |         28 |       3 | 0.1822 ± 0.0104 | 0.7050 ± 0.0178 | 0.2248 ± 0.0109 | 0.7911 ± 0.0159 |
| official               | Official pretrained TimeRadar, target normal scaler only     | Causal at TimeRadar W100 endpoint                   | SMD      |         28 |       1 | 0.4450          | 0.8119          | 0.4674          | 0.8688          |
| persistence            | Normal source reference / target scaler                      | Last observation of eight-point block               | SMD      |         28 |       1 | 0.1732          | 0.7696          | 0.2142          | 0.8187          |
| protected_joint_NLL_Z  | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | SMD      |         28 |       3 | 0.2514 ± 0.0157 | 0.7986 ± 0.0083 | 0.3016 ± 0.0173 | 0.8570 ± 0.0082 |
| receiver_reference     | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | SMD      |         28 |       3 | 0.2886 ± 0.0197 | 0.7675 ± 0.0123 | 0.3035 ± 0.0202 | 0.8377 ± 0.0103 |
| CATCH                  | Target normal FIT and SELECT; FIT-only scaler                | Offline W192; score available at window end         | SWAT     |          1 |       0 | nan             | nan             | nan             | nan             |
| DADA                   | Official checkpoint, target full normal training scaler only | Offline W100; score available at window end         | SWAT     |          1 |       1 | 0.5078          | 0.7993          | 0.4349          | 0.7648          |
| LEFT                   | Target-normal FIT and SELECT with full normal-prefix scaler  | Offline W192; score available at window end         | SWAT     |          1 |       1 | 0.5439          | 0.8207          | 0.5347          | 0.8091          |
| Level deviation        | No learned parameters; uses TimeRadar's target-normal scaler | Per timestamp                                       | SWAT     |          1 |       1 | 0.7448          | 0.8316          | 0.4642          | 0.6438          |
| PCA                    | Target normal FIT-only scaler and PCA                        | Per timestamp                                       | SWAT     |          1 |       0 | nan             | nan             | nan             | nan             |
| TimeRCD                | Official checkpoint, target FIT-only scaler                  | Offline W5000; score available at actual window end | SWAT     |          1 |       1 | 0.2174          | 0.6765          | 0.2089          | 0.6409          |
| archived_local_ratio_Z | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | SWAT     |          1 |       3 | 0.1581 ± 0.0002 | 0.6275 ± 0.0043 | 0.1666 ± 0.0017 | 0.5705 ± 0.0060 |
| official               | Official pretrained TimeRadar, target normal scaler only     | Causal at TimeRadar W100 endpoint                   | SWAT     |          1 |       1 | 0.7342          | 0.8396          | 0.4755          | 0.6714          |
| persistence            | Normal source reference / target scaler                      | Last observation of eight-point block               | SWAT     |          1 |       1 | 0.7308          | 0.8280          | 0.6062          | 0.7639          |
| protected_joint_NLL_Z  | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | SWAT     |          1 |       3 | 0.6911 ± 0.0014 | 0.8095 ± 0.0006 | 0.5483 ± 0.0090 | 0.7027 ± 0.0028 |
| receiver_reference     | Normal TEP + HAI / existing target scaler                    | Eight-point block end                               | SWAT     |          1 |       3 | 0.7362 ± 0.0011 | 0.8332 ± 0.0010 | 0.6291 ± 0.0021 | 0.7640 ± 0.0014 |

## table2

| domain   | model          |   entities |   seeds | cohort           | rights                               | AP              | ROC_AUC         | VUS_PR          | VUS_ROC         |
|:---------|:---------------|-----------:|--------:|:-----------------|:-------------------------------------|:----------------|:----------------|:----------------|:----------------|
| PSM      | F              |          1 |       3 | support eligible | One event + normal support + replay  | 0.4685 ± 0.0176 | 0.6858 ± 0.0091 | 0.5078 ± 0.0142 | 0.7172 ± 0.0063 |
| PSM      | U              |          1 |       3 | all              | Mixed U-FIT + source replay          | 0.4684 ± 0.0193 | 0.6850 ± 0.0095 | 0.5084 ± 0.0162 | 0.7162 ± 0.0069 |
| PSM      | U              |          1 |       3 | support eligible | Mixed U-FIT + source replay          | 0.4684 ± 0.0193 | 0.6850 ± 0.0095 | 0.5084 ± 0.0162 | 0.7162 ± 0.0069 |
| PSM      | Z              |          1 |       3 | all              | Frozen source                        | 0.4683 ± 0.0197 | 0.6845 ± 0.0095 | 0.5089 ± 0.0168 | 0.7158 ± 0.0067 |
| PSM      | Z              |          1 |       3 | support eligible | Frozen source                        | 0.4683 ± 0.0197 | 0.6845 ± 0.0095 | 0.5089 ± 0.0168 | 0.7158 ± 0.0067 |
| PSM      | normal_support |          1 |       3 | support eligible | Normal support + replay              | 0.4667 ± 0.0199 | 0.6834 ± 0.0111 | 0.5062 ± 0.0166 | 0.7148 ± 0.0084 |
| PSM      | random_F       |          1 |       3 | support eligible | Random network + same support/replay | 0.3920 ± 0.0092 | 0.5980 ± 0.0129 | 0.3661 ± 0.0043 | 0.5424 ± 0.0036 |
| PSM      | replay         |          1 |       3 | all              | Mixed U-FIT + source replay          | 0.4661 ± 0.0209 | 0.6812 ± 0.0096 | 0.5066 ± 0.0185 | 0.7122 ± 0.0074 |
| PSM      | replay         |          1 |       3 | support eligible | Mixed U-FIT + source replay          | 0.4661 ± 0.0209 | 0.6812 ± 0.0096 | 0.5066 ± 0.0185 | 0.7122 ± 0.0074 |
| SMD      | F              |         10 |       3 | support eligible | One event + normal support + replay  | 0.3316 ± 0.0400 | 0.8104 ± 0.0047 | 0.3750 ± 0.0395 | 0.8783 ± 0.0012 |
| SMD      | U              |         28 |       3 | all              | Mixed U-FIT + source replay          | 0.2876 ± 0.0160 | 0.8054 ± 0.0021 | 0.3328 ± 0.0159 | 0.8645 ± 0.0031 |
| SMD      | U              |         10 |       3 | support eligible | Mixed U-FIT + source replay          | 0.3175 ± 0.0256 | 0.8143 ± 0.0027 | 0.3624 ± 0.0265 | 0.8812 ± 0.0011 |
| SMD      | Z              |         28 |       3 | all              | Frozen source                        | 0.2891 ± 0.0186 | 0.8004 ± 0.0014 | 0.3335 ± 0.0189 | 0.8603 ± 0.0023 |
| SMD      | Z              |         10 |       3 | support eligible | Frozen source                        | 0.3265 ± 0.0297 | 0.8121 ± 0.0046 | 0.3710 ± 0.0313 | 0.8797 ± 0.0014 |
| SMD      | normal_support |         10 |       3 | support eligible | Normal support + replay              | 0.3154 ± 0.0295 | 0.8123 ± 0.0038 | 0.3597 ± 0.0303 | 0.8797 ± 0.0013 |
| SMD      | random_F       |         10 |       3 | support eligible | Random network + same support/replay | 0.2235 ± 0.0071 | 0.7132 ± 0.0340 | 0.2473 ± 0.0050 | 0.7921 ± 0.0277 |
| SMD      | replay         |         28 |       3 | all              | Mixed U-FIT + source replay          | 0.2967 ± 0.0159 | 0.8078 ± 0.0015 | 0.3435 ± 0.0161 | 0.8668 ± 0.0028 |
| SMD      | replay         |         10 |       3 | support eligible | Mixed U-FIT + source replay          | 0.3300 ± 0.0247 | 0.8189 ± 0.0038 | 0.3757 ± 0.0261 | 0.8850 ± 0.0014 |
| SWAT     | F              |          1 |       3 | support eligible | One event + normal support + replay  | 0.7605 ± 0.0013 | 0.8441 ± 0.0005 | 0.6821 ± 0.0015 | 0.7790 ± 0.0001 |
| SWAT     | U              |          1 |       3 | all              | Mixed U-FIT + source replay          | 0.7604 ± 0.0009 | 0.8442 ± 0.0004 | 0.6820 ± 0.0015 | 0.7789 ± 0.0002 |
| SWAT     | U              |          1 |       3 | support eligible | Mixed U-FIT + source replay          | 0.7604 ± 0.0009 | 0.8442 ± 0.0004 | 0.6820 ± 0.0015 | 0.7789 ± 0.0002 |
| SWAT     | Z              |          1 |       3 | all              | Frozen source                        | 0.7603 ± 0.0010 | 0.8442 ± 0.0005 | 0.6821 ± 0.0014 | 0.7790 ± 0.0002 |
| SWAT     | Z              |          1 |       3 | support eligible | Frozen source                        | 0.7603 ± 0.0010 | 0.8442 ± 0.0005 | 0.6821 ± 0.0014 | 0.7790 ± 0.0002 |
| SWAT     | normal_support |          1 |       3 | support eligible | Normal support + replay              | 0.7605 ± 0.0012 | 0.8441 ± 0.0004 | 0.6821 ± 0.0015 | 0.7790 ± 0.0001 |
| SWAT     | random_F       |          1 |       3 | support eligible | Random network + same support/replay | 0.7910 ± 0.0006 | 0.8443 ± 0.0001 | 0.5469 ± 0.0511 | 0.6714 ± 0.0223 |
| SWAT     | replay         |          1 |       3 | all              | Mixed U-FIT + source replay          | 0.7600 ± 0.0011 | 0.8442 ± 0.0005 | 0.6820 ± 0.0015 | 0.7792 ± 0.0003 |
| SWAT     | replay         |          1 |       3 | support eligible | Mixed U-FIT + source replay          | 0.7600 ± 0.0011 | 0.8442 ± 0.0005 | 0.6820 ± 0.0015 | 0.7792 ± 0.0003 |

## table3

| domain   | model                        |   entities |   seeds | rights                               | availability          | AP              | ROC_AUC         | VUS_PR          | VUS_ROC         |
|:---------|:-----------------------------|-----------:|--------:|:-------------------------------------|:----------------------|:----------------|:----------------|:----------------|:----------------|
| PSM      | joint NLL, FP64 diagnostic   |          1 |       3 | Frozen source parent / target scaler | Eight-point block end | 0.4604 ± 0.0141 | 0.6570 ± 0.0056 | 0.4959 ± 0.0106 | 0.6861 ± 0.0036 |
| PSM      | local ratio, FP64 diagnostic |          1 |       3 | Frozen source parent / target scaler | Eight-point block end | 0.4179 ± 0.0074 | 0.6754 ± 0.0152 | 0.4499 ± 0.0046 | 0.6957 ± 0.0143 |
| PSM      | posterior total energy       |          1 |       3 | Frozen source parent / target scaler | Eight-point block end | 0.4137 ± 0.0422 | 0.6382 ± 0.0204 | 0.4458 ± 0.0422 | 0.6676 ± 0.0197 |
| SMD      | joint NLL, FP64 diagnostic   |         28 |       3 | Frozen source parent / target scaler | Eight-point block end | 0.2514 ± 0.0157 | 0.7986 ± 0.0083 | 0.3016 ± 0.0173 | 0.8570 ± 0.0082 |
| SMD      | local ratio, FP64 diagnostic |         28 |       3 | Frozen source parent / target scaler | Eight-point block end | 0.1822 ± 0.0104 | 0.7050 ± 0.0178 | 0.2248 ± 0.0109 | 0.7911 ± 0.0159 |
| SMD      | posterior total energy       |         28 |       3 | Frozen source parent / target scaler | Eight-point block end | 0.2269 ± 0.0179 | 0.7305 ± 0.0150 | 0.2716 ± 0.0191 | 0.8115 ± 0.0121 |
| SWAT     | joint NLL, FP64 diagnostic   |          1 |       3 | Frozen source parent / target scaler | Eight-point block end | 0.6911 ± 0.0014 | 0.8095 ± 0.0006 | 0.5483 ± 0.0090 | 0.7027 ± 0.0028 |
| SWAT     | local ratio, FP64 diagnostic |          1 |       3 | Frozen source parent / target scaler | Eight-point block end | 0.1579 ± 0.0003 | 0.6275 ± 0.0043 | 0.1666 ± 0.0017 | 0.5705 ± 0.0060 |
| SWAT     | posterior total energy       |          1 |       3 | Frozen source parent / target scaler | Eight-point block end | 0.6925 ± 0.0016 | 0.8097 ± 0.0013 | 0.5549 ± 0.0082 | 0.7213 ± 0.0082 |

## paired

| domain   | model                  |   entities |   seeds | cohort           | AP               | ROC_AUC          | VUS_PR           | VUS_ROC          |
|:---------|:-----------------------|-----------:|--------:|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|
| PSM      | F minus Z              |          1 |       3 | support eligible | 0.0002 ± 0.0023  | 0.0013 ± 0.0004  | -0.0011 ± 0.0027 | 0.0014 ± 0.0004  |
| PSM      | F minus normal_support |          1 |       3 | support eligible | 0.0018 ± 0.0023  | 0.0024 ± 0.0021  | 0.0016 ± 0.0024  | 0.0024 ± 0.0022  |
| PSM      | F minus random_F       |          1 |       3 | support eligible | 0.0765 ± 0.0257  | 0.0878 ± 0.0198  | 0.1417 ± 0.0182  | 0.1748 ± 0.0097  |
| PSM      | U minus Z              |          1 |       3 | all              | 0.0001 ± 0.0009  | 0.0004 ± 0.0011  | -0.0005 ± 0.0011 | 0.0004 ± 0.0011  |
| PSM      | U minus Z              |          1 |       3 | support eligible | 0.0001 ± 0.0009  | 0.0004 ± 0.0011  | -0.0005 ± 0.0011 | 0.0004 ± 0.0011  |
| PSM      | U minus replay         |          1 |       3 | all              | 0.0023 ± 0.0017  | 0.0038 ± 0.0001  | 0.0018 ± 0.0024  | 0.0040 ± 0.0004  |
| PSM      | U minus replay         |          1 |       3 | support eligible | 0.0023 ± 0.0017  | 0.0038 ± 0.0001  | 0.0018 ± 0.0024  | 0.0040 ± 0.0004  |
| PSM      | normal_support minus Z |          1 |       3 | support eligible | -0.0016 ± 0.0009 | -0.0011 ± 0.0017 | -0.0027 ± 0.0013 | -0.0010 ± 0.0018 |
| PSM      | replay minus Z         |          1 |       3 | all              | -0.0022 ± 0.0012 | -0.0033 ± 0.0010 | -0.0023 ± 0.0018 | -0.0036 ± 0.0013 |
| PSM      | replay minus Z         |          1 |       3 | support eligible | -0.0022 ± 0.0012 | -0.0033 ± 0.0010 | -0.0023 ± 0.0018 | -0.0036 ± 0.0013 |
| SMD      | F minus Z              |         10 |       3 | support eligible | 0.0052 ± 0.0103  | -0.0016 ± 0.0001 | 0.0039 ± 0.0082  | -0.0014 ± 0.0003 |
| SMD      | F minus normal_support |         10 |       3 | support eligible | 0.0162 ± 0.0106  | -0.0019 ± 0.0017 | 0.0152 ± 0.0092  | -0.0014 ± 0.0012 |
| SMD      | F minus random_F       |         10 |       3 | support eligible | 0.1081 ± 0.0400  | 0.0972 ± 0.0294  | 0.1277 ± 0.0400  | 0.0862 ± 0.0266  |
| SMD      | U minus Z              |         28 |       3 | all              | -0.0015 ± 0.0030 | 0.0051 ± 0.0008  | -0.0007 ± 0.0033 | 0.0042 ± 0.0008  |
| SMD      | U minus Z              |         10 |       3 | support eligible | -0.0090 ± 0.0044 | 0.0022 ± 0.0024  | -0.0087 ± 0.0049 | 0.0014 ± 0.0017  |
| SMD      | U minus replay         |         28 |       3 | all              | -0.0090 ± 0.0007 | -0.0024 ± 0.0006 | -0.0107 ± 0.0009 | -0.0023 ± 0.0004 |
| SMD      | U minus replay         |         10 |       3 | support eligible | -0.0124 ± 0.0008 | -0.0046 ± 0.0015 | -0.0134 ± 0.0004 | -0.0039 ± 0.0014 |
| SMD      | normal_support minus Z |         10 |       3 | support eligible | -0.0111 ± 0.0009 | 0.0002 ± 0.0017  | -0.0113 ± 0.0013 | -0.0001 ± 0.0015 |
| SMD      | replay minus Z         |         28 |       3 | all              | 0.0076 ± 0.0027  | 0.0075 ± 0.0004  | 0.0100 ± 0.0028  | 0.0065 ± 0.0004  |
| SMD      | replay minus Z         |         10 |       3 | support eligible | 0.0035 ± 0.0052  | 0.0068 ± 0.0009  | 0.0047 ± 0.0053  | 0.0053 ± 0.0005  |
| SWAT     | F minus Z              |          1 |       3 | support eligible | 0.0003 ± 0.0003  | -0.0001 ± 0.0002 | -0.0000 ± 0.0001 | -0.0001 ± 0.0002 |
| SWAT     | F minus normal_support |          1 |       3 | support eligible | -0.0000 ± 0.0001 | 0.0000 ± 0.0001  | -0.0000 ± 0.0000 | -0.0000 ± 0.0000 |
| SWAT     | F minus random_F       |          1 |       3 | support eligible | -0.0305 ± 0.0013 | -0.0002 ± 0.0006 | 0.1351 ± 0.0517  | 0.1076 ± 0.0223  |
| SWAT     | U minus Z              |          1 |       3 | all              | 0.0001 ± 0.0000  | -0.0000 ± 0.0001 | -0.0000 ± 0.0001 | -0.0001 ± 0.0001 |
| SWAT     | U minus Z              |          1 |       3 | support eligible | 0.0001 ± 0.0000  | -0.0000 ± 0.0001 | -0.0000 ± 0.0001 | -0.0001 ± 0.0001 |
| SWAT     | U minus replay         |          1 |       3 | all              | 0.0004 ± 0.0001  | -0.0000 ± 0.0001 | 0.0000 ± 0.0001  | -0.0002 ± 0.0002 |
| SWAT     | U minus replay         |          1 |       3 | support eligible | 0.0004 ± 0.0001  | -0.0000 ± 0.0001 | 0.0000 ± 0.0001  | -0.0002 ± 0.0002 |
| SWAT     | normal_support minus Z |          1 |       3 | support eligible | 0.0003 ± 0.0002  | -0.0002 ± 0.0001 | 0.0000 ± 0.0001  | -0.0001 ± 0.0002 |
| SWAT     | replay minus Z         |          1 |       3 | all              | -0.0003 ± 0.0001 | -0.0000 ± 0.0000 | -0.0000 ± 0.0001 | 0.0001 ± 0.0002  |
| SWAT     | replay minus Z         |          1 |       3 | support eligible | -0.0003 ± 0.0001 | -0.0000 ± 0.0000 | -0.0000 ± 0.0001 | 0.0001 ± 0.0002  |

## System mechanisms

Six lag/noise cells have equal weight within seed. Platform endpoints use their own contrasts. Higher scores for lawful versus clean indicate sensitivity to the lawful change.

| family   | contrast             |   end | bank     | score          |   mean |    std |
|:---------|:---------------------|------:|:---------|:---------------|-------:|-------:|
| platform | propagated-clean     |   120 | archived | energy         | 0.6984 | 0.086  |
| platform | propagated-clean     |   120 | archived | nll            | 0.9853 | 0.0151 |
| platform | propagated-clean     |   120 | archived | no_peer_energy | 0.4133 | 0.1747 |
| platform | propagated-clean     |   120 | archived | no_peer_nll    | 0.968  | 0.0311 |
| platform | propagated-clean     |   120 | archived | no_peer_ratio  | 0.2784 | 0.0713 |
| platform | propagated-clean     |   120 | archived | ratio          | 0.6164 | 0.077  |
| platform | propagated-clean     |   120 | new_draw | energy         | 0.7113 | 0.094  |
| platform | propagated-clean     |   120 | new_draw | nll            | 0.9856 | 0.0144 |
| platform | propagated-clean     |   120 | new_draw | no_peer_energy | 0.4559 | 0.1661 |
| platform | propagated-clean     |   120 | new_draw | no_peer_nll    | 0.9746 | 0.0273 |
| platform | propagated-clean     |   120 | new_draw | no_peer_ratio  | 0.2814 | 0.0721 |
| platform | propagated-clean     |   120 | new_draw | ratio          | 0.6326 | 0.0869 |
| platform | propagated-clean     |   191 | archived | energy         | 0.9918 | 0.0083 |
| platform | propagated-clean     |   191 | archived | nll            | 0.9992 | 0.0013 |
| platform | propagated-clean     |   191 | archived | no_peer_energy | 0.9824 | 0.0221 |
| platform | propagated-clean     |   191 | archived | no_peer_nll    | 0.9984 | 0.0026 |
| platform | propagated-clean     |   191 | archived | no_peer_ratio  | 0.7662 | 0.1272 |
| platform | propagated-clean     |   191 | archived | ratio          | 0.9769 | 0.0162 |
| platform | propagated-clean     |   191 | new_draw | energy         | 0.9933 | 0.0059 |
| platform | propagated-clean     |   191 | new_draw | nll            | 0.9972 | 0.0045 |
| platform | propagated-clean     |   191 | new_draw | no_peer_energy | 0.9674 | 0.0426 |
| platform | propagated-clean     |   191 | new_draw | no_peer_nll    | 0.9982 | 0.0023 |
| platform | propagated-clean     |   191 | new_draw | no_peer_ratio  | 0.749  | 0.142  |
| platform | propagated-clean     |   191 | new_draw | ratio          | 0.9561 | 0.0359 |
| platform | violation-propagated |   120 | archived | energy         | 0.6001 | 0.0196 |
| platform | violation-propagated |   120 | archived | nll            | 0.8209 | 0.0303 |
| platform | violation-propagated |   120 | archived | no_peer_energy | 0.4507 | 0.0798 |
| platform | violation-propagated |   120 | archived | no_peer_nll    | 0.5539 | 0.005  |
| platform | violation-propagated |   120 | archived | no_peer_ratio  | 0.5369 | 0.0386 |
| platform | violation-propagated |   120 | archived | ratio          | 0.5663 | 0.0204 |
| platform | violation-propagated |   120 | new_draw | energy         | 0.5922 | 0.0072 |
| platform | violation-propagated |   120 | new_draw | nll            | 0.8068 | 0.029  |
| platform | violation-propagated |   120 | new_draw | no_peer_energy | 0.3959 | 0.0768 |
| platform | violation-propagated |   120 | new_draw | no_peer_nll    | 0.5414 | 0.0055 |
| platform | violation-propagated |   120 | new_draw | no_peer_ratio  | 0.5141 | 0.0406 |
| platform | violation-propagated |   120 | new_draw | ratio          | 0.5698 | 0.0123 |
| platform | violation-propagated |   191 | archived | energy         | 0.5992 | 0.3253 |
| platform | violation-propagated |   191 | archived | nll            | 0.9489 | 0.0139 |
| platform | violation-propagated |   191 | archived | no_peer_energy | 0.5425 | 0.015  |
| platform | violation-propagated |   191 | archived | no_peer_nll    | 0.5458 | 0.0153 |
| platform | violation-propagated |   191 | archived | no_peer_ratio  | 0.5299 | 0.0115 |
| platform | violation-propagated |   191 | archived | ratio          | 0.6748 | 0.1638 |
| platform | violation-propagated |   191 | new_draw | energy         | 0.5868 | 0.2894 |
| platform | violation-propagated |   191 | new_draw | nll            | 0.9444 | 0.0156 |
| platform | violation-propagated |   191 | new_draw | no_peer_energy | 0.5194 | 0.0168 |
| platform | violation-propagated |   191 | new_draw | no_peer_nll    | 0.5217 | 0.0142 |
| platform | violation-propagated |   191 | new_draw | no_peer_ratio  | 0.5197 | 0.0113 |
| platform | violation-propagated |   191 | new_draw | ratio          | 0.7101 | 0.1458 |
| response | delay-propagated     |   191 | archived | energy         | 0.6169 | 0.0444 |
| response | delay-propagated     |   191 | archived | nll            | 0.6311 | 0.039  |
| response | delay-propagated     |   191 | archived | no_peer_energy | 0.466  | 0.0015 |
| response | delay-propagated     |   191 | archived | no_peer_nll    | 0.4735 | 0.0016 |
| response | delay-propagated     |   191 | archived | no_peer_ratio  | 0.4467 | 0.003  |
| response | delay-propagated     |   191 | archived | ratio          | 0.6256 | 0.0309 |
| response | delay-propagated     |   191 | new_draw | energy         | 0.6364 | 0.0499 |
| response | delay-propagated     |   191 | new_draw | nll            | 0.6555 | 0.041  |
| response | delay-propagated     |   191 | new_draw | no_peer_energy | 0.4719 | 0.0028 |
| response | delay-propagated     |   191 | new_draw | no_peer_nll    | 0.4809 | 0.0006 |
| response | delay-propagated     |   191 | new_draw | no_peer_ratio  | 0.4618 | 0.0043 |
| response | delay-propagated     |   191 | new_draw | ratio          | 0.6537 | 0.0386 |
| response | weak-clean           |   191 | archived | energy         | 0.5033 | 0.0013 |
| response | weak-clean           |   191 | archived | nll            | 0.5031 | 0.001  |
| response | weak-clean           |   191 | archived | no_peer_energy | 0.5026 | 0.0012 |
| response | weak-clean           |   191 | archived | no_peer_nll    | 0.5027 | 0.0013 |
| response | weak-clean           |   191 | archived | no_peer_ratio  | 0.5024 | 0.0012 |
| response | weak-clean           |   191 | archived | ratio          | 0.5017 | 0.001  |
| response | weak-clean           |   191 | new_draw | energy         | 0.5032 | 0.0023 |
| response | weak-clean           |   191 | new_draw | nll            | 0.5032 | 0.0019 |
| response | weak-clean           |   191 | new_draw | no_peer_energy | 0.5019 | 0.0013 |
| response | weak-clean           |   191 | new_draw | no_peer_nll    | 0.502  | 0.0017 |
| response | weak-clean           |   191 | new_draw | no_peer_ratio  | 0.5012 | 0.001  |
| response | weak-clean           |   191 | new_draw | ratio          | 0.5018 | 0.0019 |
