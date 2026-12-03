# Normal response adaptation

All results use original permissions and axes. Public Z and public comparators are reused unchanged. SMD is averaged within seed before the sample SD is calculated. Normal FIT training is a separate permission. Eighteen SMD devices have unavailable F.

## public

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

## target

| domain   | model              |   entities |   seeds | cohort           | rights                                            | permissions                  | AP              | ROC_AUC         | VUS_PR          | VUS_ROC         |
|:---------|:-------------------|-----------:|--------:|:-----------------|:--------------------------------------------------|:-----------------------------|:----------------|:----------------|:----------------|:----------------|
| PSM      | N                  |          1 |       3 | all              | Known-normal target FIT + source replay           | level/response + calibration | 0.4845 ± 0.0217 | 0.6929 ± 0.0133 | 0.5242 ± 0.0184 | 0.7243 ± 0.0115 |
| PSM      | U                  |          1 |       3 | all              | Mixed U-FIT robust + source replay                | level/response + calibration | 0.4667 ± 0.0202 | 0.6790 ± 0.0136 | 0.5065 ± 0.0168 | 0.7102 ± 0.0116 |
| PSM      | Z                  |          1 |       3 | all              | Frozen TEP + HAI                                  | frozen                       | 0.4683 ± 0.0197 | 0.6845 ± 0.0095 | 0.5089 ± 0.0168 | 0.7158 ± 0.0067 |
| PSM      | cal_U              |          1 |       3 | all              | Mixed U-FIT robust + source replay                | calibration                  | 0.4684 ± 0.0193 | 0.6850 ± 0.0095 | 0.5084 ± 0.0162 | 0.7162 ± 0.0069 |
| PSM      | cal_replay         |          1 |       3 | all              | Mixed U-FIT ordinary + source replay              | calibration                  | 0.4661 ± 0.0209 | 0.6812 ± 0.0096 | 0.5066 ± 0.0185 | 0.7122 ± 0.0074 |
| PSM      | replay             |          1 |       3 | all              | Mixed U-FIT ordinary + source replay              | level/response + calibration | 0.4652 ± 0.0223 | 0.6759 ± 0.0139 | 0.5053 ± 0.0192 | 0.7069 ± 0.0118 |
| SMD      | N                  |         28 |       3 | all              | Known-normal target FIT + source replay           | level/response + calibration | 0.3071 ± 0.0181 | 0.8104 ± 0.0029 | 0.3542 ± 0.0173 | 0.8693 ± 0.0029 |
| SMD      | U                  |         28 |       3 | all              | Mixed U-FIT robust + source replay                | level/response + calibration | 0.2925 ± 0.0179 | 0.8104 ± 0.0030 | 0.3386 ± 0.0180 | 0.8678 ± 0.0034 |
| SMD      | Z                  |         28 |       3 | all              | Frozen TEP + HAI                                  | frozen                       | 0.2891 ± 0.0186 | 0.8004 ± 0.0014 | 0.3335 ± 0.0189 | 0.8603 ± 0.0023 |
| SMD      | cal_U              |         28 |       3 | all              | Mixed U-FIT robust + source replay                | calibration                  | 0.2876 ± 0.0160 | 0.8054 ± 0.0021 | 0.3328 ± 0.0159 | 0.8645 ± 0.0031 |
| SMD      | cal_replay         |         28 |       3 | all              | Mixed U-FIT ordinary + source replay              | calibration                  | 0.2967 ± 0.0159 | 0.8078 ± 0.0015 | 0.3435 ± 0.0161 | 0.8668 ± 0.0028 |
| SMD      | replay             |         28 |       3 | all              | Mixed U-FIT ordinary + source replay              | level/response + calibration | 0.3018 ± 0.0179 | 0.8134 ± 0.0028 | 0.3495 ± 0.0176 | 0.8706 ± 0.0033 |
| SWAT     | N                  |          1 |       3 | all              | Known-normal target FIT + source replay           | level/response + calibration | 0.7597 ± 0.0015 | 0.8441 ± 0.0005 | 0.6817 ± 0.0015 | 0.7787 ± 0.0001 |
| SWAT     | U                  |          1 |       3 | all              | Mixed U-FIT robust + source replay                | level/response + calibration | 0.7594 ± 0.0017 | 0.8439 ± 0.0006 | 0.6813 ± 0.0019 | 0.7781 ± 0.0006 |
| SWAT     | Z                  |          1 |       3 | all              | Frozen TEP + HAI                                  | frozen                       | 0.7603 ± 0.0010 | 0.8442 ± 0.0005 | 0.6821 ± 0.0014 | 0.7790 ± 0.0002 |
| SWAT     | cal_U              |          1 |       3 | all              | Mixed U-FIT robust + source replay                | calibration                  | 0.7604 ± 0.0009 | 0.8442 ± 0.0004 | 0.6820 ± 0.0015 | 0.7789 ± 0.0002 |
| SWAT     | cal_replay         |          1 |       3 | all              | Mixed U-FIT ordinary + source replay              | calibration                  | 0.7600 ± 0.0011 | 0.8442 ± 0.0005 | 0.6820 ± 0.0015 | 0.7792 ± 0.0003 |
| SWAT     | replay             |          1 |       3 | all              | Mixed U-FIT ordinary + source replay              | level/response + calibration | 0.7581 ± 0.0022 | 0.8438 ± 0.0006 | 0.6807 ± 0.0014 | 0.7779 ± 0.0003 |
| PSM      | F                  |          1 |       3 | support eligible | One event + normal support + source replay        | level/response + calibration | 0.4474 ± 0.0216 | 0.6651 ± 0.0136 | 0.4880 ± 0.0191 | 0.6976 ± 0.0113 |
| PSM      | N                  |          1 |       3 | support eligible | Known-normal target FIT + source replay           | level/response + calibration | 0.4845 ± 0.0217 | 0.6929 ± 0.0133 | 0.5242 ± 0.0184 | 0.7243 ± 0.0115 |
| PSM      | U                  |          1 |       3 | support eligible | Mixed U-FIT robust + source replay                | level/response + calibration | 0.4667 ± 0.0202 | 0.6790 ± 0.0136 | 0.5065 ± 0.0168 | 0.7102 ± 0.0116 |
| PSM      | Z                  |          1 |       3 | support eligible | Frozen TEP + HAI                                  | frozen                       | 0.4683 ± 0.0197 | 0.6845 ± 0.0095 | 0.5089 ± 0.0168 | 0.7158 ± 0.0067 |
| PSM      | cal_F              |          1 |       3 | support eligible | One event + normal support + source replay        | calibration                  | 0.4685 ± 0.0176 | 0.6858 ± 0.0091 | 0.5078 ± 0.0142 | 0.7172 ± 0.0063 |
| PSM      | cal_U              |          1 |       3 | support eligible | Mixed U-FIT robust + source replay                | calibration                  | 0.4684 ± 0.0193 | 0.6850 ± 0.0095 | 0.5084 ± 0.0162 | 0.7162 ± 0.0069 |
| PSM      | cal_normal_support |          1 |       3 | support eligible | Normal support + source replay                    | calibration                  | 0.4667 ± 0.0199 | 0.6834 ± 0.0111 | 0.5062 ± 0.0166 | 0.7148 ± 0.0084 |
| PSM      | cal_random_F       |          1 |       3 | support eligible | Same event/support + source replay, random parent | calibration                  | 0.3920 ± 0.0092 | 0.5980 ± 0.0129 | 0.3661 ± 0.0043 | 0.5424 ± 0.0036 |
| PSM      | cal_replay         |          1 |       3 | support eligible | Mixed U-FIT ordinary + source replay              | calibration                  | 0.4661 ± 0.0209 | 0.6812 ± 0.0096 | 0.5066 ± 0.0185 | 0.7122 ± 0.0074 |
| PSM      | normal_support     |          1 |       3 | support eligible | Normal support + source replay                    | level/response + calibration | 0.4580 ± 0.0203 | 0.6684 ± 0.0137 | 0.4986 ± 0.0168 | 0.7006 ± 0.0112 |
| PSM      | random_F           |          1 |       3 | support eligible | Same event/support + source replay, random parent | level/response + calibration | 0.3881 ± 0.0041 | 0.5965 ± 0.0018 | 0.3644 ± 0.0029 | 0.5334 ± 0.0061 |
| PSM      | replay             |          1 |       3 | support eligible | Mixed U-FIT ordinary + source replay              | level/response + calibration | 0.4652 ± 0.0223 | 0.6759 ± 0.0139 | 0.5053 ± 0.0192 | 0.7069 ± 0.0118 |
| SMD      | F                  |         10 |       3 | support eligible | One event + normal support + source replay        | level/response + calibration | 0.3446 ± 0.0354 | 0.8193 ± 0.0074 | 0.3891 ± 0.0352 | 0.8849 ± 0.0032 |
| SMD      | N                  |         10 |       3 | support eligible | Known-normal target FIT + source replay           | level/response + calibration | 0.3561 ± 0.0271 | 0.8206 ± 0.0091 | 0.4014 ± 0.0252 | 0.8874 ± 0.0050 |
| SMD      | U                  |         10 |       3 | support eligible | Mixed U-FIT robust + source replay                | level/response + calibration | 0.3273 ± 0.0294 | 0.8200 ± 0.0057 | 0.3734 ± 0.0303 | 0.8852 ± 0.0034 |
| SMD      | Z                  |         10 |       3 | support eligible | Frozen TEP + HAI                                  | frozen                       | 0.3265 ± 0.0297 | 0.8121 ± 0.0046 | 0.3710 ± 0.0313 | 0.8797 ± 0.0014 |
| SMD      | cal_F              |         10 |       3 | support eligible | One event + normal support + source replay        | calibration                  | 0.3316 ± 0.0400 | 0.8104 ± 0.0047 | 0.3750 ± 0.0395 | 0.8783 ± 0.0012 |
| SMD      | cal_U              |         10 |       3 | support eligible | Mixed U-FIT robust + source replay                | calibration                  | 0.3175 ± 0.0256 | 0.8143 ± 0.0027 | 0.3624 ± 0.0265 | 0.8812 ± 0.0011 |
| SMD      | cal_normal_support |         10 |       3 | support eligible | Normal support + source replay                    | calibration                  | 0.3154 ± 0.0295 | 0.8123 ± 0.0038 | 0.3597 ± 0.0303 | 0.8797 ± 0.0013 |
| SMD      | cal_random_F       |         10 |       3 | support eligible | Same event/support + source replay, random parent | calibration                  | 0.2235 ± 0.0071 | 0.7132 ± 0.0340 | 0.2473 ± 0.0050 | 0.7921 ± 0.0277 |
| SMD      | cal_replay         |         10 |       3 | support eligible | Mixed U-FIT ordinary + source replay              | calibration                  | 0.3300 ± 0.0247 | 0.8189 ± 0.0038 | 0.3757 ± 0.0261 | 0.8850 ± 0.0014 |
| SMD      | normal_support     |         10 |       3 | support eligible | Normal support + source replay                    | level/response + calibration | 0.3219 ± 0.0280 | 0.8176 ± 0.0053 | 0.3679 ± 0.0290 | 0.8829 ± 0.0021 |
| SMD      | random_F           |         10 |       3 | support eligible | Same event/support + source replay, random parent | level/response + calibration | 0.2279 ± 0.0077 | 0.7059 ± 0.0258 | 0.2510 ± 0.0086 | 0.7865 ± 0.0220 |
| SMD      | replay             |         10 |       3 | support eligible | Mixed U-FIT ordinary + source replay              | level/response + calibration | 0.3407 ± 0.0285 | 0.8255 ± 0.0069 | 0.3874 ± 0.0279 | 0.8894 ± 0.0037 |
| SWAT     | F                  |          1 |       3 | support eligible | One event + normal support + source replay        | level/response + calibration | 0.7586 ± 0.0020 | 0.8438 ± 0.0006 | 0.6810 ± 0.0022 | 0.7782 ± 0.0008 |
| SWAT     | N                  |          1 |       3 | support eligible | Known-normal target FIT + source replay           | level/response + calibration | 0.7597 ± 0.0015 | 0.8441 ± 0.0005 | 0.6817 ± 0.0015 | 0.7787 ± 0.0001 |
| SWAT     | U                  |          1 |       3 | support eligible | Mixed U-FIT robust + source replay                | level/response + calibration | 0.7594 ± 0.0017 | 0.8439 ± 0.0006 | 0.6813 ± 0.0019 | 0.7781 ± 0.0006 |
| SWAT     | Z                  |          1 |       3 | support eligible | Frozen TEP + HAI                                  | frozen                       | 0.7603 ± 0.0010 | 0.8442 ± 0.0005 | 0.6821 ± 0.0014 | 0.7790 ± 0.0002 |
| SWAT     | cal_F              |          1 |       3 | support eligible | One event + normal support + source replay        | calibration                  | 0.7605 ± 0.0013 | 0.8441 ± 0.0005 | 0.6821 ± 0.0015 | 0.7790 ± 0.0001 |
| SWAT     | cal_U              |          1 |       3 | support eligible | Mixed U-FIT robust + source replay                | calibration                  | 0.7604 ± 0.0009 | 0.8442 ± 0.0004 | 0.6820 ± 0.0015 | 0.7789 ± 0.0002 |
| SWAT     | cal_normal_support |          1 |       3 | support eligible | Normal support + source replay                    | calibration                  | 0.7605 ± 0.0012 | 0.8441 ± 0.0004 | 0.6821 ± 0.0015 | 0.7790 ± 0.0001 |
| SWAT     | cal_random_F       |          1 |       3 | support eligible | Same event/support + source replay, random parent | calibration                  | 0.7910 ± 0.0006 | 0.8443 ± 0.0001 | 0.5469 ± 0.0511 | 0.6714 ± 0.0223 |
| SWAT     | cal_replay         |          1 |       3 | support eligible | Mixed U-FIT ordinary + source replay              | calibration                  | 0.7600 ± 0.0011 | 0.8442 ± 0.0005 | 0.6820 ± 0.0015 | 0.7792 ± 0.0003 |
| SWAT     | normal_support     |          1 |       3 | support eligible | Normal support + source replay                    | level/response + calibration | 0.7584 ± 0.0027 | 0.8436 ± 0.0007 | 0.6806 ± 0.0023 | 0.7776 ± 0.0005 |
| SWAT     | random_F           |          1 |       3 | support eligible | Same event/support + source replay, random parent | level/response + calibration | 0.7905 ± 0.0006 | 0.8421 ± 0.0003 | 0.5437 ± 0.0518 | 0.6728 ± 0.0249 |
| SWAT     | replay             |          1 |       3 | support eligible | Mixed U-FIT ordinary + source replay              | level/response + calibration | 0.7581 ± 0.0022 | 0.8438 ± 0.0006 | 0.6807 ± 0.0014 | 0.7779 ± 0.0003 |

## paired

| domain   | model                                   |   entities |   seeds | cohort           | AP               | ROC_AUC          | VUS_PR           | VUS_ROC          |
|:---------|:----------------------------------------|-----------:|--------:|:-----------------|:-----------------|:-----------------|:-----------------|:-----------------|
| PSM      | U minus Z                               |          1 |       3 | all              | -0.0016 ± 0.0015 | -0.0055 ± 0.0050 | -0.0024 ± 0.0016 | -0.0056 ± 0.0055 |
| SMD      | U minus Z                               |         28 |       3 | all              | 0.0033 ± 0.0042  | 0.0100 ± 0.0019  | 0.0051 ± 0.0051  | 0.0076 ± 0.0018  |
| SWAT     | U minus Z                               |          1 |       3 | all              | -0.0009 ± 0.0008 | -0.0003 ± 0.0001 | -0.0008 ± 0.0005 | -0.0010 ± 0.0007 |
| PSM      | replay minus Z                          |          1 |       3 | all              | -0.0031 ± 0.0027 | -0.0086 ± 0.0052 | -0.0036 ± 0.0026 | -0.0090 ± 0.0055 |
| SMD      | replay minus Z                          |         28 |       3 | all              | 0.0127 ± 0.0035  | 0.0130 ± 0.0019  | 0.0160 ± 0.0045  | 0.0103 ± 0.0016  |
| SWAT     | replay minus Z                          |          1 |       3 | all              | -0.0021 ± 0.0015 | -0.0005 ± 0.0002 | -0.0014 ± 0.0006 | -0.0012 ± 0.0000 |
| PSM      | N minus Z                               |          1 |       3 | all              | 0.0162 ± 0.0038  | 0.0084 ± 0.0040  | 0.0153 ± 0.0036  | 0.0085 ± 0.0049  |
| SMD      | N minus Z                               |         28 |       3 | all              | 0.0180 ± 0.0034  | 0.0100 ± 0.0025  | 0.0207 ± 0.0053  | 0.0090 ± 0.0017  |
| SWAT     | N minus Z                               |          1 |       3 | all              | -0.0006 ± 0.0006 | -0.0001 ± 0.0001 | -0.0003 ± 0.0003 | -0.0004 ± 0.0002 |
| PSM      | U minus cal_U                           |          1 |       3 | all              | -0.0017 ± 0.0010 | -0.0059 ± 0.0044 | -0.0019 ± 0.0008 | -0.0060 ± 0.0048 |
| SMD      | U minus cal_U                           |         28 |       3 | all              | 0.0048 ± 0.0031  | 0.0050 ± 0.0019  | 0.0058 ± 0.0038  | 0.0034 ± 0.0014  |
| SWAT     | U minus cal_U                           |          1 |       3 | all              | -0.0010 ± 0.0008 | -0.0003 ± 0.0002 | -0.0008 ± 0.0005 | -0.0009 ± 0.0006 |
| PSM      | replay minus cal_replay                 |          1 |       3 | all              | -0.0010 ± 0.0014 | -0.0053 ± 0.0046 | -0.0013 ± 0.0008 | -0.0053 ± 0.0045 |
| SMD      | replay minus cal_replay                 |         28 |       3 | all              | 0.0051 ± 0.0032  | 0.0055 ± 0.0022  | 0.0060 ± 0.0038  | 0.0038 ± 0.0015  |
| SWAT     | replay minus cal_replay                 |          1 |       3 | all              | -0.0019 ± 0.0015 | -0.0005 ± 0.0003 | -0.0013 ± 0.0006 | -0.0013 ± 0.0002 |
| PSM      | U minus replay                          |          1 |       3 | all              | 0.0015 ± 0.0022  | 0.0031 ± 0.0003  | 0.0011 ± 0.0026  | 0.0033 ± 0.0005  |
| SMD      | U minus replay                          |         28 |       3 | all              | -0.0093 ± 0.0007 | -0.0029 ± 0.0005 | -0.0109 ± 0.0008 | -0.0027 ± 0.0001 |
| SWAT     | U minus replay                          |          1 |       3 | all              | 0.0013 ± 0.0013  | 0.0001 ± 0.0003  | 0.0006 ± 0.0008  | 0.0002 ± 0.0007  |
| PSM      | cal_U minus cal_replay                  |          1 |       3 | all              | 0.0023 ± 0.0017  | 0.0038 ± 0.0001  | 0.0018 ± 0.0024  | 0.0040 ± 0.0004  |
| SMD      | cal_U minus cal_replay                  |         28 |       3 | all              | -0.0090 ± 0.0007 | -0.0024 ± 0.0006 | -0.0107 ± 0.0009 | -0.0023 ± 0.0004 |
| SWAT     | cal_U minus cal_replay                  |          1 |       3 | all              | 0.0004 ± 0.0001  | -0.0000 ± 0.0001 | 0.0000 ± 0.0001  | -0.0002 ± 0.0002 |
| PSM      | permission by objective interaction     |          1 |       3 | all              | -0.0008 ± 0.0006 | -0.0006 ± 0.0002 | -0.0006 ± 0.0004 | -0.0007 ± 0.0005 |
| SMD      | permission by objective interaction     |         28 |       3 | all              | -0.0003 ± 0.0002 | -0.0006 ± 0.0004 | -0.0002 ± 0.0005 | -0.0004 ± 0.0003 |
| SWAT     | permission by objective interaction     |          1 |       3 | all              | 0.0009 ± 0.0013  | 0.0002 ± 0.0003  | 0.0006 ± 0.0008  | 0.0004 ± 0.0005  |
| PSM      | U minus Z                               |          1 |       3 | support eligible | -0.0016 ± 0.0015 | -0.0055 ± 0.0050 | -0.0024 ± 0.0016 | -0.0056 ± 0.0055 |
| SMD      | U minus Z                               |         10 |       3 | support eligible | 0.0008 ± 0.0071  | 0.0079 ± 0.0043  | 0.0024 ± 0.0081  | 0.0054 ± 0.0032  |
| SWAT     | U minus Z                               |          1 |       3 | support eligible | -0.0009 ± 0.0008 | -0.0003 ± 0.0001 | -0.0008 ± 0.0005 | -0.0010 ± 0.0007 |
| PSM      | replay minus Z                          |          1 |       3 | support eligible | -0.0031 ± 0.0027 | -0.0086 ± 0.0052 | -0.0036 ± 0.0026 | -0.0090 ± 0.0055 |
| SMD      | replay minus Z                          |         10 |       3 | support eligible | 0.0142 ± 0.0069  | 0.0134 ± 0.0041  | 0.0164 ± 0.0088  | 0.0097 ± 0.0030  |
| SWAT     | replay minus Z                          |          1 |       3 | support eligible | -0.0021 ± 0.0015 | -0.0005 ± 0.0002 | -0.0014 ± 0.0006 | -0.0012 ± 0.0000 |
| PSM      | N minus Z                               |          1 |       3 | support eligible | 0.0162 ± 0.0038  | 0.0084 ± 0.0040  | 0.0153 ± 0.0036  | 0.0085 ± 0.0049  |
| SMD      | N minus Z                               |         10 |       3 | support eligible | 0.0296 ± 0.0072  | 0.0086 ± 0.0050  | 0.0304 ± 0.0120  | 0.0077 ± 0.0037  |
| SWAT     | N minus Z                               |          1 |       3 | support eligible | -0.0006 ± 0.0006 | -0.0001 ± 0.0001 | -0.0003 ± 0.0003 | -0.0004 ± 0.0002 |
| PSM      | U minus cal_U                           |          1 |       3 | support eligible | -0.0017 ± 0.0010 | -0.0059 ± 0.0044 | -0.0019 ± 0.0008 | -0.0060 ± 0.0048 |
| SMD      | U minus cal_U                           |         10 |       3 | support eligible | 0.0098 ± 0.0063  | 0.0057 ± 0.0034  | 0.0110 ± 0.0073  | 0.0040 ± 0.0024  |
| SWAT     | U minus cal_U                           |          1 |       3 | support eligible | -0.0010 ± 0.0008 | -0.0003 ± 0.0002 | -0.0008 ± 0.0005 | -0.0009 ± 0.0006 |
| PSM      | replay minus cal_replay                 |          1 |       3 | support eligible | -0.0010 ± 0.0014 | -0.0053 ± 0.0046 | -0.0013 ± 0.0008 | -0.0053 ± 0.0045 |
| SMD      | replay minus cal_replay                 |         10 |       3 | support eligible | 0.0107 ± 0.0060  | 0.0066 ± 0.0040  | 0.0117 ± 0.0066  | 0.0044 ± 0.0025  |
| SWAT     | replay minus cal_replay                 |          1 |       3 | support eligible | -0.0019 ± 0.0015 | -0.0005 ± 0.0003 | -0.0013 ± 0.0006 | -0.0013 ± 0.0002 |
| PSM      | U minus replay                          |          1 |       3 | support eligible | 0.0015 ± 0.0022  | 0.0031 ± 0.0003  | 0.0011 ± 0.0026  | 0.0033 ± 0.0005  |
| SMD      | U minus replay                          |         10 |       3 | support eligible | -0.0133 ± 0.0009 | -0.0055 ± 0.0020 | -0.0140 ± 0.0024 | -0.0043 ± 0.0015 |
| SWAT     | U minus replay                          |          1 |       3 | support eligible | 0.0013 ± 0.0013  | 0.0001 ± 0.0003  | 0.0006 ± 0.0008  | 0.0002 ± 0.0007  |
| PSM      | cal_U minus cal_replay                  |          1 |       3 | support eligible | 0.0023 ± 0.0017  | 0.0038 ± 0.0001  | 0.0018 ± 0.0024  | 0.0040 ± 0.0004  |
| SMD      | cal_U minus cal_replay                  |         10 |       3 | support eligible | -0.0124 ± 0.0008 | -0.0046 ± 0.0015 | -0.0134 ± 0.0004 | -0.0039 ± 0.0014 |
| SWAT     | cal_U minus cal_replay                  |          1 |       3 | support eligible | 0.0004 ± 0.0001  | -0.0000 ± 0.0001 | 0.0000 ± 0.0001  | -0.0002 ± 0.0002 |
| PSM      | F minus Z                               |          1 |       3 | support eligible | -0.0209 ± 0.0094 | -0.0194 ± 0.0060 | -0.0209 ± 0.0100 | -0.0182 ± 0.0072 |
| SMD      | F minus Z                               |         10 |       3 | support eligible | 0.0181 ± 0.0058  | 0.0073 ± 0.0029  | 0.0181 ± 0.0052  | 0.0052 ± 0.0018  |
| SWAT     | F minus Z                               |          1 |       3 | support eligible | -0.0016 ± 0.0011 | -0.0005 ± 0.0002 | -0.0010 ± 0.0007 | -0.0008 ± 0.0010 |
| PSM      | normal_support minus Z                  |          1 |       3 | support eligible | -0.0103 ± 0.0084 | -0.0161 ± 0.0075 | -0.0103 ± 0.0074 | -0.0152 ± 0.0063 |
| SMD      | normal_support minus Z                  |         10 |       3 | support eligible | -0.0046 ± 0.0045 | 0.0055 ± 0.0017  | -0.0032 ± 0.0055 | 0.0032 ± 0.0014  |
| SWAT     | normal_support minus Z                  |          1 |       3 | support eligible | -0.0019 ± 0.0017 | -0.0007 ± 0.0003 | -0.0014 ± 0.0009 | -0.0014 ± 0.0006 |
| PSM      | F minus normal_support                  |          1 |       3 | support eligible | -0.0106 ± 0.0177 | -0.0033 ± 0.0124 | -0.0106 ± 0.0172 | -0.0030 ± 0.0124 |
| SMD      | F minus normal_support                  |         10 |       3 | support eligible | 0.0227 ± 0.0082  | 0.0018 ± 0.0026  | 0.0212 ± 0.0065  | 0.0020 ± 0.0019  |
| SWAT     | F minus normal_support                  |          1 |       3 | support eligible | 0.0002 ± 0.0010  | 0.0002 ± 0.0003  | 0.0004 ± 0.0003  | 0.0006 ± 0.0004  |
| PSM      | F minus random_F                        |          1 |       3 | support eligible | 0.0593 ± 0.0231  | 0.0685 ± 0.0144  | 0.1236 ± 0.0203  | 0.1642 ± 0.0151  |
| SMD      | F minus random_F                        |         10 |       3 | support eligible | 0.1168 ± 0.0370  | 0.1134 ± 0.0185  | 0.1381 ± 0.0401  | 0.0984 ± 0.0190  |
| SWAT     | F minus random_F                        |          1 |       3 | support eligible | -0.0319 ± 0.0017 | 0.0016 ± 0.0005  | 0.1374 ± 0.0529  | 0.1054 ± 0.0257  |
| PSM      | F minus cal_F                           |          1 |       3 | support eligible | -0.0211 ± 0.0103 | -0.0207 ± 0.0062 | -0.0198 ± 0.0110 | -0.0196 ± 0.0074 |
| SMD      | F minus cal_F                           |         10 |       3 | support eligible | 0.0130 ± 0.0048  | 0.0089 ± 0.0028  | 0.0142 ± 0.0052  | 0.0066 ± 0.0020  |
| SWAT     | F minus cal_F                           |          1 |       3 | support eligible | -0.0019 ± 0.0009 | -0.0004 ± 0.0001 | -0.0010 ± 0.0006 | -0.0007 ± 0.0008 |
| PSM      | normal_support minus cal_normal_support |          1 |       3 | support eligible | -0.0087 ± 0.0075 | -0.0151 ± 0.0066 | -0.0076 ± 0.0061 | -0.0142 ± 0.0052 |
| SMD      | normal_support minus cal_normal_support |         10 |       3 | support eligible | 0.0065 ± 0.0036  | 0.0053 ± 0.0016  | 0.0082 ± 0.0044  | 0.0032 ± 0.0010  |
| SWAT     | normal_support minus cal_normal_support |          1 |       3 | support eligible | -0.0021 ± 0.0015 | -0.0005 ± 0.0003 | -0.0014 ± 0.0008 | -0.0014 ± 0.0005 |
| PSM      | random_F minus cal_random_F             |          1 |       3 | support eligible | -0.0039 ± 0.0124 | -0.0015 ± 0.0143 | -0.0017 ± 0.0066 | -0.0091 ± 0.0084 |
| SMD      | random_F minus cal_random_F             |         10 |       3 | support eligible | 0.0043 ± 0.0018  | -0.0073 ± 0.0095 | 0.0037 ± 0.0051  | -0.0055 ± 0.0072 |
| SWAT     | random_F minus cal_random_F             |          1 |       3 | support eligible | -0.0005 ± 0.0001 | -0.0022 ± 0.0004 | -0.0032 ± 0.0113 | 0.0015 ± 0.0103  |
| PSM      | permission by objective interaction     |          1 |       3 | support eligible | -0.0008 ± 0.0006 | -0.0006 ± 0.0002 | -0.0006 ± 0.0004 | -0.0007 ± 0.0005 |
| SMD      | permission by objective interaction     |         10 |       3 | support eligible | -0.0009 ± 0.0003 | -0.0009 ± 0.0007 | -0.0006 ± 0.0020 | -0.0004 ± 0.0001 |
| SWAT     | permission by objective interaction     |          1 |       3 | support eligible | 0.0009 ± 0.0013  | 0.0002 ± 0.0003  | 0.0006 ± 0.0008  | 0.0004 ± 0.0005  |

## Normal SELECT

| domain   | mode           |   level_MAE |   level_MSE |   response_MSE |   full_MSE |   displacement_RMS2 |      NLL |   RMS_mean_displacement |
|:---------|:---------------|------------:|------------:|---------------:|-----------:|--------------------:|---------:|------------------------:|
| PSM      | F              |     0.86652 |     1.27589 |        0.05931 |    1.3352  |             0.117   |  0.48253 |                 0.3279  |
| PSM      | N              |     0.76055 |     1.00878 |        0.05926 |    1.06804 |             0.11446 |  0.34104 |                 0.28346 |
| PSM      | U              |     0.73132 |     0.92034 |        0.05925 |    0.9796  |             0.13368 |  0.3145  |                 0.33762 |
| PSM      | Z              |     0.84852 |     1.22096 |        0.05924 |    1.2802  |             0       |  0.42593 |                 0       |
| PSM      | normal_support |     0.75589 |     0.95797 |        0.05922 |    1.0172  |             0.08341 |  0.33134 |                 0.28875 |
| PSM      | replay         |     0.72833 |     0.91394 |        0.05925 |    0.97319 |             0.13979 |  0.30963 |                 0.34642 |
| SMD      | F              |     0.5079  |     0.80182 |        0.22469 |    1.02652 |             0.04852 |  0.73071 |                 0.20223 |
| SMD      | N              |     0.47998 |     0.71119 |        0.26235 |    0.97353 |             0.02582 |  0.52079 |                 0.13244 |
| SMD      | U              |     0.48187 |     0.69362 |        0.26236 |    0.95598 |             0.04241 |  0.66106 |                 0.1685  |
| SMD      | Z              |     0.49074 |     0.75323 |        0.26225 |    1.01548 |             0       |  0.85253 |                 0       |
| SMD      | normal_support |     0.49294 |     0.76638 |        0.22469 |    0.99107 |             0.03568 |  0.67411 |                 0.17074 |
| SMD      | replay         |     0.52257 |     0.82511 |        0.2624  |    1.08752 |             0.17115 |  0.53    |                 0.22973 |
| SWAT     | F              |     0.58125 |     0.54173 |        0.00757 |    0.5493  |             0.07556 | -0.79561 |                 0.26536 |
| SWAT     | N              |     0.50568 |     0.48037 |        0.00719 |    0.48756 |             0.00315 | -0.87611 |                 0.05285 |
| SWAT     | U              |     0.50886 |     0.47791 |        0.00719 |    0.4851  |             0.00415 | -0.87923 |                 0.06427 |
| SWAT     | Z              |     0.51146 |     0.48892 |        0.00719 |    0.4961  |             0       | -0.87145 |                 0       |
| SWAT     | normal_support |     0.51505 |     0.4795  |        0.0072  |    0.48671 |             0.00669 | -0.86049 |                 0.08008 |
| SWAT     | replay         |     0.50999 |     0.4777  |        0.00719 |    0.48489 |             0.0048  | -0.87982 |                 0.06886 |

## Controlled system AUC

| domain   | mode           | bank     |   end | contrast             |    mean |     std |   entities | cohort           |
|:---------|:---------------|:---------|------:|:---------------------|--------:|--------:|-----------:|:-----------------|
| PSM      | N              | archived |   120 | propagated-clean     | 0.98586 | 0.01623 |          1 | full cohort      |
| PSM      | N              | archived |   120 | violation-propagated | 0.77564 | 0.04626 |          1 | full cohort      |
| PSM      | N              | archived |   191 | delay-propagated     | 0.58286 | 0.02361 |          1 | full cohort      |
| PSM      | N              | archived |   191 | propagated-clean     | 0.99689 | 0.00228 |          1 | full cohort      |
| PSM      | N              | archived |   191 | violation-propagated | 0.85742 | 0.04223 |          1 | full cohort      |
| PSM      | N              | archived |   191 | weak-clean           | 0.50647 | 0.00269 |          1 | full cohort      |
| PSM      | N              | new_draw |   120 | propagated-clean     | 0.98694 | 0.0137  |          1 | full cohort      |
| PSM      | N              | new_draw |   120 | violation-propagated | 0.76403 | 0.03761 |          1 | full cohort      |
| PSM      | N              | new_draw |   191 | delay-propagated     | 0.6017  | 0.02346 |          1 | full cohort      |
| PSM      | N              | new_draw |   191 | propagated-clean     | 0.98984 | 0.0017  |          1 | full cohort      |
| PSM      | N              | new_draw |   191 | violation-propagated | 0.83988 | 0.05485 |          1 | full cohort      |
| PSM      | N              | new_draw |   191 | weak-clean           | 0.50686 | 0.00369 |          1 | full cohort      |
| PSM      | U              | archived |   120 | propagated-clean     | 0.98582 | 0.01532 |          1 | full cohort      |
| PSM      | U              | archived |   120 | violation-propagated | 0.78103 | 0.04781 |          1 | full cohort      |
| PSM      | U              | archived |   191 | delay-propagated     | 0.59605 | 0.02479 |          1 | full cohort      |
| PSM      | U              | archived |   191 | propagated-clean     | 0.99685 | 0.00398 |          1 | full cohort      |
| PSM      | U              | archived |   191 | violation-propagated | 0.90375 | 0.03423 |          1 | full cohort      |
| PSM      | U              | archived |   191 | weak-clean           | 0.50353 | 0.00173 |          1 | full cohort      |
| PSM      | U              | new_draw |   120 | propagated-clean     | 0.98419 | 0.01541 |          1 | full cohort      |
| PSM      | U              | new_draw |   120 | violation-propagated | 0.76917 | 0.04323 |          1 | full cohort      |
| PSM      | U              | new_draw |   191 | delay-propagated     | 0.61549 | 0.02327 |          1 | full cohort      |
| PSM      | U              | new_draw |   191 | propagated-clean     | 0.98329 | 0.01274 |          1 | full cohort      |
| PSM      | U              | new_draw |   191 | violation-propagated | 0.88911 | 0.04947 |          1 | full cohort      |
| PSM      | U              | new_draw |   191 | weak-clean           | 0.50395 | 0.00311 |          1 | full cohort      |
| PSM      | replay         | archived |   120 | propagated-clean     | 0.98658 | 0.01498 |          1 | full cohort      |
| PSM      | replay         | archived |   120 | violation-propagated | 0.77846 | 0.04563 |          1 | full cohort      |
| PSM      | replay         | archived |   191 | delay-propagated     | 0.59504 | 0.02413 |          1 | full cohort      |
| PSM      | replay         | archived |   191 | propagated-clean     | 0.99678 | 0.00394 |          1 | full cohort      |
| PSM      | replay         | archived |   191 | violation-propagated | 0.89927 | 0.03345 |          1 | full cohort      |
| PSM      | replay         | archived |   191 | weak-clean           | 0.50357 | 0.00166 |          1 | full cohort      |
| PSM      | replay         | new_draw |   120 | propagated-clean     | 0.98485 | 0.0146  |          1 | full cohort      |
| PSM      | replay         | new_draw |   120 | violation-propagated | 0.7674  | 0.04218 |          1 | full cohort      |
| PSM      | replay         | new_draw |   191 | delay-propagated     | 0.61419 | 0.02196 |          1 | full cohort      |
| PSM      | replay         | new_draw |   191 | propagated-clean     | 0.98199 | 0.01167 |          1 | full cohort      |
| PSM      | replay         | new_draw |   191 | violation-propagated | 0.88621 | 0.0499  |          1 | full cohort      |
| PSM      | replay         | new_draw |   191 | weak-clean           | 0.50401 | 0.00259 |          1 | full cohort      |
| SMD      | N              | archived |   120 | propagated-clean     | 0.98663 | 0.01478 |         28 | full cohort      |
| SMD      | N              | archived |   120 | violation-propagated | 0.83059 | 0.02586 |         28 | full cohort      |
| SMD      | N              | archived |   191 | delay-propagated     | 0.62765 | 0.03836 |         28 | full cohort      |
| SMD      | N              | archived |   191 | propagated-clean     | 0.998   | 0.00099 |         28 | full cohort      |
| SMD      | N              | archived |   191 | violation-propagated | 0.92422 | 0.03911 |         28 | full cohort      |
| SMD      | N              | archived |   191 | weak-clean           | 0.5054  | 0.00105 |         28 | full cohort      |
| SMD      | N              | new_draw |   120 | propagated-clean     | 0.98689 | 0.01441 |         28 | full cohort      |
| SMD      | N              | new_draw |   120 | violation-propagated | 0.81649 | 0.02654 |         28 | full cohort      |
| SMD      | N              | new_draw |   191 | delay-propagated     | 0.65156 | 0.03976 |         28 | full cohort      |
| SMD      | N              | new_draw |   191 | propagated-clean     | 0.99175 | 0.00699 |         28 | full cohort      |
| SMD      | N              | new_draw |   191 | violation-propagated | 0.9168  | 0.04708 |         28 | full cohort      |
| SMD      | N              | new_draw |   191 | weak-clean           | 0.50572 | 0.00207 |         28 | full cohort      |
| SMD      | U              | archived |   120 | propagated-clean     | 0.98598 | 0.01707 |         28 | full cohort      |
| SMD      | U              | archived |   120 | violation-propagated | 0.83636 | 0.02744 |         28 | full cohort      |
| SMD      | U              | archived |   191 | delay-propagated     | 0.63092 | 0.03686 |         28 | full cohort      |
| SMD      | U              | archived |   191 | propagated-clean     | 0.99684 | 0.00309 |         28 | full cohort      |
| SMD      | U              | archived |   191 | violation-propagated | 0.92788 | 0.02838 |         28 | full cohort      |
| SMD      | U              | archived |   191 | weak-clean           | 0.50392 | 0.00142 |         28 | full cohort      |
| SMD      | U              | new_draw |   120 | propagated-clean     | 0.98443 | 0.01874 |         28 | full cohort      |
| SMD      | U              | new_draw |   120 | violation-propagated | 0.82142 | 0.02848 |         28 | full cohort      |
| SMD      | U              | new_draw |   191 | delay-propagated     | 0.65471 | 0.03789 |         28 | full cohort      |
| SMD      | U              | new_draw |   191 | propagated-clean     | 0.9896  | 0.01046 |         28 | full cohort      |
| SMD      | U              | new_draw |   191 | violation-propagated | 0.92018 | 0.03566 |         28 | full cohort      |
| SMD      | U              | new_draw |   191 | weak-clean           | 0.50408 | 0.00231 |         28 | full cohort      |
| SMD      | replay         | archived |   120 | propagated-clean     | 0.9679  | 0.02493 |         28 | full cohort      |
| SMD      | replay         | archived |   120 | violation-propagated | 0.82999 | 0.02392 |         28 | full cohort      |
| SMD      | replay         | archived |   191 | delay-propagated     | 0.62869 | 0.03821 |         28 | full cohort      |
| SMD      | replay         | archived |   191 | propagated-clean     | 0.98271 | 0.01481 |         28 | full cohort      |
| SMD      | replay         | archived |   191 | violation-propagated | 0.92043 | 0.02523 |         28 | full cohort      |
| SMD      | replay         | archived |   191 | weak-clean           | 0.50395 | 0.00132 |         28 | full cohort      |
| SMD      | replay         | new_draw |   120 | propagated-clean     | 0.96629 | 0.02792 |         28 | full cohort      |
| SMD      | replay         | new_draw |   120 | violation-propagated | 0.816   | 0.02547 |         28 | full cohort      |
| SMD      | replay         | new_draw |   191 | delay-propagated     | 0.65195 | 0.0392  |         28 | full cohort      |
| SMD      | replay         | new_draw |   191 | propagated-clean     | 0.9749  | 0.01517 |         28 | full cohort      |
| SMD      | replay         | new_draw |   191 | violation-propagated | 0.91508 | 0.03167 |         28 | full cohort      |
| SMD      | replay         | new_draw |   191 | weak-clean           | 0.50414 | 0.00206 |         28 | full cohort      |
| SWAT     | N              | archived |   120 | propagated-clean     | 0.98079 | 0.01829 |          1 | full cohort      |
| SWAT     | N              | archived |   120 | violation-propagated | 0.74537 | 0.0168  |          1 | full cohort      |
| SWAT     | N              | archived |   191 | delay-propagated     | 0.58353 | 0.0451  |          1 | full cohort      |
| SWAT     | N              | archived |   191 | propagated-clean     | 0.99891 | 0.00188 |          1 | full cohort      |
| SWAT     | N              | archived |   191 | violation-propagated | 0.8775  | 0.03049 |          1 | full cohort      |
| SWAT     | N              | archived |   191 | weak-clean           | 0.50259 | 0.00237 |          1 | full cohort      |
| SWAT     | N              | new_draw |   120 | propagated-clean     | 0.98177 | 0.01961 |          1 | full cohort      |
| SWAT     | N              | new_draw |   120 | violation-propagated | 0.73723 | 0.01135 |          1 | full cohort      |
| SWAT     | N              | new_draw |   191 | delay-propagated     | 0.6014  | 0.05018 |          1 | full cohort      |
| SWAT     | N              | new_draw |   191 | propagated-clean     | 0.99599 | 0.00631 |          1 | full cohort      |
| SWAT     | N              | new_draw |   191 | violation-propagated | 0.86871 | 0.03999 |          1 | full cohort      |
| SWAT     | N              | new_draw |   191 | weak-clean           | 0.50298 | 0.00291 |          1 | full cohort      |
| SWAT     | U              | archived |   120 | propagated-clean     | 0.98076 | 0.01967 |          1 | full cohort      |
| SWAT     | U              | archived |   120 | violation-propagated | 0.75568 | 0.01962 |          1 | full cohort      |
| SWAT     | U              | archived |   191 | delay-propagated     | 0.58225 | 0.04153 |          1 | full cohort      |
| SWAT     | U              | archived |   191 | propagated-clean     | 0.99808 | 0.00323 |          1 | full cohort      |
| SWAT     | U              | archived |   191 | violation-propagated | 0.87496 | 0.02572 |          1 | full cohort      |
| SWAT     | U              | archived |   191 | weak-clean           | 0.50256 | 0.00315 |          1 | full cohort      |
| SWAT     | U              | new_draw |   120 | propagated-clean     | 0.97982 | 0.02335 |          1 | full cohort      |
| SWAT     | U              | new_draw |   120 | violation-propagated | 0.74682 | 0.01405 |          1 | full cohort      |
| SWAT     | U              | new_draw |   191 | delay-propagated     | 0.60058 | 0.04549 |          1 | full cohort      |
| SWAT     | U              | new_draw |   191 | propagated-clean     | 0.99172 | 0.01369 |          1 | full cohort      |
| SWAT     | U              | new_draw |   191 | violation-propagated | 0.85992 | 0.04307 |          1 | full cohort      |
| SWAT     | U              | new_draw |   191 | weak-clean           | 0.50305 | 0.0036  |          1 | full cohort      |
| SWAT     | replay         | archived |   120 | propagated-clean     | 0.98202 | 0.0209  |          1 | full cohort      |
| SWAT     | replay         | archived |   120 | violation-propagated | 0.75467 | 0.01801 |          1 | full cohort      |
| SWAT     | replay         | archived |   191 | delay-propagated     | 0.58235 | 0.04359 |          1 | full cohort      |
| SWAT     | replay         | archived |   191 | propagated-clean     | 0.99783 | 0.00339 |          1 | full cohort      |
| SWAT     | replay         | archived |   191 | violation-propagated | 0.86675 | 0.03144 |          1 | full cohort      |
| SWAT     | replay         | archived |   191 | weak-clean           | 0.50307 | 0.00374 |          1 | full cohort      |
| SWAT     | replay         | new_draw |   120 | propagated-clean     | 0.98072 | 0.02394 |          1 | full cohort      |
| SWAT     | replay         | new_draw |   120 | violation-propagated | 0.74783 | 0.01574 |          1 | full cohort      |
| SWAT     | replay         | new_draw |   191 | delay-propagated     | 0.60003 | 0.04886 |          1 | full cohort      |
| SWAT     | replay         | new_draw |   191 | propagated-clean     | 0.99143 | 0.01401 |          1 | full cohort      |
| SWAT     | replay         | new_draw |   191 | violation-propagated | 0.85373 | 0.0482  |          1 | full cohort      |
| SWAT     | replay         | new_draw |   191 | weak-clean           | 0.50354 | 0.00433 |          1 | full cohort      |
| source   | Z              | archived |   120 | propagated-clean     | 0.98532 | 0.01514 |          1 | full cohort      |
| source   | Z              | archived |   120 | violation-propagated | 0.82089 | 0.03029 |          1 | full cohort      |
| source   | Z              | archived |   191 | delay-propagated     | 0.63109 | 0.03901 |          1 | full cohort      |
| source   | Z              | archived |   191 | propagated-clean     | 0.99924 | 0.00132 |          1 | full cohort      |
| source   | Z              | archived |   191 | violation-propagated | 0.94886 | 0.01385 |          1 | full cohort      |
| source   | Z              | archived |   191 | weak-clean           | 0.50309 | 0.001   |          1 | full cohort      |
| source   | Z              | new_draw |   120 | propagated-clean     | 0.98557 | 0.01438 |          1 | full cohort      |
| source   | Z              | new_draw |   120 | violation-propagated | 0.80682 | 0.02902 |          1 | full cohort      |
| source   | Z              | new_draw |   191 | delay-propagated     | 0.65551 | 0.04099 |          1 | full cohort      |
| source   | Z              | new_draw |   191 | propagated-clean     | 0.99718 | 0.00452 |          1 | full cohort      |
| source   | Z              | new_draw |   191 | violation-propagated | 0.94444 | 0.01556 |          1 | full cohort      |
| source   | Z              | new_draw |   191 | weak-clean           | 0.50319 | 0.00191 |          1 | full cohort      |
| PSM      | F              | archived |   120 | propagated-clean     | 0.98354 | 0.0167  |          1 | support eligible |
| PSM      | F              | archived |   120 | violation-propagated | 0.76772 | 0.03896 |          1 | support eligible |
| PSM      | F              | archived |   191 | delay-propagated     | 0.60381 | 0.06974 |          1 | support eligible |
| PSM      | F              | archived |   191 | propagated-clean     | 0.99682 | 0.00421 |          1 | support eligible |
| PSM      | F              | archived |   191 | violation-propagated | 0.84581 | 0.14688 |          1 | support eligible |
| PSM      | F              | archived |   191 | weak-clean           | 0.49986 | 0.00595 |          1 | support eligible |
| PSM      | F              | new_draw |   120 | propagated-clean     | 0.98007 | 0.02193 |          1 | support eligible |
| PSM      | F              | new_draw |   120 | violation-propagated | 0.75922 | 0.0322  |          1 | support eligible |
| PSM      | F              | new_draw |   191 | delay-propagated     | 0.62121 | 0.07502 |          1 | support eligible |
| PSM      | F              | new_draw |   191 | propagated-clean     | 0.9856  | 0.01612 |          1 | support eligible |
| PSM      | F              | new_draw |   191 | violation-propagated | 0.85059 | 0.13865 |          1 | support eligible |
| PSM      | F              | new_draw |   191 | weak-clean           | 0.50023 | 0.00699 |          1 | support eligible |
| PSM      | N              | archived |   120 | propagated-clean     | 0.98586 | 0.01623 |          1 | support eligible |
| PSM      | N              | archived |   120 | violation-propagated | 0.77564 | 0.04626 |          1 | support eligible |
| PSM      | N              | archived |   191 | delay-propagated     | 0.58286 | 0.02361 |          1 | support eligible |
| PSM      | N              | archived |   191 | propagated-clean     | 0.99689 | 0.00228 |          1 | support eligible |
| PSM      | N              | archived |   191 | violation-propagated | 0.85742 | 0.04223 |          1 | support eligible |
| PSM      | N              | archived |   191 | weak-clean           | 0.50647 | 0.00269 |          1 | support eligible |
| PSM      | N              | new_draw |   120 | propagated-clean     | 0.98694 | 0.0137  |          1 | support eligible |
| PSM      | N              | new_draw |   120 | violation-propagated | 0.76403 | 0.03761 |          1 | support eligible |
| PSM      | N              | new_draw |   191 | delay-propagated     | 0.6017  | 0.02346 |          1 | support eligible |
| PSM      | N              | new_draw |   191 | propagated-clean     | 0.98984 | 0.0017  |          1 | support eligible |
| PSM      | N              | new_draw |   191 | violation-propagated | 0.83988 | 0.05485 |          1 | support eligible |
| PSM      | N              | new_draw |   191 | weak-clean           | 0.50686 | 0.00369 |          1 | support eligible |
| PSM      | U              | archived |   120 | propagated-clean     | 0.98582 | 0.01532 |          1 | support eligible |
| PSM      | U              | archived |   120 | violation-propagated | 0.78103 | 0.04781 |          1 | support eligible |
| PSM      | U              | archived |   191 | delay-propagated     | 0.59605 | 0.02479 |          1 | support eligible |
| PSM      | U              | archived |   191 | propagated-clean     | 0.99685 | 0.00398 |          1 | support eligible |
| PSM      | U              | archived |   191 | violation-propagated | 0.90375 | 0.03423 |          1 | support eligible |
| PSM      | U              | archived |   191 | weak-clean           | 0.50353 | 0.00173 |          1 | support eligible |
| PSM      | U              | new_draw |   120 | propagated-clean     | 0.98419 | 0.01541 |          1 | support eligible |
| PSM      | U              | new_draw |   120 | violation-propagated | 0.76917 | 0.04323 |          1 | support eligible |
| PSM      | U              | new_draw |   191 | delay-propagated     | 0.61549 | 0.02327 |          1 | support eligible |
| PSM      | U              | new_draw |   191 | propagated-clean     | 0.98329 | 0.01274 |          1 | support eligible |
| PSM      | U              | new_draw |   191 | violation-propagated | 0.88911 | 0.04947 |          1 | support eligible |
| PSM      | U              | new_draw |   191 | weak-clean           | 0.50395 | 0.00311 |          1 | support eligible |
| PSM      | normal_support | archived |   120 | propagated-clean     | 0.98177 | 0.01961 |          1 | support eligible |
| PSM      | normal_support | archived |   120 | violation-propagated | 0.74548 | 0.02803 |          1 | support eligible |
| PSM      | normal_support | archived |   191 | delay-propagated     | 0.58774 | 0.04414 |          1 | support eligible |
| PSM      | normal_support | archived |   191 | propagated-clean     | 0.99541 | 0.00643 |          1 | support eligible |
| PSM      | normal_support | archived |   191 | violation-propagated | 0.87674 | 0.03172 |          1 | support eligible |
| PSM      | normal_support | archived |   191 | weak-clean           | 0.49898 | 0.00486 |          1 | support eligible |
| PSM      | normal_support | new_draw |   120 | propagated-clean     | 0.97682 | 0.02407 |          1 | support eligible |
| PSM      | normal_support | new_draw |   120 | violation-propagated | 0.74136 | 0.02827 |          1 | support eligible |
| PSM      | normal_support | new_draw |   191 | delay-propagated     | 0.60537 | 0.04714 |          1 | support eligible |
| PSM      | normal_support | new_draw |   191 | propagated-clean     | 0.98101 | 0.0201  |          1 | support eligible |
| PSM      | normal_support | new_draw |   191 | violation-propagated | 0.86223 | 0.04587 |          1 | support eligible |
| PSM      | normal_support | new_draw |   191 | weak-clean           | 0.49863 | 0.0054  |          1 | support eligible |
| PSM      | replay         | archived |   120 | propagated-clean     | 0.98658 | 0.01498 |          1 | support eligible |
| PSM      | replay         | archived |   120 | violation-propagated | 0.77846 | 0.04563 |          1 | support eligible |
| PSM      | replay         | archived |   191 | delay-propagated     | 0.59504 | 0.02413 |          1 | support eligible |
| PSM      | replay         | archived |   191 | propagated-clean     | 0.99678 | 0.00394 |          1 | support eligible |
| PSM      | replay         | archived |   191 | violation-propagated | 0.89927 | 0.03345 |          1 | support eligible |
| PSM      | replay         | archived |   191 | weak-clean           | 0.50357 | 0.00166 |          1 | support eligible |
| PSM      | replay         | new_draw |   120 | propagated-clean     | 0.98485 | 0.0146  |          1 | support eligible |
| PSM      | replay         | new_draw |   120 | violation-propagated | 0.7674  | 0.04218 |          1 | support eligible |
| PSM      | replay         | new_draw |   191 | delay-propagated     | 0.61419 | 0.02196 |          1 | support eligible |
| PSM      | replay         | new_draw |   191 | propagated-clean     | 0.98199 | 0.01167 |          1 | support eligible |
| PSM      | replay         | new_draw |   191 | violation-propagated | 0.88621 | 0.0499  |          1 | support eligible |
| PSM      | replay         | new_draw |   191 | weak-clean           | 0.50401 | 0.00259 |          1 | support eligible |
| SMD      | F              | archived |   120 | propagated-clean     | 0.96267 | 0.02675 |         10 | support eligible |
| SMD      | F              | archived |   120 | violation-propagated | 0.77131 | 0.02885 |         10 | support eligible |
| SMD      | F              | archived |   191 | delay-propagated     | 0.61027 | 0.03788 |         10 | support eligible |
| SMD      | F              | archived |   191 | propagated-clean     | 0.99236 | 0.00459 |         10 | support eligible |
| SMD      | F              | archived |   191 | violation-propagated | 0.88422 | 0.02806 |         10 | support eligible |
| SMD      | F              | archived |   191 | weak-clean           | 0.50585 | 0.00095 |         10 | support eligible |
| SMD      | F              | new_draw |   120 | propagated-clean     | 0.96604 | 0.02867 |         10 | support eligible |
| SMD      | F              | new_draw |   120 | violation-propagated | 0.76446 | 0.02492 |         10 | support eligible |
| SMD      | F              | new_draw |   191 | delay-propagated     | 0.63188 | 0.04088 |         10 | support eligible |
| SMD      | F              | new_draw |   191 | propagated-clean     | 0.98842 | 0.00997 |         10 | support eligible |
| SMD      | F              | new_draw |   191 | violation-propagated | 0.88022 | 0.02599 |         10 | support eligible |
| SMD      | F              | new_draw |   191 | weak-clean           | 0.50654 | 0.00152 |         10 | support eligible |
| SMD      | N              | archived |   120 | propagated-clean     | 0.98512 | 0.01636 |         10 | support eligible |
| SMD      | N              | archived |   120 | violation-propagated | 0.82208 | 0.02856 |         10 | support eligible |
| SMD      | N              | archived |   191 | delay-propagated     | 0.62823 | 0.03735 |         10 | support eligible |
| SMD      | N              | archived |   191 | propagated-clean     | 0.99817 | 0.00112 |         10 | support eligible |
| SMD      | N              | archived |   191 | violation-propagated | 0.92204 | 0.03501 |         10 | support eligible |
| SMD      | N              | archived |   191 | weak-clean           | 0.50487 | 0.00104 |         10 | support eligible |
| SMD      | N              | new_draw |   120 | propagated-clean     | 0.98512 | 0.0164  |         10 | support eligible |
| SMD      | N              | new_draw |   120 | violation-propagated | 0.80855 | 0.02902 |         10 | support eligible |
| SMD      | N              | new_draw |   191 | delay-propagated     | 0.65183 | 0.03872 |         10 | support eligible |
| SMD      | N              | new_draw |   191 | propagated-clean     | 0.99208 | 0.007   |         10 | support eligible |
| SMD      | N              | new_draw |   191 | violation-propagated | 0.91414 | 0.04479 |         10 | support eligible |
| SMD      | N              | new_draw |   191 | weak-clean           | 0.50524 | 0.00175 |         10 | support eligible |
| SMD      | U              | archived |   120 | propagated-clean     | 0.98659 | 0.0159  |         10 | support eligible |
| SMD      | U              | archived |   120 | violation-propagated | 0.8309  | 0.02586 |         10 | support eligible |
| SMD      | U              | archived |   191 | delay-propagated     | 0.62681 | 0.03333 |         10 | support eligible |
| SMD      | U              | archived |   191 | propagated-clean     | 0.9969  | 0.00347 |         10 | support eligible |
| SMD      | U              | archived |   191 | violation-propagated | 0.92388 | 0.02557 |         10 | support eligible |
| SMD      | U              | archived |   191 | weak-clean           | 0.50392 | 0.00147 |         10 | support eligible |
| SMD      | U              | new_draw |   120 | propagated-clean     | 0.98468 | 0.01796 |         10 | support eligible |
| SMD      | U              | new_draw |   120 | violation-propagated | 0.81563 | 0.02796 |         10 | support eligible |
| SMD      | U              | new_draw |   191 | delay-propagated     | 0.64987 | 0.03415 |         10 | support eligible |
| SMD      | U              | new_draw |   191 | propagated-clean     | 0.98916 | 0.01112 |         10 | support eligible |
| SMD      | U              | new_draw |   191 | violation-propagated | 0.91618 | 0.03373 |         10 | support eligible |
| SMD      | U              | new_draw |   191 | weak-clean           | 0.50419 | 0.00222 |         10 | support eligible |
| SMD      | normal_support | archived |   120 | propagated-clean     | 0.97858 | 0.02196 |         10 | support eligible |
| SMD      | normal_support | archived |   120 | violation-propagated | 0.8006  | 0.02791 |         10 | support eligible |
| SMD      | normal_support | archived |   191 | delay-propagated     | 0.61115 | 0.04099 |         10 | support eligible |
| SMD      | normal_support | archived |   191 | propagated-clean     | 0.99413 | 0.00352 |         10 | support eligible |
| SMD      | normal_support | archived |   191 | violation-propagated | 0.89926 | 0.02018 |         10 | support eligible |
| SMD      | normal_support | archived |   191 | weak-clean           | 0.50558 | 0.00184 |         10 | support eligible |
| SMD      | normal_support | new_draw |   120 | propagated-clean     | 0.97916 | 0.0224  |         10 | support eligible |
| SMD      | normal_support | new_draw |   120 | violation-propagated | 0.79175 | 0.02629 |         10 | support eligible |
| SMD      | normal_support | new_draw |   191 | delay-propagated     | 0.6325  | 0.04342 |         10 | support eligible |
| SMD      | normal_support | new_draw |   191 | propagated-clean     | 0.98896 | 0.00977 |         10 | support eligible |
| SMD      | normal_support | new_draw |   191 | violation-propagated | 0.89046 | 0.02685 |         10 | support eligible |
| SMD      | normal_support | new_draw |   191 | weak-clean           | 0.50599 | 0.00229 |         10 | support eligible |
| SMD      | replay         | archived |   120 | propagated-clean     | 0.93422 | 0.05175 |         10 | support eligible |
| SMD      | replay         | archived |   120 | violation-propagated | 0.80957 | 0.02129 |         10 | support eligible |
| SMD      | replay         | archived |   191 | delay-propagated     | 0.62094 | 0.03601 |         10 | support eligible |
| SMD      | replay         | archived |   191 | propagated-clean     | 0.95762 | 0.04216 |         10 | support eligible |
| SMD      | replay         | archived |   191 | violation-propagated | 0.90139 | 0.01662 |         10 | support eligible |
| SMD      | replay         | archived |   191 | weak-clean           | 0.50433 | 0.001   |         10 | support eligible |
| SMD      | replay         | new_draw |   120 | propagated-clean     | 0.93211 | 0.05514 |         10 | support eligible |
| SMD      | replay         | new_draw |   120 | violation-propagated | 0.79581 | 0.02374 |         10 | support eligible |
| SMD      | replay         | new_draw |   191 | delay-propagated     | 0.64287 | 0.0374  |         10 | support eligible |
| SMD      | replay         | new_draw |   191 | propagated-clean     | 0.94885 | 0.04015 |         10 | support eligible |
| SMD      | replay         | new_draw |   191 | violation-propagated | 0.89518 | 0.02591 |         10 | support eligible |
| SMD      | replay         | new_draw |   191 | weak-clean           | 0.50447 | 0.00152 |         10 | support eligible |
| SWAT     | F              | archived |   120 | propagated-clean     | 0.97117 | 0.03166 |          1 | support eligible |
| SWAT     | F              | archived |   120 | violation-propagated | 0.77022 | 0.00664 |          1 | support eligible |
| SWAT     | F              | archived |   191 | delay-propagated     | 0.58446 | 0.03282 |          1 | support eligible |
| SWAT     | F              | archived |   191 | propagated-clean     | 0.99826 | 0.00151 |          1 | support eligible |
| SWAT     | F              | archived |   191 | violation-propagated | 0.86643 | 0.03858 |          1 | support eligible |
| SWAT     | F              | archived |   191 | weak-clean           | 0.50319 | 0.00518 |          1 | support eligible |
| SWAT     | F              | new_draw |   120 | propagated-clean     | 0.96785 | 0.03694 |          1 | support eligible |
| SWAT     | F              | new_draw |   120 | violation-propagated | 0.75955 | 0.00998 |          1 | support eligible |
| SWAT     | F              | new_draw |   191 | delay-propagated     | 0.60498 | 0.03785 |          1 | support eligible |
| SWAT     | F              | new_draw |   191 | propagated-clean     | 0.99595 | 0.00367 |          1 | support eligible |
| SWAT     | F              | new_draw |   191 | violation-propagated | 0.8508  | 0.05123 |          1 | support eligible |
| SWAT     | F              | new_draw |   191 | weak-clean           | 0.50321 | 0.00584 |          1 | support eligible |
| SWAT     | N              | archived |   120 | propagated-clean     | 0.98079 | 0.01829 |          1 | support eligible |
| SWAT     | N              | archived |   120 | violation-propagated | 0.74537 | 0.0168  |          1 | support eligible |
| SWAT     | N              | archived |   191 | delay-propagated     | 0.58353 | 0.0451  |          1 | support eligible |
| SWAT     | N              | archived |   191 | propagated-clean     | 0.99891 | 0.00188 |          1 | support eligible |
| SWAT     | N              | archived |   191 | violation-propagated | 0.8775  | 0.03049 |          1 | support eligible |
| SWAT     | N              | archived |   191 | weak-clean           | 0.50259 | 0.00237 |          1 | support eligible |
| SWAT     | N              | new_draw |   120 | propagated-clean     | 0.98177 | 0.01961 |          1 | support eligible |
| SWAT     | N              | new_draw |   120 | violation-propagated | 0.73723 | 0.01135 |          1 | support eligible |
| SWAT     | N              | new_draw |   191 | delay-propagated     | 0.6014  | 0.05018 |          1 | support eligible |
| SWAT     | N              | new_draw |   191 | propagated-clean     | 0.99599 | 0.00631 |          1 | support eligible |
| SWAT     | N              | new_draw |   191 | violation-propagated | 0.86871 | 0.03999 |          1 | support eligible |
| SWAT     | N              | new_draw |   191 | weak-clean           | 0.50298 | 0.00291 |          1 | support eligible |
| SWAT     | U              | archived |   120 | propagated-clean     | 0.98076 | 0.01967 |          1 | support eligible |
| SWAT     | U              | archived |   120 | violation-propagated | 0.75568 | 0.01962 |          1 | support eligible |
| SWAT     | U              | archived |   191 | delay-propagated     | 0.58225 | 0.04153 |          1 | support eligible |
| SWAT     | U              | archived |   191 | propagated-clean     | 0.99808 | 0.00323 |          1 | support eligible |
| SWAT     | U              | archived |   191 | violation-propagated | 0.87496 | 0.02572 |          1 | support eligible |
| SWAT     | U              | archived |   191 | weak-clean           | 0.50256 | 0.00315 |          1 | support eligible |
| SWAT     | U              | new_draw |   120 | propagated-clean     | 0.97982 | 0.02335 |          1 | support eligible |
| SWAT     | U              | new_draw |   120 | violation-propagated | 0.74682 | 0.01405 |          1 | support eligible |
| SWAT     | U              | new_draw |   191 | delay-propagated     | 0.60058 | 0.04549 |          1 | support eligible |
| SWAT     | U              | new_draw |   191 | propagated-clean     | 0.99172 | 0.01369 |          1 | support eligible |
| SWAT     | U              | new_draw |   191 | violation-propagated | 0.85992 | 0.04307 |          1 | support eligible |
| SWAT     | U              | new_draw |   191 | weak-clean           | 0.50305 | 0.0036  |          1 | support eligible |
| SWAT     | normal_support | archived |   120 | propagated-clean     | 0.98698 | 0.01156 |          1 | support eligible |
| SWAT     | normal_support | archived |   120 | violation-propagated | 0.76382 | 0.0017  |          1 | support eligible |
| SWAT     | normal_support | archived |   191 | delay-propagated     | 0.57276 | 0.04473 |          1 | support eligible |
| SWAT     | normal_support | archived |   191 | propagated-clean     | 0.99848 | 0.00254 |          1 | support eligible |
| SWAT     | normal_support | archived |   191 | violation-propagated | 0.84842 | 0.05748 |          1 | support eligible |
| SWAT     | normal_support | archived |   191 | weak-clean           | 0.5034  | 0.00458 |          1 | support eligible |
| SWAT     | normal_support | new_draw |   120 | propagated-clean     | 0.986   | 0.01272 |          1 | support eligible |
| SWAT     | normal_support | new_draw |   120 | violation-propagated | 0.75333 | 0.00185 |          1 | support eligible |
| SWAT     | normal_support | new_draw |   191 | delay-propagated     | 0.58909 | 0.05091 |          1 | support eligible |
| SWAT     | normal_support | new_draw |   191 | propagated-clean     | 0.99436 | 0.00799 |          1 | support eligible |
| SWAT     | normal_support | new_draw |   191 | violation-propagated | 0.83348 | 0.07923 |          1 | support eligible |
| SWAT     | normal_support | new_draw |   191 | weak-clean           | 0.50343 | 0.00555 |          1 | support eligible |
| SWAT     | replay         | archived |   120 | propagated-clean     | 0.98202 | 0.0209  |          1 | support eligible |
| SWAT     | replay         | archived |   120 | violation-propagated | 0.75467 | 0.01801 |          1 | support eligible |
| SWAT     | replay         | archived |   191 | delay-propagated     | 0.58235 | 0.04359 |          1 | support eligible |
| SWAT     | replay         | archived |   191 | propagated-clean     | 0.99783 | 0.00339 |          1 | support eligible |
| SWAT     | replay         | archived |   191 | violation-propagated | 0.86675 | 0.03144 |          1 | support eligible |
| SWAT     | replay         | archived |   191 | weak-clean           | 0.50307 | 0.00374 |          1 | support eligible |
| SWAT     | replay         | new_draw |   120 | propagated-clean     | 0.98072 | 0.02394 |          1 | support eligible |
| SWAT     | replay         | new_draw |   120 | violation-propagated | 0.74783 | 0.01574 |          1 | support eligible |
| SWAT     | replay         | new_draw |   191 | delay-propagated     | 0.60003 | 0.04886 |          1 | support eligible |
| SWAT     | replay         | new_draw |   191 | propagated-clean     | 0.99143 | 0.01401 |          1 | support eligible |
| SWAT     | replay         | new_draw |   191 | violation-propagated | 0.85373 | 0.0482  |          1 | support eligible |
| SWAT     | replay         | new_draw |   191 | weak-clean           | 0.50354 | 0.00433 |          1 | support eligible |
| source   | Z              | archived |   120 | propagated-clean     | 0.98532 | 0.01514 |          1 | support eligible |
| source   | Z              | archived |   120 | violation-propagated | 0.82089 | 0.03029 |          1 | support eligible |
| source   | Z              | archived |   191 | delay-propagated     | 0.63109 | 0.03901 |          1 | support eligible |
| source   | Z              | archived |   191 | propagated-clean     | 0.99924 | 0.00132 |          1 | support eligible |
| source   | Z              | archived |   191 | violation-propagated | 0.94886 | 0.01385 |          1 | support eligible |
| source   | Z              | archived |   191 | weak-clean           | 0.50309 | 0.001   |          1 | support eligible |
| source   | Z              | new_draw |   120 | propagated-clean     | 0.98557 | 0.01438 |          1 | support eligible |
| source   | Z              | new_draw |   120 | violation-propagated | 0.80682 | 0.02902 |          1 | support eligible |
| source   | Z              | new_draw |   191 | delay-propagated     | 0.65551 | 0.04099 |          1 | support eligible |
| source   | Z              | new_draw |   191 | propagated-clean     | 0.99718 | 0.00452 |          1 | support eligible |
| source   | Z              | new_draw |   191 | violation-propagated | 0.94444 | 0.01556 |          1 | support eligible |
| source   | Z              | new_draw |   191 | weak-clean           | 0.50319 | 0.00191 |          1 | support eligible |
