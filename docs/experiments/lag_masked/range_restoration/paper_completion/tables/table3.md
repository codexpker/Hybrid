**Table 3. Absolute performance of structural ablations.**

**Matched source training**

| Method   | Setting       | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:--------------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | Backbone      | MMA warm         | 0.4424        | 0.6156        | 0.4789        | 0.6565        | 0.7193        | <u>0.8176</u>  | **0.5211**    | **0.7101**     | 0.4542        | 0.8403        | 0.4867        | 0.8962        |
| Ours     | Additive read | MMA warm         | 0.4761        | 0.6488        | <u>0.5221</u> | 0.6931        | 0.7096        | **0.8202**     | 0.4400        | 0.6613         | 0.4531        | <u>0.8609</u> | <u>0.5168</u> | 0.9064        |
| Ours     | Time          | MMA warm         | 0.4799        | 0.6496        | 0.5204        | 0.6925        | **0.7250**    | **0.8202**     | 0.4976        | 0.6833         | 0.4680        | 0.8549        | 0.5007        | 0.9053        |
| Ours     | Fourier       | MMA warm         | 0.4810        | 0.6467        | 0.5219        | 0.6899        | 0.7198        | 0.8169         | 0.5012        | 0.6816         | <u>0.4734</u> | 0.8575        | 0.5101        | <u>0.9081</u> |
| Ours     | Self only     | MMA warm         | 0.4461        | 0.6181        | 0.4817        | 0.6584        | 0.7184        | 0.8156         | <u>0.5078</u> | <u>0.6953</u>  | 0.4547        | 0.8396        | 0.4857        | 0.8958        |
| Ours     | Zero lag      | MMA warm         | <u>0.4832</u> | **0.6533**    | 0.5204        | <u>0.6942</u> | 0.7164        | 0.8149         | 0.4929        | 0.6745         | 0.4692        | 0.8506        | 0.4997        | 0.9024        |
| Ours     | Group mean    | MMA warm         | 0.4742        | 0.6374        | 0.5158        | 0.6818        | <u>0.7203</u> | 0.8132         | 0.4994        | 0.6777         | 0.4639        | 0.8504        | 0.4960        | 0.9031        |
| Ours     | Full read     | MMA warm         | **0.4851**    | <u>0.6527</u> | **0.5270**    | **0.6957**    | 0.7173        | <u>0.8176</u>  | 0.4939        | 0.6770         | **0.4774**    | **0.8617**    | **0.5177**    | **0.9120**    |

All configurations use three matched source runs, the same warm initialization within a run and the same public time indices. SMD averages its 28 devices before averaging training repetitions. Full-precision means, sample standard deviations and paired contrasts accompany the table. Bold and underline identify the best and second distinct displayed means within a panel.
