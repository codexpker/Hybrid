**Table 1. Public detection by training permission.**

**Frozen after shared normal-source training**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | Z         | Source           | <u>0.4424</u> | <u>0.6156</u> | <u>0.4789</u> | <u>0.6565</u> | **0.7193**    | **0.8176**     | **0.5211**    | **0.7101**     | <u>0.4542</u> | <u>0.8403</u> | <u>0.4867</u> | <u>0.8962</u> |
| Ours     | Z         | Source           | **0.4851**    | **0.6527**    | **0.5270**    | **0.6957**    | <u>0.7173</u> | **0.8176**     | <u>0.4939</u> | <u>0.6770</u>  | **0.4774**    | **0.8617**    | **0.5177**    | **0.9120**    |

**Frozen external checkpoints**

| Method    | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:----------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| DADA      | Frozen    | Released         | <u>0.3966</u> | <u>0.6041</u> | <u>0.4405</u> | <u>0.6512</u> | <u>0.5078</u> | <u>0.7993</u>  | <u>0.4349</u> | **0.7648**     | 0.4152        | <u>0.8503</u> | <u>0.4756</u> | <u>0.8987</u> |
| TimeRCD   | Frozen    | Released         | 0.3032        | 0.4765        | 0.3499        | 0.5323        | 0.2174        | 0.6765         | 0.2089        | 0.6409         | **0.4740**    | **0.8592**    | **0.5169**    | **0.9094**    |
| TimeRadar | Frozen    | Released         | **0.4941**    | **0.7147**    | **0.4624**    | **0.6541**    | **0.7342**    | **0.8396**     | **0.4755**    | <u>0.6714</u>  | <u>0.4450</u> | 0.8119        | 0.4674        | 0.8688        |

**External methods trained on target normals**

| Method              | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:--------------------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| LEFT                | Normal    | Random           | **0.5774**    | <u>0.7754</u> | **0.5746**    | **0.7849**    | <u>0.5439</u> | **0.8207**     | **0.5347**    | **0.8091**     | **0.4993**    | **0.8776**    | **0.5426**    | **0.9173**    |
| PCA                 | Normal    | n/a              | <u>0.5347</u> | **0.7920**    | <u>0.5292</u> | <u>0.7657</u> | **0.7144**    | <u>0.8118</u>  | <u>0.3501</u> | <u>0.5455</u>  | 0.3729        | 0.7387        | 0.3761        | 0.8091        |
| Anomaly Transformer | Normal    | Random           | 0.2808        | 0.4993        | 0.3067        | 0.5066        | 0.1225        | 0.4824         | 0.1193        | 0.4874         | 0.0515        | 0.5035        | 0.0662        | 0.5161        |
| GDN                 | Normal    | Random           | 0.4156        | 0.6868        | 0.4246        | 0.6610        | 0.1270        | 0.5257         | 0.1370        | 0.4610         | <u>0.4202</u> | <u>0.8204</u> | <u>0.4439</u> | <u>0.8643</u> |
| TranAD              | Normal    | Random           | 0.4592        | 0.5949        | 0.3858        | 0.5373        | 0.1191        | 0.5206         | 0.1431        | 0.4195         | 0.3962        | 0.7735        | 0.3300        | 0.8157        |

**CATCH coverage intersection**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| Ours     | Z         | Source           | **0.4851**    | **0.6527**    | <u>0.5270</u> | **0.6957**    | **0.7177**    | **0.8181**     | **0.4949**    | **0.6777**     | **0.4774**    | <u>0.8617</u> | <u>0.5177</u> | <u>0.9120</u> |
| CATCH    | Normal    | Random           | <u>0.4373</u> | <u>0.6461</u> | **0.5276**    | <u>0.6956</u> | <u>0.1512</u> | <u>0.3442</u>  | <u>0.1611</u> | <u>0.3622</u>  | <u>0.4474</u> | **0.9107**    | **0.5197**    | **0.9384**    |

**Target-only normal training**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | N         | Source           | 0.4504        | 0.6219        | 0.4915        | 0.6672        | 0.7156        | 0.8152         | **0.5288**    | **0.7193**     | 0.4548        | 0.8511        | <u>0.4894</u> | <u>0.9045</u> |
| MMA      | N         | Random           | <u>0.4879</u> | <u>0.6467</u> | <u>0.5249</u> | <u>0.6877</u> | <u>0.7371</u> | **0.8324**     | 0.5085        | <u>0.7028</u>  | 0.4417        | 0.8376        | 0.4643        | 0.8918        |
| Ours     | N         | Source           | 0.4670        | 0.6365        | 0.5129        | 0.6832        | 0.7147        | <u>0.8159</u>  | <u>0.5137</u> | 0.6975         | **0.4797**    | **0.8696**    | **0.5133**    | **0.9153**    |
| Ours     | N         | Random           | **0.4997**    | **0.6596**    | **0.5357**    | **0.6997**    | **0.7378**    | **0.8324**     | 0.5058        | 0.6970         | <u>0.4614</u> | <u>0.8525</u> | 0.4847        | 0.9025        |

Higher is better for all four metrics. MMA and Ours average three training repetitions. LEFT, Anomaly Transformer, GDN and TranAD have one run. PCA is deterministic and frozen external methods use their released weights. CATCH has three repetitions on PSM and one on each other dataset. The CATCH comparison uses its own intersection. SMD averages 28 devices within each repetition. Full-precision means, sample standard deviations, context and availability accompany the table. Bold and underline identify the best and second distinct displayed means within a panel.
