**Table 1. Public detection by training permission.**

**Frozen after shared normal-source training**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | Z         | Source           | <u>0.4424</u> | <u>0.6156</u> | <u>0.4789</u> | <u>0.6565</u> | **0.7193**    | **0.8176**     | **0.5211**    | **0.7101**     | <u>0.4542</u> | <u>0.8403</u> | <u>0.4867</u> | <u>0.8962</u> |
| Ours     | Z         | Source           | **0.4851**    | **0.6527**    | **0.5270**    | **0.6957**    | <u>0.7173</u> | **0.8176**     | <u>0.4939</u> | <u>0.6770</u>  | **0.4774**    | **0.8617**    | **0.5177**    | **0.9120**    |

**Frozen external checkpoints**

| Method    | Setting   | Initialization   | PSM AP   | PSM ROC-AUC   | PSM VUS-PR   | PSM VUS-ROC   | SWaT AP   | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP   | SMD ROC-AUC   | SMD VUS-PR   | SMD VUS-ROC   |
|:----------|:----------|:-----------------|:---------|:--------------|:-------------|:--------------|:----------|:---------------|:--------------|:---------------|:---------|:--------------|:-------------|:--------------|
| DADA      | Frozen    | Released         | 0.3966   | 0.6041        | 0.4405       | 0.6512        | 0.5078    | 0.7993         | 0.4349        | 0.7648         | 0.4152   | 0.8503        | 0.4756       | 0.8987        |
| TimeRCD   | Frozen    | Released         | 0.3032   | 0.4765        | 0.3499       | 0.5323        | 0.2174    | 0.6765         | 0.2089        | 0.6409         | 0.4740   | 0.8592        | 0.5169       | 0.9094        |
| TimeRadar | Frozen    | Released         | 0.4941   | 0.7147        | 0.4624       | 0.6541        | 0.7342    | 0.8396         | 0.4755        | 0.6714         | 0.4450   | 0.8119        | 0.4674       | 0.8688        |

**External methods trained on target normals**

| Method              | Setting   | Initialization   | PSM AP   | PSM ROC-AUC   | PSM VUS-PR   | PSM VUS-ROC   | SWaT AP   | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP   | SMD ROC-AUC   | SMD VUS-PR   | SMD VUS-ROC   |
|:--------------------|:----------|:-----------------|:---------|:--------------|:-------------|:--------------|:----------|:---------------|:--------------|:---------------|:---------|:--------------|:-------------|:--------------|
| LEFT                | Normal    | Random           | 0.5774   | 0.7754        | 0.5746       | 0.7849        | 0.5439    | 0.8207         | 0.5347        | 0.8091         | 0.4993   | 0.8776        | 0.5426       | 0.9173        |
| PCA                 | Normal    | n/a              | 0.5347   | 0.7920        | 0.5292       | 0.7657        | 0.7144    | 0.8118         | 0.3501        | 0.5455         | 0.3729   | 0.7387        | 0.3761       | 0.8091        |
| Anomaly Transformer | Normal    | Random           | 0.2808   | 0.4993        | 0.3067       | 0.5066        | 0.1225    | 0.4824         | 0.1193        | 0.4874         | 0.0515   | 0.5035        | 0.0662       | 0.5161        |
| GDN                 | Normal    | Random           | 0.4156   | 0.6868        | 0.4246       | 0.6610        | 0.1270    | 0.5257         | 0.1370        | 0.4610         | 0.4202   | 0.8204        | 0.4439       | 0.8643        |
| TranAD              | Normal    | Random           | 0.4592   | 0.5949        | 0.3858       | 0.5373        | 0.1191    | 0.5206         | 0.1431        | 0.4195         | 0.3962   | 0.7735        | 0.3300       | 0.8157        |

**CATCH coverage intersection**

| Method   | Setting   | Initialization   | PSM AP   | PSM ROC-AUC   | PSM VUS-PR   | PSM VUS-ROC   | SWaT AP   | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP   | SMD ROC-AUC   | SMD VUS-PR   | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:---------|:--------------|:-------------|:--------------|:----------|:---------------|:--------------|:---------------|:---------|:--------------|:-------------|:--------------|
| Ours     | Z         | Source           | 0.4851   | 0.6527        | 0.5270       | 0.6957        | 0.7177    | 0.8181         | 0.4949        | 0.6777         | 0.4774   | 0.8617        | 0.5177       | 0.9120        |
| CATCH    | Normal    | Random           | 0.4373   | 0.6461        | 0.5276       | 0.6956        | 0.1512    | 0.3442         | 0.1611        | 0.3622         | 0.4474   | 0.9107        | 0.5197       | 0.9384        |

**Target-only normal training**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | N         | Source           | <u>0.4504</u> | <u>0.6219</u> | <u>0.4915</u> | <u>0.6672</u> | **0.7156**    | <u>0.8152</u>  | **0.5288**    | **0.7193**     | <u>0.4548</u> | <u>0.8511</u> | <u>0.4894</u> | <u>0.9045</u> |
| MMA      | N         | Random           | <u>0.4879</u> | <u>0.6467</u> | <u>0.5249</u> | <u>0.6877</u> | <u>0.7371</u> | **0.8324**     | **0.5085**    | **0.7028**     | <u>0.4417</u> | <u>0.8376</u> | <u>0.4643</u> | <u>0.8918</u> |
| Ours     | N         | Source           | **0.4670**    | **0.6365**    | **0.5129**    | **0.6832**    | <u>0.7147</u> | **0.8159**     | <u>0.5137</u> | <u>0.6975</u>  | **0.4797**    | **0.8696**    | **0.5133**    | **0.9153**    |
| Ours     | N         | Random           | **0.4997**    | **0.6596**    | **0.5357**    | **0.6997**    | **0.7378**    | **0.8324**     | <u>0.5058</u> | <u>0.6970</u>  | **0.4614**    | **0.8525**    | **0.4847**    | **0.9025**    |

Higher is better for all four metrics. MMA and Ours average three training repetitions. LEFT, Anomaly Transformer, GDN and TranAD have one run. PCA is deterministic and frozen external methods use their released weights. CATCH has three repetitions on PSM and one on each other dataset. The CATCH comparison uses its own intersection. SMD averages 28 devices within each repetition. Full-precision means, sample standard deviations, context and availability accompany the table. Bold and underline mark the best and second distinct displayed means only for MMA and Ours at matched permissions and initialization.
