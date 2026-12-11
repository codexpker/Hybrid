**Table 2. Target learning on the isolated query interval.**

**Mixed target learning**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | Z         | Source           | 0.4356        | 0.6454        | 0.4769        | 0.6859        | **0.7861**    | 0.8520         | <u>0.6586</u> | **0.7962**     | 0.4991        | 0.8429        | 0.5275        | 0.9000        |
| MMA      | S         | Source           | 0.4328        | 0.6437        | 0.4748        | 0.6847        | <u>0.7852</u> | 0.8493         | 0.6545        | 0.7889         | 0.4995        | 0.8428        | 0.5289        | 0.8999        |
| MMA      | U         | Source           | 0.4531        | 0.6695        | 0.4963        | 0.7119        | 0.7825        | 0.8481         | **0.6588**    | <u>0.7939</u>  | 0.5100        | <u>0.8526</u> | 0.5427        | 0.9072        |
| Ours     | Z         | Source           | <u>0.4954</u> | 0.6926        | <u>0.5413</u> | 0.7332        | 0.7848        | **0.8543**     | 0.6373        | 0.7599         | <u>0.5153</u> | 0.8509        | <u>0.5485</u> | 0.9072        |
| Ours     | S         | Source           | **0.5023**    | **0.6991**    | **0.5473**    | **0.7390**    | 0.7846        | <u>0.8538</u>  | 0.6419        | 0.7623         | 0.5137        | 0.8525        | 0.5463        | <u>0.9081</u> |
| Ours     | U         | Source           | 0.4887        | <u>0.6948</u> | 0.5404        | <u>0.7378</u> | 0.7849        | 0.8494         | 0.6452        | 0.7738         | **0.5276**    | **0.8678**    | **0.5663**    | **0.9176**    |

**Target-only normal training**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP   | SMD ROC-AUC   | SMD VUS-PR   | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:---------|:--------------|:-------------|:--------------|
| MMA      | N         | Source           | 0.4590        | 0.6663        | 0.4994        | 0.7081        | 0.7818        | 0.8467         | **0.6559**    | 0.7875         | —        | —             | —            | —             |
| MMA      | N         | Random           | <u>0.5049</u> | <u>0.6934</u> | <u>0.5409</u> | <u>0.7309</u> | <u>0.8069</u> | **0.8718**     | <u>0.6517</u> | **0.8030**     | —        | —             | —            | —             |
| Ours     | N         | Source           | 0.4759        | 0.6795        | 0.5241        | 0.7223        | 0.7807        | 0.8493         | 0.6472        | 0.7707         | —        | —             | —            | —             |
| Ours     | N         | Random           | **0.5151**    | **0.7037**    | **0.5523**    | **0.7408**    | **0.8076**    | <u>0.8717</u>  | 0.6498        | <u>0.7976</u>  | —        | —             | —            | —             |

**Fixed-event support and matched references**

| Method   | Setting   | Initialization   | PSM AP        | PSM ROC-AUC   | PSM VUS-PR    | PSM VUS-ROC   | SWaT AP       | SWaT ROC-AUC   | SWaT VUS-PR   | SWaT VUS-ROC   | SMD AP        | SMD ROC-AUC   | SMD VUS-PR    | SMD VUS-ROC   |
|:---------|:----------|:-----------------|:--------------|:--------------|:--------------|:--------------|:--------------|:---------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| MMA      | Z         | Source           | 0.4356        | 0.6454        | 0.4769        | 0.6859        | 0.7861        | 0.8520         | <u>0.6586</u> | **0.7962**     | 0.5410        | <u>0.8354</u> | 0.5309        | 0.8932        |
| MMA      | S         | Source           | 0.4328        | 0.6437        | 0.4748        | 0.6847        | 0.7852        | 0.8493         | 0.6545        | 0.7889         | 0.5421        | 0.8349        | 0.5324        | 0.8927        |
| MMA      | U         | Source           | 0.4531        | 0.6695        | 0.4963        | 0.7119        | 0.7825        | 0.8481         | **0.6588**    | <u>0.7939</u>  | 0.5450        | 0.8342        | 0.5422        | 0.8952        |
| MMA      | Support   | Source           | 0.4629        | 0.6717        | 0.5041        | 0.7118        | 0.7845        | 0.8423         | 0.6373        | 0.7497         | —             | —             | —             | —             |
| MMA      | F         | Source           | **0.5532**    | **0.7352**    | **0.5969**    | **0.7739**    | 0.7774        | 0.8322         | 0.5319        | 0.6849         | —             | —             | —             | —             |
| MMA      | F         | Random           | 0.4545        | 0.6955        | 0.4674        | 0.6991        | <u>0.7884</u> | 0.8445         | 0.5435        | 0.6934         | —             | —             | —             | —             |
| Ours     | Z         | Source           | 0.4954        | 0.6926        | 0.5413        | 0.7332        | 0.7848        | <u>0.8543</u>  | 0.6373        | 0.7599         | <u>0.5588</u> | 0.8244        | 0.5638        | 0.8921        |
| Ours     | S         | Source           | 0.5023        | 0.6991        | 0.5473        | 0.7390        | 0.7846        | 0.8538         | 0.6419        | 0.7623         | 0.5579        | 0.8282        | <u>0.5647</u> | <u>0.8953</u> |
| Ours     | U         | Source           | 0.4887        | 0.6948        | 0.5404        | 0.7378        | 0.7849        | 0.8494         | 0.6452        | 0.7738         | **0.5766**    | **0.8526**    | **0.5917**    | **0.9095**    |
| Ours     | Support   | Source           | 0.4892        | 0.6931        | 0.5338        | 0.7337        | 0.7845        | 0.8477         | 0.5965        | 0.7238         | —             | —             | —             | —             |
| Ours     | F         | Source           | <u>0.5342</u> | <u>0.7327</u> | <u>0.5787</u> | <u>0.7701</u> | 0.7754        | 0.8390         | 0.5902        | 0.7151         | —             | —             | —             | —             |
| Ours     | F         | Random           | 0.4471        | 0.6602        | 0.4540        | 0.6706        | **0.8057**    | **0.8645**     | 0.5981        | 0.7555         | —             | —             | —             | —             |

Results average three matched training repetitions on the isolated query interval. Z, S and U use all 28 SMD devices in the mixed-learning panel and the same ten eligible devices as F in the fixed-event panel. Normal training uses all 28 devices, with identical target exposure for both initializations. The labeled support event stays fixed across repetitions. A dash denotes an unavailable complete cohort. Sample standard deviations and device-level pairs accompany the table. Bold and underline identify the best and second distinct displayed means within a panel.
