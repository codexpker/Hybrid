**Table 2. Performance on held-out target intervals. Each pair compares the two methods under the same training conditions.**


*Mixed unlabeled adaptation and its controls*

| Training condition | Method | PSM AP | PSM ROC-AUC | PSM VUS-PR | PSM VUS-ROC | SWaT AP | SWaT ROC-AUC | SWaT VUS-PR | SWaT VUS-ROC | SMD AP | SMD ROC-AUC | SMD VUS-PR | SMD VUS-ROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Frozen source (Z) | MMA | 0.4356 | 0.6454 | 0.4769 | 0.6859 | **0.7861** | 0.8520 | **0.6586** | **0.7962** | 0.4991 | 0.8429 | 0.5275 | 0.9000 |
|  | Ours | **0.4954** | **0.6926** | **0.5413** | **0.7332** | 0.7848 | **0.8543** | 0.6373 | 0.7599 | **0.5153** | **0.8509** | **0.5485** | **0.9072** |
| Source continuation (S) | MMA | 0.4328 | 0.6437 | 0.4748 | 0.6847 | **0.7852** | 0.8493 | **0.6545** | **0.7889** | 0.4995 | 0.8428 | 0.5289 | 0.8999 |
|  | Ours | **0.5023** | **0.6991** | **0.5473** | **0.7390** | 0.7846 | **0.8538** | 0.6419 | 0.7623 | **0.5137** | **0.8525** | **0.5463** | **0.9081** |
| Mixed unlabeled (U) | MMA | 0.4531 | 0.6695 | 0.4963 | 0.7119 | 0.7825 | 0.8481 | **0.6588** | **0.7939** | 0.5100 | 0.8526 | 0.5427 | 0.9072 |
|  | Ours | **0.4887** | **0.6948** | **0.5404** | **0.7378** | **0.7849** | **0.8494** | 0.6452 | 0.7738 | **0.5276** | **0.8678** | **0.5663** | **0.9176** |

*Normal target training (N) without source replay*

| Training condition | Method | PSM AP | PSM ROC-AUC | PSM VUS-PR | PSM VUS-ROC | SWaT AP | SWaT ROC-AUC | SWaT VUS-PR | SWaT VUS-ROC | SMD AP | SMD ROC-AUC | SMD VUS-PR | SMD VUS-ROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pretrained | MMA | 0.4590 | 0.6663 | 0.4994 | 0.7081 | **0.7818** | 0.8467 | **0.6559** | **0.7875** | 0.5011 | 0.8474 | 0.5377 | 0.9047 |
|  | Ours | **0.4759** | **0.6795** | **0.5241** | **0.7223** | 0.7807 | **0.8493** | 0.6472 | 0.7707 | **0.5227** | **0.8600** | **0.5552** | **0.9112** |
| From scratch | MMA | 0.5049 | 0.6934 | 0.5409 | 0.7309 | 0.8069 | **0.8718** | **0.6517** | **0.8030** | 0.4911 | 0.8389 | 0.5151 | 0.8958 |
|  | Ours | **0.5151** | **0.7037** | **0.5523** | **0.7408** | **0.8076** | 0.8717 | 0.6498 | 0.7976 | **0.5088** | **0.8492** | **0.5344** | **0.9026** |

*Single-event adaptation and its controls*

| Training condition | Method | PSM AP | PSM ROC-AUC | PSM VUS-PR | PSM VUS-ROC | SWaT AP | SWaT ROC-AUC | SWaT VUS-PR | SWaT VUS-ROC | SMD AP | SMD ROC-AUC | SMD VUS-PR | SMD VUS-ROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Normal support | MMA | 0.4629 | 0.6717 | 0.5041 | 0.7118 | 0.7845 | 0.8423 | **0.6373** | **0.7497** | 0.5380 | 0.8360 | 0.5267 | 0.8920 |
|  | Ours | **0.4892** | **0.6931** | **0.5338** | **0.7337** | 0.7845 | **0.8477** | 0.5965 | 0.7238 | **0.5590** | **0.8426** | **0.5669** | **0.9006** |
| One event (F), pretrained | MMA | **0.5532** | **0.7352** | **0.5969** | **0.7739** | **0.7774** | 0.8322 | 0.5319 | 0.6849 | 0.5329 | 0.8388 | 0.4947 | 0.8829 |
|  | Ours | 0.5342 | 0.7327 | 0.5787 | 0.7701 | 0.7754 | **0.8390** | **0.5902** | **0.7151** | **0.5827** | **0.8547** | **0.5838** | **0.9008** |
| One event, from scratch | MMA | **0.4545** | **0.6955** | **0.4674** | **0.6991** | 0.7884 | 0.8445 | 0.5435 | 0.6934 | 0.5152 | **0.8358** | 0.4745 | 0.8741 |
|  | Ours | 0.4471 | 0.6602 | 0.4540 | 0.6706 | **0.8057** | **0.8645** | **0.5981** | **0.7555** | **0.5264** | 0.8337 | **0.4960** | **0.8766** |

*SMD only. Matched references for the ten machines eligible for single-event adaptation*

| Method | Z AP | Z ROC-AUC | Z VUS-PR | Z VUS-ROC | S AP | S ROC-AUC | S VUS-PR | S VUS-ROC | U AP | U ROC-AUC | U VUS-PR | U VUS-ROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MMA | 0.5410 | **0.8354** | 0.5309 | **0.8932** | 0.5421 | **0.8349** | 0.5324 | 0.8927 | 0.5450 | 0.8342 | 0.5422 | 0.8952 |
| Ours | **0.5588** | 0.8244 | **0.5638** | 0.8921 | **0.5579** | 0.8282 | **0.5647** | **0.8953** | **0.5766** | **0.8526** | **0.5917** | **0.9095** |

Values are means over three paired training runs. Bold compares displayed means within each training condition. The first two blocks use all 28 SMD machines. The last two use the same ten eligible machines. PSM and SWaT retain the same evaluation intervals throughout. The labeled event stays fixed across runs for each eligible task. Randomly initialized event models retain source replay. Differences use unrounded means.
