**Table 1. Anomaly detection on the public test intervals. Each block specifies the data available for training.**


*Released checkpoints without target weight updates*

| Method | Scoring | PSM AP | PSM ROC-AUC | PSM VUS-PR | PSM VUS-ROC | SWaT AP | SWaT ROC-AUC | SWaT VUS-PR | SWaT VUS-ROC | SMD AP | SMD ROC-AUC | SMD VUS-PR | SMD VUS-ROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DADA | Block | 0.3966 | 0.6041 | 0.4405 | 0.6512 | 0.5078 | 0.7993 | 0.4349 | 0.7648 | 0.4152 | 0.8503 | 0.4756 | 0.8987 |
| TimeRCD | Block | 0.3032 | 0.4765 | 0.3499 | 0.5323 | 0.2174 | 0.6765 | 0.2089 | 0.6409 | 0.4740 | 0.8592 | 0.5169 | 0.9094 |
| TimeRadar | Endpoint | 0.4941 | 0.7147 | 0.4624 | 0.6541 | 0.7342 | 0.8396 | 0.4755 | 0.6714 | 0.4450 | 0.8119 | 0.4674 | 0.8688 |

*Models fitted to normal target data*

| Method | Scoring | PSM AP | PSM ROC-AUC | PSM VUS-PR | PSM VUS-ROC | SWaT AP | SWaT ROC-AUC | SWaT VUS-PR | SWaT VUS-ROC | SMD AP | SMD ROC-AUC | SMD VUS-PR | SMD VUS-ROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PCA | Point | 0.5347 | 0.7920 | 0.5292 | 0.7657 | 0.7144 | 0.8118 | 0.3501 | 0.5455 | 0.3729 | 0.7387 | 0.3761 | 0.8091 |
| GDN | Endpoint | 0.4156 | 0.6868 | 0.4246 | 0.6610 | 0.1270 | 0.5257 | 0.1370 | 0.4610 | 0.4202 | 0.8204 | 0.4439 | 0.8643 |
| TranAD | Endpoint | 0.4592 | 0.5949 | 0.3858 | 0.5373 | 0.1191 | 0.5206 | 0.1431 | 0.4195 | 0.3962 | 0.7735 | 0.3300 | 0.8157 |
| Anomaly Transformer | Block | 0.2808 | 0.4993 | 0.3067 | 0.5066 | 0.1225 | 0.4824 | 0.1193 | 0.4874 | 0.0515 | 0.5035 | 0.0662 | 0.5161 |
| LEFT | Block | 0.5774 | 0.7754 | 0.5746 | 0.7849 | 0.5439 | 0.8207 | 0.5347 | 0.8091 | 0.4993 | 0.8776 | 0.5426 | 0.9173 |

*Frozen after pretraining on normal TEP and HAI data*

| Method | Scoring | PSM AP | PSM ROC-AUC | PSM VUS-PR | PSM VUS-ROC | SWaT AP | SWaT ROC-AUC | SWaT VUS-PR | SWaT VUS-ROC | SMD AP | SMD ROC-AUC | SMD VUS-PR | SMD VUS-ROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MMA | Endpoint | 0.4424 | 0.6156 | 0.4789 | 0.6565 | **0.7193** | 0.8176 | **0.5211** | **0.7101** | 0.4542 | 0.8403 | 0.4867 | 0.8962 |
| Ours | Endpoint | **0.4851** | **0.6527** | **0.5270** | **0.6957** | 0.7173 | 0.8176 | 0.4939 | 0.6770 | **0.4774** | **0.8617** | **0.5177** | **0.9120** |

*Normal target training from random initialization*

| Method | Scoring | PSM AP | PSM ROC-AUC | PSM VUS-PR | PSM VUS-ROC | SWaT AP | SWaT ROC-AUC | SWaT VUS-PR | SWaT VUS-ROC | SMD AP | SMD ROC-AUC | SMD VUS-PR | SMD VUS-ROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MMA | Endpoint | 0.4879 | 0.6467 | 0.5249 | 0.6877 | 0.7371 | 0.8324 | **0.5085** | **0.7028** | 0.4417 | 0.8376 | 0.4643 | 0.8918 |
| Ours | Endpoint | **0.4997** | **0.6596** | **0.5357** | **0.6997** | **0.7378** | 0.8324 | 0.5058 | 0.6970 | **0.4614** | **0.8525** | **0.4847** | **0.9025** |

*Normal target training from a pretrained source model*

| Method | Scoring | PSM AP | PSM ROC-AUC | PSM VUS-PR | PSM VUS-ROC | SWaT AP | SWaT ROC-AUC | SWaT VUS-PR | SWaT VUS-ROC | SMD AP | SMD ROC-AUC | SMD VUS-PR | SMD VUS-ROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MMA | Endpoint | 0.4504 | 0.6219 | 0.4915 | 0.6672 | **0.7156** | 0.8152 | **0.5288** | **0.7193** | 0.4548 | 0.8511 | 0.4894 | 0.9045 |
| Ours | Endpoint | **0.4670** | **0.6365** | **0.5129** | **0.6832** | 0.7147 | **0.8159** | 0.5137 | 0.6975 | **0.4797** | **0.8696** | **0.5133** | **0.9153** |

*Common timestamps available to CATCH and the frozen proposed model*

| Method | Scoring | PSM AP | PSM ROC-AUC | PSM VUS-PR | PSM VUS-ROC | SWaT AP | SWaT ROC-AUC | SWaT VUS-PR | SWaT VUS-ROC | SMD AP | SMD ROC-AUC | SMD VUS-PR | SMD VUS-ROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CATCH | Block | 0.4373 | 0.6461 | 0.5276 | 0.6956 | 0.1512 | 0.3442 | 0.1611 | 0.3622 | 0.4474 | 0.9107 | 0.5197 | 0.9384 |
| Ours | Endpoint | 0.4851 | 0.6527 | 0.5270 | 0.6957 | 0.7177 | 0.8181 | 0.4949 | 0.6777 | 0.4774 | 0.8617 | 0.5177 | 0.9120 |

ROC, V-PR and V-ROC denote ROC-AUC, VUS-PR and VUS-ROC. Bold marks the higher displayed mean in each matched pair. Block scores are available when the containing window closes. MMA and Ours use three runs, CATCH uses three on PSM and one elsewhere, and LEFT, GDN, TranAD and Anomaly Transformer use one. CATCH trains on target normals. SMD gives equal weight to all 28 machines per run.


*Frozen transfer to SKAB across 33 eligible experiments on a single testbed*

| Method | AP | ROC_AUC | VUS_PR | VUS_ROC |
|---|---|---|---|---|
| MMA | 0.6749 | 0.7353 | 0.7047 | 0.7687 |
| Synchronous time-domain read | **0.6782** | **0.7429** | **0.7088** | **0.7761** |
| Full model | 0.6721 | 0.7375 | 0.7043 | 0.7723 |

SKAB means give equal weight to experiments after averaging two-class segments within each experiment. Bold marks the highest mean per column. Scaling uses 8,833 earlier normal observations. All network weights remain frozen.
