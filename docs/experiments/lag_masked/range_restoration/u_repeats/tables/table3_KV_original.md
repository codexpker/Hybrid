SMD is an equal-device macro within seed. SD is over matched network seeds. QUERY labels are post-seal only. Group-mean values use separately matched source training.

| domain   | contrast           |        AP |   ROC-AUC |    VUS-PR |   VUS-ROC |    AP_sd |   ROC_AUC_sd |   VUS_PR_sd |   VUS_ROC_sd |   training_seeds |
|:---------|:-------------------|----------:|----------:|----------:|----------:|---------:|-------------:|------------:|-------------:|-----------------:|
| PSM      | C minus group mean |  0.010860 |  0.015325 |  0.011283 |  0.013938 | 0.008497 |     0.009701 |    0.012403 |     0.009379 |                3 |
| SMD      | C minus group mean |  0.013488 |  0.011313 |  0.021760 |  0.008931 | 0.002784 |     0.003843 |    0.007402 |     0.003625 |                3 |
| SWaT     | C minus group mean | -0.003063 |  0.004390 | -0.005412 | -0.000752 | 0.003271 |     0.006116 |    0.010906 |     0.016860 |                3 |
