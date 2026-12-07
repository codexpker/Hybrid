Metrics use raw [0,1] units. SD, where present, is the sample SD across the declared training/adaptation seeds, never across SMD devices. A blank SD denotes one result. SMD first averages all 28 devices inside each seed. The shared endpoint axis does not make context, training rights, model size or release time identical.

| domain   | model   | mode                   | training                              |   entities |   training_seeds |       AP |   ROC_AUC |   VUS_PR |   VUS_ROC |
|:---------|:--------|:-----------------------|:--------------------------------------|-----------:|-----------------:|---------:|----------:|---------:|----------:|
| SMD      | PCA     | Target-normal training | Target normal FIT-only scaler and PCA |         28 |                0 | 0.437193 |  0.781487 | 0.441099 |  0.845535 |
| SWaT     | PCA     | Target-normal training | Target normal FIT-only scaler and PCA |          1 |                0 | 0.785448 |  0.848335 | 0.478511 |  0.623652 |
