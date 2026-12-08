Absolute metrics use [0,1]. New and strict paired results use only network seed2025; no training-seed SD is invented. SMD averages all28 device metrics equally. Device dispersion is not seed dispersion. QUERY labels are post-seal explanation only.

| endpoint      | role   |   windows |    outer |   trigger_rate |   mean_abs_repair |   raw_hidden_mse |   deployed_hidden_mse |   raw_to_deployed_prediction_mae |
|:--------------|:-------|----------:|---------:|---------------:|------------------:|-----------------:|----------------------:|---------------------------------:|
| raw           | fit    |       256 | 0.233468 |       0.000000 |          0.000000 |         0.221128 |              0.221128 |                         0.000000 |
| raw           | select |       256 | 0.076539 |       0.000000 |          0.000000 |         0.064205 |              0.064205 |                         0.000000 |
| repair        | fit    |       256 | 0.303121 |       0.008891 |          0.024246 |         0.224614 |              0.290769 |                         0.015479 |
| repair        | select |       256 | 0.098779 |       0.005381 |          0.008733 |         0.068358 |              0.086432 |                         0.008543 |
| raw_N_SWAT    | fit    |       256 | 0.058775 |       0.000000 |          0.000000 |         0.046458 |              0.046458 |                         0.000000 |
| raw_N_SWAT    | select |       256 | 0.042518 |       0.000000 |          0.000000 |         0.030210 |              0.030210 |                         0.000000 |
| repair_N_SWAT | fit    |       256 | 0.109740 |       0.006417 |          0.016141 |         0.066534 |              0.097414 |                         0.013461 |
| repair_N_SWAT | select |       256 | 0.048874 |       0.004898 |          0.008606 |         0.044597 |              0.036559 |                         0.007908 |
