# Audited LEFT adaptation reference

The complete pre-existing SMD28 multi-source LEFT banks were located and re-evaluated. Three archived LEFT endpoints and six MMA/C endpoints are evaluated on the same time indices within each task. This is a single training seed. LEFT uses native retrospective scores available at the end of its nonoverlapping 192-point tile. The MMA/C scores are endpoint scores. Training pools, widths and target exposure remain method-specific.

| domain   | method               |       AP |   ROC_AUC |   VUS_PR |   VUS_ROC |
|:---------|:---------------------|---------:|----------:|---------:|----------:|
| PSM      | LEFT multi-source Z  | 0.504839 |  0.724752 | 0.516162 |  0.735922 |
| PSM      | LEFT target U        | 0.582461 |  0.769751 | 0.590086 |  0.782478 |
| PSM      | LEFT source-replay U | 0.598038 |  0.767995 | 0.597514 |  0.783211 |
| PSM      | MMA Z                | 0.433076 |  0.641847 | 0.473079 |  0.682757 |
| PSM      | MMA U                | 0.454465 |  0.671845 | 0.496760 |  0.714137 |
| PSM      | MMA S                | 0.439721 |  0.646310 | 0.480707 |  0.687442 |
| PSM      | Ours Z               | 0.489430 |  0.690714 | 0.538016 |  0.733000 |
| PSM      | Ours U               | 0.494680 |  0.703396 | 0.548086 |  0.746154 |
| PSM      | Ours S               | 0.500994 |  0.700616 | 0.548396 |  0.741561 |
| SWaT     | LEFT multi-source Z  | 0.791359 |  0.842269 | 0.630793 |  0.734052 |
| SWaT     | LEFT target U        | 0.779990 |  0.841614 | 0.632900 |  0.744609 |
| SWaT     | LEFT source-replay U | 0.786150 |  0.841917 | 0.633950 |  0.740241 |
| SWaT     | MMA Z                | 0.785397 |  0.849907 | 0.648722 |  0.786225 |
| SWaT     | MMA U                | 0.782833 |  0.847827 | 0.657156 |  0.792089 |
| SWaT     | MMA S                | 0.784940 |  0.848363 | 0.642036 |  0.773158 |
| SWaT     | Ours Z               | 0.788208 |  0.853746 | 0.643801 |  0.761788 |
| SWaT     | Ours U               | 0.787323 |  0.847759 | 0.640630 |  0.760010 |
| SWaT     | Ours S               | 0.785660 |  0.851220 | 0.643909 |  0.760931 |
| SMD      | LEFT multi-source Z  | 0.559194 |  0.873958 | 0.603391 |  0.916197 |
| SMD      | LEFT target U        | 0.572191 |  0.889270 | 0.618519 |  0.924965 |
| SMD      | LEFT source-replay U | 0.576607 |  0.896698 | 0.623066 |  0.928286 |
| SMD      | MMA Z                | 0.498207 |  0.842430 | 0.527635 |  0.899717 |
| SMD      | MMA U                | 0.509252 |  0.852110 | 0.543410 |  0.907287 |
| SMD      | MMA S                | 0.498471 |  0.841508 | 0.527859 |  0.898807 |
| SMD      | Ours Z               | 0.512354 |  0.851850 | 0.545560 |  0.907157 |
| SMD      | Ours U               | 0.529456 |  0.869467 | 0.568910 |  0.920086 |
| SMD      | Ours S               | 0.511996 |  0.852536 | 0.545646 |  0.908059 |

PSM and SWaT retain the full registered C QUERY. SMD uses the per-device coverage intersection because the LEFT banks omit their incomplete final tile. The original C full-QUERY results are preserved in the main three-seed panel. Relative changes below describe these archived training programs. LEFT U and C U have different exposure/regularization schedules, and their comparison does not isolate a single architecture operation.

|                                             |        AP |   ROC_AUC |    VUS_PR |   VUS_ROC |
|:--------------------------------------------|----------:|----------:|----------:|----------:|
| ('PSM', 'C U minus A U')                    |  0.040215 |  0.031552 |  0.051326 |  0.032017 |
| ('PSM', 'C U minus C S')                    | -0.006314 |  0.002781 | -0.000310 |  0.004593 |
| ('PSM', 'C U minus C Z')                    |  0.005250 |  0.012682 |  0.010070 |  0.013154 |
| ('PSM', 'C U minus LEFT replay')            | -0.103357 | -0.064598 | -0.049428 | -0.037057 |
| ('PSM', 'LEFT ordinary minus LEFT source')  |  0.077623 |  0.044999 |  0.073924 |  0.046556 |
| ('PSM', 'LEFT replay minus LEFT ordinary')  |  0.015576 | -0.001756 |  0.007428 |  0.000733 |
| ('PSM', 'LEFT replay minus LEFT source')    |  0.093199 |  0.043243 |  0.081352 |  0.047289 |
| ('SMD', 'C U minus A U')                    |  0.020204 |  0.017357 |  0.025500 |  0.012800 |
| ('SMD', 'C U minus C S')                    |  0.017460 |  0.016931 |  0.023264 |  0.012028 |
| ('SMD', 'C U minus C Z')                    |  0.017102 |  0.017617 |  0.023350 |  0.012930 |
| ('SMD', 'C U minus LEFT replay')            | -0.047151 | -0.027231 | -0.054156 | -0.008200 |
| ('SMD', 'LEFT ordinary minus LEFT source')  |  0.012997 |  0.015312 |  0.015128 |  0.008767 |
| ('SMD', 'LEFT replay minus LEFT ordinary')  |  0.004416 |  0.007428 |  0.004547 |  0.003322 |
| ('SMD', 'LEFT replay minus LEFT source')    |  0.017413 |  0.022740 |  0.019675 |  0.012089 |
| ('SWAT', 'C U minus A U')                   |  0.004491 | -0.000068 | -0.016526 | -0.032079 |
| ('SWAT', 'C U minus C S')                   |  0.001664 | -0.003461 | -0.003279 | -0.000921 |
| ('SWAT', 'C U minus C Z')                   | -0.000885 | -0.005988 | -0.003171 | -0.001779 |
| ('SWAT', 'C U minus LEFT replay')           |  0.001173 |  0.005841 |  0.006680 |  0.019769 |
| ('SWAT', 'LEFT ordinary minus LEFT source') | -0.011369 | -0.000655 |  0.002107 |  0.010557 |
| ('SWAT', 'LEFT replay minus LEFT ordinary') |  0.006160 |  0.000304 |  0.001050 | -0.004368 |
| ('SWAT', 'LEFT replay minus LEFT source')   | -0.005209 | -0.000351 |  0.003157 |  0.006189 |

[Exact per-task rows](entity.csv) · [Checkpoints, source pools, scaling and score availability](identity.csv) · [Per-device paired differences](entity_pairs.csv)
