Absolute metrics use [0,1]. New and strict paired results use only network seed2025; no training-seed SD is invented. SMD averages all28 device metrics equally. Device dispersion is not seed dispersion. QUERY labels are post-seal explanation only.

| domain   | target_mode   | readout                        |   devices |   training_seeds |       AP |   ROC-AUC |   VUS-PR |   VUS-ROC |
|:---------|:--------------|:-------------------------------|----------:|-----------------:|---------:|----------:|---------:|----------:|
| PSM      | U             | source_base_source_delta_score |         1 |                1 | 0.492155 |  0.693766 | 0.543324 |  0.734622 |
| PSM      | U             | source_base_target_delta_score |         1 |                1 | 0.433567 |  0.671681 | 0.490470 |  0.716913 |
| PSM      | U             | target_base_source_delta_score |         1 |                1 | 0.486043 |  0.688018 | 0.534420 |  0.728863 |
| PSM      | U             | target_base_target_delta_score |         1 |                1 | 0.437276 |  0.677846 | 0.492966 |  0.722557 |
| PSM      | U             | target_native_score            |         1 |                1 | 0.439178 |  0.679218 | 0.495153 |  0.723926 |
| SMD      | U             | source_base_source_delta_score |        28 |                1 | 0.486674 |  0.848981 | 0.553610 |  0.892842 |
| SMD      | U             | source_base_target_delta_score |        28 |                1 | 0.492803 |  0.867027 | 0.567210 |  0.915624 |
| SMD      | U             | target_base_source_delta_score |        28 |                1 | 0.487547 |  0.851064 | 0.554834 |  0.894302 |
| SMD      | U             | target_base_target_delta_score |        28 |                1 | 0.494463 |  0.869674 | 0.569538 |  0.916581 |
| SMD      | U             | target_native_score            |        28 |                1 | 0.494400 |  0.869951 | 0.569841 |  0.916665 |
| SWaT     | N             | source_base_source_delta_score |         1 |                1 | 0.777798 |  0.860809 | 0.613766 |  0.760726 |
| SWaT     | N             | source_base_target_delta_score |         1 |                1 | 0.351958 |  0.807886 | 0.348824 |  0.761250 |
| SWaT     | N             | target_base_source_delta_score |         1 |                1 | 0.777929 |  0.860635 | 0.610902 |  0.759240 |
| SWaT     | N             | target_base_target_delta_score |         1 |                1 | 0.349893 |  0.807093 | 0.345815 |  0.758444 |
| SWaT     | N             | target_native_score            |         1 |                1 | 0.349452 |  0.806976 | 0.345332 |  0.757983 |
| SWaT     | U             | source_base_source_delta_score |         1 |                1 | 0.777798 |  0.860809 | 0.613766 |  0.760726 |
| SWaT     | U             | source_base_target_delta_score |         1 |                1 | 0.607238 |  0.851985 | 0.576348 |  0.808687 |
| SWaT     | U             | target_base_source_delta_score |         1 |                1 | 0.778645 |  0.861165 | 0.609692 |  0.759248 |
| SWaT     | U             | target_base_target_delta_score |         1 |                1 | 0.632644 |  0.856593 | 0.592981 |  0.810146 |
| SWaT     | U             | target_native_score            |         1 |                1 | 0.633724 |  0.856716 | 0.592506 |  0.809710 |
