| domain   | arm   | name   |       AP |   ROC_AUC |   VUS_PR |   VUS_ROC |   entities |   training_seeds | training                                                |
|:---------|:------|:-------|---------:|----------:|---------:|----------:|-----------:|-----------------:|:--------------------------------------------------------|
| PSM      | G     | S      | 0.269398 |  0.491141 | 0.289856 |  0.521903 |          1 |                1 | source-only continuation; no target task                |
| PSM      | G     | U      | 0.243659 |  0.453493 | 0.266078 |  0.480179 |          1 |                1 | mixed target time pairing + matched source proxy replay |
| PSM      | G     | Z      | 0.265328 |  0.487196 | 0.286769 |  0.518633 |          1 |                1 | shared source only; target scaler                       |
| PSM      | R     | S      | 0.257803 |  0.483997 | 0.279831 |  0.518473 |          1 |                1 | source-only continuation; no target task                |
| PSM      | R     | U      | 0.273290 |  0.512149 | 0.295079 |  0.544450 |          1 |                1 | mixed target time pairing + matched source proxy replay |
| PSM      | R     | Z      | 0.253960 |  0.474193 | 0.275095 |  0.508089 |          1 |                1 | shared source only; target scaler                       |
| SWaT     | G     | S      | 0.168705 |  0.627767 | 0.173163 |  0.635273 |          1 |                1 | source-only continuation; no target task                |
| SWaT     | G     | U      | 0.162788 |  0.613707 | 0.167167 |  0.621271 |          1 |                1 | mixed target time pairing + matched source proxy replay |
| SWaT     | G     | Z      | 0.213195 |  0.706601 | 0.218568 |  0.714051 |          1 |                1 | shared source only; target scaler                       |
| SWaT     | R     | S      | 0.142154 |  0.554106 | 0.145714 |  0.562016 |          1 |                1 | source-only continuation; no target task                |
| SWaT     | R     | U      | 0.139924 |  0.546050 | 0.143442 |  0.553955 |          1 |                1 | mixed target time pairing + matched source proxy replay |
| SWaT     | R     | Z      | 0.126501 |  0.493398 | 0.129545 |  0.501281 |          1 |                1 | shared source only; target scaler                       |
