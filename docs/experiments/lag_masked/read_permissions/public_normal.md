| task   | model         | permission                            |   start |   stop |   positives |       AP |   ROC-AUC |   VUS-PR |   VUS-ROC |
|:-------|:--------------|:--------------------------------------|--------:|-------:|------------:|---------:|----------:|---------:|----------:|
| PSM    | base_Z        | archived_all_parameters               |     611 |  87744 |       24287 | 0.441687 |  0.614717 | 0.482033 |  0.657382 |
| PSM    | base_N        | archived_all_parameters               |     611 |  87744 |       24287 | 0.435546 |  0.621973 | 0.477731 |  0.666697 |
| PSM    | full_Z        | archived_all_parameters               |     611 |  87744 |       24287 | 0.471272 |  0.645761 | 0.522316 |  0.690911 |
| PSM    | full_N        | archived_all_parameters               |     611 |  87744 |       24287 | 0.447716 |  0.636465 | 0.501458 |  0.684454 |
| PSM    | freeze_read_N | encoder_head_only; read backward live |     611 |  87744 |       24287 | 0.448999 |  0.634685 | 0.502525 |  0.682661 |
| SWaT   | base_Z        | archived_all_parameters               |  495611 | 944856 |       54621 | 0.718508 |  0.816313 | 0.517796 |  0.706551 |
| SWaT   | base_N        | archived_all_parameters               |  495611 | 944856 |       54621 | 0.715117 |  0.812320 | 0.523399 |  0.711973 |
| SWaT   | full_Z        | archived_all_parameters               |  495611 | 944856 |       54621 | 0.708789 |  0.823162 | 0.471154 |  0.682610 |
| SWaT   | full_N        | archived_all_parameters               |  495611 | 944856 |       54621 | 0.331442 |  0.789810 | 0.304084 |  0.704861 |
| SWaT   | freeze_read_N | encoder_head_only; read backward live |  495611 | 944856 |       54621 | 0.533357 |  0.812933 | 0.426040 |  0.698071 |
