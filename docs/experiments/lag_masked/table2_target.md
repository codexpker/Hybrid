Frozen computed results. Metrics use raw [0,1] units. Sample SD is across available complete training-seed results, not devices; one seed has NA SD. Exact seeds, permissions and device denominators remain in the CSV and companion statistics table. Use explicitly matched pair tables for differences.

| Dataset   | Method                                 | Setting                  | Cohort      | AP                  | ROC-AUC             | VUS-PR              | VUS-ROC             |
|:----------|:---------------------------------------|:-------------------------|:------------|:--------------------|:--------------------|:--------------------|:--------------------|
| PSM       | MMA shared baseline (project protocol) | Event F                  | F-qualified | 0.536477 ± 0.019675 | 0.743348 ± 0.020847 | 0.580165 ± 0.025987 | 0.778646 ± 0.020354 |
| PSM       | MMA shared baseline (project protocol) | N: source initialization | All targets | 0.437886 ± 0.003473 | 0.660335 ± 0.003143 | 0.475934 ± 0.004719 | 0.700630 ± 0.003308 |
| PSM       | MMA shared baseline (project protocol) | S: source continuation   | All targets | 0.439480 ± 0.001119 | 0.648913 ± 0.000911 | 0.480885 ± 0.001628 | 0.689280 ± 0.001025 |
| PSM       | MMA shared baseline (project protocol) | U: ordinary replay       | F-qualified | 0.428687 ± 0.008523 | 0.658201 ± 0.004392 | 0.467592 ± 0.009716 | 0.698792 ± 0.004731 |
| PSM       | MMA shared baseline (project protocol) | U: ordinary replay       | All targets | 0.428687 ± 0.008523 | 0.658201 ± 0.004392 | 0.467592 ± 0.009716 | 0.698792 ± 0.004731 |
| PSM       | MMA shared baseline (project protocol) | Z                        | F-qualified | 0.444973 ± 0.003934 | 0.652803 ± 0.002067 | 0.486682 ± 0.002250 | 0.693045 ± 0.001373 |
| PSM       | MMA shared baseline (project protocol) | Z                        | All targets | 0.444973 ± 0.003934 | 0.652803 ± 0.002067 | 0.486682 ± 0.002250 | 0.693045 ± 0.001373 |
| PSM       | MMA shared baseline (project protocol) | Normal support           | F-qualified | 0.444786 ± 0.001972 | 0.661126 ± 0.002954 | 0.484335 ± 0.000818 | 0.701098 ± 0.002477 |
| PSM       | MMA shared baseline (project protocol) | Random-initialization F  | F-qualified | 0.456070 ± 0.010890 | 0.692125 ± 0.008783 | 0.469144 ± 0.008651 | 0.699165 ± 0.005667 |
| PSM       | MMA shared baseline (project protocol) | N: random initialization | All targets | 0.508822 ± 0.006287 | 0.696988 ± 0.003051 | 0.544838 ± 0.007007 | 0.734505 ± 0.003220 |
| PSM       | Lag-aligned fractional masked          | Event F                  | F-qualified | 0.544818 ± 0.009727 | 0.746956 ± 0.006106 | 0.591768 ± 0.007471 | 0.784536 ± 0.005613 |
| PSM       | Lag-aligned fractional masked          | N: source initialization | All targets | 0.457157 ± 0.001081 | 0.677742 ± 0.003015 | 0.507163 ± 0.002530 | 0.720420 ± 0.003909 |
| PSM       | Lag-aligned fractional masked          | S: source continuation   | All targets | 0.468594 ± 0.003797 | 0.677456 ± 0.009777 | 0.519047 ± 0.006570 | 0.719048 ± 0.010035 |
| PSM       | Lag-aligned fractional masked          | U: ordinary replay       | F-qualified | 0.407874 ± 0.029029 | 0.645807 ± 0.032377 | 0.459872 ± 0.033109 | 0.691095 ± 0.032098 |
| PSM       | Lag-aligned fractional masked          | U: ordinary replay       | All targets | 0.407874 ± 0.029029 | 0.645807 ± 0.032377 | 0.459872 ± 0.033109 | 0.691095 ± 0.032098 |
| PSM       | Lag-aligned fractional masked          | Z                        | F-qualified | 0.470661 ± 0.018875 | 0.678583 ± 0.014310 | 0.521618 ± 0.018807 | 0.720372 ± 0.013764 |
| PSM       | Lag-aligned fractional masked          | Z                        | All targets | 0.470661 ± 0.018875 | 0.678583 ± 0.014310 | 0.521618 ± 0.018807 | 0.720372 ± 0.013764 |
| PSM       | Lag-aligned fractional masked          | Normal support           | F-qualified | 0.478420 ± 0.009471 | 0.683047 ± 0.005211 | 0.526092 ± 0.008962 | 0.724099 ± 0.005093 |
| PSM       | Lag-aligned fractional masked          | Random-initialization F  | F-qualified | 0.395398 ± 0.046961 | 0.641582 ± 0.027602 | 0.413800 ± 0.039569 | 0.655577 ± 0.022222 |
| PSM       | Lag-aligned fractional masked          | N: random initialization | All targets | 0.467822 ± 0.012517 | 0.673401 ± 0.007167 | 0.513114 ± 0.012756 | 0.715530 ± 0.006742 |
| SMD       | MMA shared baseline (project protocol) | Event F                  | F-qualified | 0.525961 ± 0.009336 | 0.838627 ± 0.003576 | 0.488878 ± 0.010936 | 0.881173 ± 0.003666 |
| SMD       | MMA shared baseline (project protocol) | N: source initialization | All targets | 0.496341 ± 0.000248 | 0.844809 ± 0.000835 | 0.533312 ± 0.000255 | 0.901618 ± 0.000318 |
| SMD       | MMA shared baseline (project protocol) | S: source continuation   | All targets | 0.493535 ± 0.001718 | 0.840460 ± 0.000547 | 0.522918 ± 0.002715 | 0.897855 ± 0.000250 |
| SMD       | MMA shared baseline (project protocol) | U: ordinary replay       | F-qualified | 0.544988 ± 0.001582 | 0.831965 ± 0.001290 | 0.541635 ± 0.002742 | 0.893816 ± 0.000431 |
| SMD       | MMA shared baseline (project protocol) | U: ordinary replay       | All targets | 0.501403 ± 0.002380 | 0.848915 ± 0.000744 | 0.535777 ± 0.002100 | 0.904402 ± 0.000429 |
| SMD       | MMA shared baseline (project protocol) | Z                        | F-qualified | 0.538803 ± 0.003979 | 0.831172 ± 0.002812 | 0.529446 ± 0.006960 | 0.891340 ± 0.001965 |
| SMD       | MMA shared baseline (project protocol) | Z                        | All targets | 0.493655 ± 0.001202 | 0.839943 ± 0.000253 | 0.523231 ± 0.002878 | 0.897719 ± 0.000555 |
| SMD       | MMA shared baseline (project protocol) | Normal support           | F-qualified | 0.535400 ± 0.002571 | 0.828883 ± 0.002015 | 0.525469 ± 0.003879 | 0.888828 ± 0.001257 |
| SMD       | MMA shared baseline (project protocol) | Random-initialization F  | F-qualified | 0.513869 ± 0.000751 | 0.832990 ± 0.000187 | 0.472116 ± 0.002537 | 0.872738 ± 0.000925 |
| SMD       | MMA shared baseline (project protocol) | N: random initialization | All targets | 0.489919 ± 0.003235 | 0.836809 ± 0.002374 | 0.509352 ± 0.003112 | 0.893688 ± 0.002138 |
| SMD       | Lag-aligned fractional masked          | Event F                  | F-qualified | 0.554166 ± 0.010807 | 0.820878 ± 0.039084 | 0.554227 ± 0.010895 | 0.851615 ± 0.027591 |
| SMD       | Lag-aligned fractional masked          | N: source initialization | All targets | 0.487606 ± 0.004264 | 0.850210 ± 0.008042 | 0.551536 ± 0.003844 | 0.896347 ± 0.004612 |
| SMD       | Lag-aligned fractional masked          | S: source continuation   | All targets | 0.489796 ± 0.002852 | 0.846971 ± 0.006921 | 0.556751 ± 0.001467 | 0.895449 ± 0.003919 |
| SMD       | Lag-aligned fractional masked          | U: ordinary replay       | F-qualified | 0.542882 ± 0.003675 | 0.862073 ± 0.008172 | 0.591998 ± 0.003195 | 0.913897 ± 0.002660 |
| SMD       | Lag-aligned fractional masked          | U: ordinary replay       | All targets | 0.492690 ± 0.001633 | 0.868253 ± 0.003958 | 0.566243 ± 0.003272 | 0.915905 ± 0.002178 |
| SMD       | Lag-aligned fractional masked          | Z                        | F-qualified | 0.544659 ± 0.011659 | 0.823582 ± 0.011081 | 0.570359 ± 0.012093 | 0.871050 ± 0.018630 |
| SMD       | Lag-aligned fractional masked          | Z                        | All targets | 0.490032 ± 0.002936 | 0.851536 ± 0.002373 | 0.557123 ± 0.004376 | 0.899023 ± 0.005415 |
| SMD       | Lag-aligned fractional masked          | Normal support           | F-qualified | 0.542873 ± 0.010977 | 0.810296 ± 0.037453 | 0.565182 ± 0.009299 | 0.863675 ± 0.028750 |
| SMD       | Lag-aligned fractional masked          | Random-initialization F  | F-qualified | 0.513240 ± 0.019961 | 0.832986 ± 0.003405 | 0.518465 ± 0.013132 | 0.867705 ± 0.002965 |
| SMD       | Lag-aligned fractional masked          | N: random initialization | All targets | 0.468469 ± 0.004836 | 0.832785 ± 0.007807 | 0.528150 ± 0.005626 | 0.880016 ± 0.002560 |
| SWaT      | MMA shared baseline (project protocol) | Event F                  | F-qualified | 0.772216 ± 0.001189 | 0.829199 ± 0.002525 | 0.546082 ± 0.007776 | 0.670658 ± 0.019942 |
| SWaT      | MMA shared baseline (project protocol) | N: source initialization | All targets | 0.781188 ± 0.000594 | 0.846662 ± 0.000359 | 0.652910 ± 0.001743 | 0.786801 ± 0.001832 |
| SWaT      | MMA shared baseline (project protocol) | S: source continuation   | All targets | 0.783653 ± 0.000055 | 0.847853 ± 0.000403 | 0.648882 ± 0.002612 | 0.787799 ± 0.003515 |
| SWaT      | MMA shared baseline (project protocol) | U: ordinary replay       | F-qualified | 0.781105 ± 0.000745 | 0.845890 ± 0.000376 | 0.650899 ± 0.001774 | 0.783629 ± 0.002301 |
| SWaT      | MMA shared baseline (project protocol) | U: ordinary replay       | All targets | 0.781105 ± 0.000745 | 0.845890 ± 0.000376 | 0.650899 ± 0.001774 | 0.783629 ± 0.002301 |
| SWaT      | MMA shared baseline (project protocol) | Z                        | F-qualified | 0.784607 ± 0.001106 | 0.848660 ± 0.002527 | 0.648219 ± 0.004651 | 0.786000 ± 0.007916 |
| SWaT      | MMA shared baseline (project protocol) | Z                        | All targets | 0.784607 ± 0.001106 | 0.848660 ± 0.002527 | 0.648219 ± 0.004651 | 0.786000 ± 0.007916 |
| SWaT      | MMA shared baseline (project protocol) | Normal support           | F-qualified | 0.785561 ± 0.000199 | 0.849543 ± 0.001105 | 0.654699 ± 0.003461 | 0.786360 ± 0.004936 |
| SWaT      | MMA shared baseline (project protocol) | Random-initialization F  | F-qualified | 0.787028 ± 0.001725 | 0.843221 ± 0.000362 | 0.543162 ± 0.002655 | 0.693685 ± 0.003200 |
| SWaT      | MMA shared baseline (project protocol) | N: random initialization | All targets | 0.807643 ± 0.001072 | 0.871582 ± 0.000451 | 0.642484 ± 0.000252 | 0.789999 ± 0.002638 |
| SWaT      | Lag-aligned fractional masked          | Event F                  | F-qualified | 0.721893 ± 0.059926 | 0.838619 ± 0.007331 | 0.516883 ± 0.019013 | 0.707281 ± 0.026834 |
| SWaT      | Lag-aligned fractional masked          | N: source initialization | All targets | 0.507981 ± 0.172109 | 0.822938 ± 0.017282 | 0.469788 ± 0.131773 | 0.762770 ± 0.005558 |
| SWaT      | Lag-aligned fractional masked          | S: source continuation   | All targets | 0.780274 ± 0.011145 | 0.854130 ± 0.008490 | 0.607450 ± 0.023038 | 0.749496 ± 0.012335 |
| SWaT      | Lag-aligned fractional masked          | U: ordinary replay       | F-qualified | 0.660894 ± 0.109289 | 0.856480 ± 0.030148 | 0.614016 ± 0.074843 | 0.821239 ± 0.031032 |
| SWaT      | Lag-aligned fractional masked          | U: ordinary replay       | All targets | 0.660894 ± 0.109289 | 0.856480 ± 0.030148 | 0.614016 ± 0.074843 | 0.821239 ± 0.031032 |
| SWaT      | Lag-aligned fractional masked          | Z                        | F-qualified | 0.785688 ± 0.016744 | 0.857100 ± 0.010061 | 0.618044 ± 0.016316 | 0.754431 ± 0.014270 |
| SWaT      | Lag-aligned fractional masked          | Z                        | All targets | 0.785688 ± 0.016744 | 0.857100 ± 0.010061 | 0.618044 ± 0.016316 | 0.754431 ± 0.014270 |
| SWaT      | Lag-aligned fractional masked          | Normal support           | F-qualified | 0.783812 ± 0.010303 | 0.856222 ± 0.006879 | 0.614722 ± 0.024651 | 0.756941 ± 0.012337 |
| SWaT      | Lag-aligned fractional masked          | Random-initialization F  | F-qualified | 0.775912 ± 0.008342 | 0.837751 ± 0.003790 | 0.527909 ± 0.007681 | 0.683410 ± 0.009894 |
| SWaT      | Lag-aligned fractional masked          | N: random initialization | All targets | 0.794857 ± 0.003948 | 0.871546 ± 0.003727 | 0.656401 ± 0.011608 | 0.803065 ± 0.009387 |
