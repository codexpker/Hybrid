In-progress development snapshot. Metrics use raw [0,1] units. Sample SD is across available complete training-seed results, not devices; one seed has NA SD. Exact seeds, permissions and device denominators remain in the CSV and companion statistics table. Use explicitly matched pair tables for differences.

| Dataset   | Method                                 | Setting                 | Cohort      | AP                  | ROC-AUC             | VUS-PR              | VUS-ROC             |
|:----------|:---------------------------------------|:------------------------|:------------|:--------------------|:--------------------|:--------------------|:--------------------|
| PSM       | MMA shared baseline (project protocol) | Event F                 | F-qualified | 0.525758 ± 0.009211 | 0.736372 ± 0.024025 | 0.566024 ± 0.012284 | 0.771164 ± 0.022195 |
| PSM       | MMA shared baseline (project protocol) | S: source continuation  | All targets | 0.439277 ± 0.001502 | 0.648640 ± 0.001101 | 0.480052 ± 0.001067 | 0.688770 ± 0.000732 |
| PSM       | MMA shared baseline (project protocol) | U: ordinary replay      | F-qualified | 0.424943 ± 0.007823 | 0.655993 ± 0.003053 | 0.462853 ± 0.007350 | 0.696315 ± 0.002823 |
| PSM       | MMA shared baseline (project protocol) | U: ordinary replay      | All targets | 0.424943 ± 0.007823 | 0.655993 ± 0.003053 | 0.462853 ± 0.007350 | 0.696315 ± 0.002823 |
| PSM       | MMA shared baseline (project protocol) | Z                       | F-qualified | 0.446197 ± 0.004687 | 0.653026 ± 0.002871 | 0.487162 ± 0.002957 | 0.692956 ± 0.001929 |
| PSM       | MMA shared baseline (project protocol) | Z                       | All targets | 0.446197 ± 0.004687 | 0.653026 ± 0.002871 | 0.487162 ± 0.002957 | 0.692956 ± 0.001929 |
| PSM       | MMA shared baseline (project protocol) | Normal support          | F-qualified | 0.445864 ± 0.000905 | 0.662796 ± 0.000849 | 0.484574 ± 0.000997 | 0.702458 ± 0.001083 |
| PSM       | MMA shared baseline (project protocol) | Random-initialization F | F-qualified | 0.457433 ± 0.015034 | 0.695336 ± 0.009614 | 0.469836 ± 0.012116 | 0.700445 ± 0.007374 |
| PSM       | Lag-aligned fractional masked          | Event F                 | F-qualified | 0.547534 ± 0.012041 | 0.744609 ± 0.006443 | 0.593234 ± 0.009937 | 0.782369 ± 0.005904 |
| PSM       | Lag-aligned fractional masked          | S: source continuation  | All targets | 0.468692 ± 0.005364 | 0.674293 ± 0.011451 | 0.517325 ± 0.008279 | 0.715601 ± 0.011405 |
| PSM       | Lag-aligned fractional masked          | U: ordinary replay      | F-qualified | 0.410511 ± 0.040541 | 0.646896 ± 0.045711 | 0.462315 ± 0.046439 | 0.691855 ± 0.045355 |
| PSM       | Lag-aligned fractional masked          | U: ordinary replay      | All targets | 0.410511 ± 0.040541 | 0.646896 ± 0.045711 | 0.462315 ± 0.046439 | 0.691855 ± 0.045355 |
| PSM       | Lag-aligned fractional masked          | Z                       | F-qualified | 0.477597 ± 0.020588 | 0.679555 ± 0.020097 | 0.527336 ± 0.022612 | 0.720887 ± 0.019424 |
| PSM       | Lag-aligned fractional masked          | Z                       | All targets | 0.477597 ± 0.020588 | 0.679555 ± 0.020097 | 0.527336 ± 0.022612 | 0.720887 ± 0.019424 |
| PSM       | Lag-aligned fractional masked          | Normal support          | F-qualified | 0.481174 ± 0.011570 | 0.683238 ± 0.007355 | 0.528313 ± 0.011448 | 0.724145 ± 0.007202 |
| PSM       | Lag-aligned fractional masked          | Random-initialization F | F-qualified | 0.422287 ± 0.008510 | 0.657134 ± 0.008514 | 0.436435 ± 0.007567 | 0.668197 ± 0.005658 |
| SMD       | MMA shared baseline (project protocol) | Event F                 | F-qualified | 0.526230 ± NA       | 0.842432 ± NA       | 0.490801 ± NA       | 0.882613 ± NA       |
| SMD       | MMA shared baseline (project protocol) | S: source continuation  | All targets | 0.494362 ± NA       | 0.840450 ± NA       | 0.523840 ± NA       | 0.898138 ± NA       |
| SMD       | MMA shared baseline (project protocol) | U: ordinary replay      | F-qualified | 0.546182 ± NA       | 0.832108 ± NA       | 0.544144 ± NA       | 0.894055 ± NA       |
| SMD       | MMA shared baseline (project protocol) | U: ordinary replay      | All targets | 0.503183 ± NA       | 0.848868 ± NA       | 0.537335 ± NA       | 0.904531 ± NA       |
| SMD       | MMA shared baseline (project protocol) | Z                       | F-qualified | 0.538777 ± NA       | 0.830473 ± NA       | 0.530168 ± NA       | 0.890674 ± NA       |
| SMD       | MMA shared baseline (project protocol) | Z                       | All targets | 0.493827 ± NA       | 0.839975 ± NA       | 0.524035 ± NA       | 0.898293 ± NA       |
| SMD       | MMA shared baseline (project protocol) | Normal support          | F-qualified | 0.534760 ± NA       | 0.829595 ± NA       | 0.524324 ± NA       | 0.888651 ± NA       |
| SMD       | MMA shared baseline (project protocol) | Random-initialization F | F-qualified | 0.514715 ± NA       | 0.833185 ± NA       | 0.470751 ± NA       | 0.872695 ± NA       |
| SMD       | Lag-aligned fractional masked          | Event F                 | F-qualified | 0.544274 ± NA       | 0.795941 ± NA       | 0.543463 ± NA       | 0.828966 ± NA       |
| SMD       | Lag-aligned fractional masked          | S: source continuation  | All targets | 0.487620 ± NA       | 0.848315 ± NA       | 0.555320 ± NA       | 0.892935 ± NA       |
| SMD       | Lag-aligned fractional masked          | U: ordinary replay      | F-qualified | 0.541707 ± NA       | 0.869624 ± NA       | 0.594991 ± NA       | 0.916800 ± NA       |
| SMD       | Lag-aligned fractional masked          | U: ordinary replay      | All targets | 0.494400 ± NA       | 0.869951 ± NA       | 0.569841 ± NA       | 0.916665 ± NA       |
| SMD       | Lag-aligned fractional masked          | Z                       | F-qualified | 0.531212 ± NA       | 0.810791 ± NA       | 0.556568 ± NA       | 0.850169 ± NA       |
| SMD       | Lag-aligned fractional masked          | Z                       | All targets | 0.486674 ± NA       | 0.848981 ± NA       | 0.553610 ± NA       | 0.892842 ± NA       |
| SMD       | Lag-aligned fractional masked          | Normal support          | F-qualified | 0.530242 ± NA       | 0.784692 ± NA       | 0.556490 ± NA       | 0.836905 ± NA       |
| SMD       | Lag-aligned fractional masked          | Random-initialization F | F-qualified | 0.494507 ± NA       | 0.830296 ± NA       | 0.506539 ± NA       | 0.864384 ± NA       |
| SWaT      | MMA shared baseline (project protocol) | Event F                 | F-qualified | 0.772891 ± 0.000311 | 0.828442 ± 0.003051 | 0.548762 ± 0.008823 | 0.678537 ± 0.020563 |
| SWaT      | MMA shared baseline (project protocol) | S: source continuation  | All targets | 0.783658 ± 0.000077 | 0.847765 ± 0.000528 | 0.649916 ± 0.002690 | 0.789216 ± 0.003557 |
| SWaT      | MMA shared baseline (project protocol) | U: ordinary replay      | F-qualified | 0.781258 ± 0.000985 | 0.846101 ± 0.000123 | 0.650333 ± 0.002091 | 0.784121 ± 0.003022 |
| SWaT      | MMA shared baseline (project protocol) | U: ordinary replay      | All targets | 0.781258 ± 0.000985 | 0.846101 ± 0.000123 | 0.650333 ± 0.002091 | 0.784121 ± 0.003022 |
| SWaT      | MMA shared baseline (project protocol) | Z                       | F-qualified | 0.785147 ± 0.000837 | 0.849757 ± 0.002357 | 0.650219 ± 0.004389 | 0.789976 ± 0.005523 |
| SWaT      | MMA shared baseline (project protocol) | Z                       | All targets | 0.785147 ± 0.000837 | 0.849757 ± 0.002357 | 0.650219 ± 0.004389 | 0.789976 ± 0.005523 |
| SWaT      | MMA shared baseline (project protocol) | Normal support          | F-qualified | 0.785557 ± 0.000282 | 0.849016 ± 0.000880 | 0.653538 ± 0.003984 | 0.784469 ± 0.005222 |
| SWaT      | MMA shared baseline (project protocol) | Random-initialization F | F-qualified | 0.786070 ± 0.000669 | 0.843359 ± 0.000385 | 0.541716 ± 0.001245 | 0.692529 ± 0.003532 |
| SWaT      | Lag-aligned fractional masked          | Event F                 | F-qualified | 0.654437 ± NA       | 0.837100 ± NA       | 0.537765 ± NA       | 0.738250 ± NA       |
| SWaT      | Lag-aligned fractional masked          | S: source continuation  | All targets | 0.784919 ± 0.010909 | 0.857926 ± 0.007597 | 0.617233 ± 0.022075 | 0.756611 ± 0.000758 |
| SWaT      | Lag-aligned fractional masked          | U: ordinary replay      | F-qualified | 0.633724 ± NA       | 0.856716 ± NA       | 0.592506 ± NA       | 0.809710 ± NA       |
| SWaT      | Lag-aligned fractional masked          | U: ordinary replay      | All targets | 0.633724 ± NA       | 0.856716 ± NA       | 0.592506 ± NA       | 0.809710 ± NA       |
| SWaT      | Lag-aligned fractional masked          | Z                       | F-qualified | 0.791358 ± 0.019177 | 0.862795 ± 0.002809 | 0.624920 ± 0.015773 | 0.762598 ± 0.002648 |
| SWaT      | Lag-aligned fractional masked          | Z                       | All targets | 0.791358 ± 0.019177 | 0.862795 ± 0.002809 | 0.624920 ± 0.015773 | 0.762598 ± 0.002648 |
| SWaT      | Lag-aligned fractional masked          | Normal support          | F-qualified | 0.778899 ± NA       | 0.862936 ± NA       | 0.597120 ± NA       | 0.759253 ± NA       |
| SWaT      | Lag-aligned fractional masked          | Random-initialization F | F-qualified | 0.772655 ± NA       | 0.841702 ± NA       | 0.530021 ± NA       | 0.691083 ± NA       |
