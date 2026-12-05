In-progress development snapshot. Metrics use raw [0,1] units. Sample SD is across available complete training-seed results, not devices; one seed has NA SD. Exact seeds, permissions and device denominators remain in the CSV and companion statistics table. Use explicitly matched pair tables for differences.

| Dataset   | Method                                 | Setting                 | Cohort      | AP                  | ROC-AUC             | VUS-PR              | VUS-ROC             |
|:----------|:---------------------------------------|:------------------------|:------------|:--------------------|:--------------------|:--------------------|:--------------------|
| PSM       | MMA shared baseline (project protocol) | Event F                 | F-qualified | 0.532271 ± NA       | 0.753360 ± NA       | 0.574710 ± NA       | 0.786858 ± NA       |
| PSM       | MMA shared baseline (project protocol) | S: source continuation  | All targets | 0.438215 ± NA       | 0.647862 ± NA       | 0.479298 ± NA       | 0.688252 ± NA       |
| PSM       | MMA shared baseline (project protocol) | U: ordinary replay      | F-qualified | 0.430475 ± NA       | 0.658152 ± NA       | 0.468050 ± NA       | 0.698312 ± NA       |
| PSM       | MMA shared baseline (project protocol) | U: ordinary replay      | All targets | 0.430475 ± NA       | 0.658152 ± NA       | 0.468050 ± NA       | 0.698312 ± NA       |
| PSM       | MMA shared baseline (project protocol) | Z                       | F-qualified | 0.446197 ± 0.004687 | 0.653026 ± 0.002871 | 0.487162 ± 0.002957 | 0.692956 ± 0.001929 |
| PSM       | MMA shared baseline (project protocol) | Z                       | All targets | 0.446197 ± 0.004687 | 0.653026 ± 0.002871 | 0.487162 ± 0.002957 | 0.692956 ± 0.001929 |
| PSM       | MMA shared baseline (project protocol) | Normal support          | F-qualified | 0.446503 ± NA       | 0.663397 ± NA       | 0.485279 ± NA       | 0.703224 ± NA       |
| PSM       | MMA shared baseline (project protocol) | Random-initialization F | F-qualified | 0.446802 ± NA       | 0.688538 ± NA       | 0.461268 ± NA       | 0.695231 ± NA       |
| PSM       | Lag-aligned fractional masked          | Event F                 | F-qualified | 0.556048 ± NA       | 0.749164 ± NA       | 0.600260 ± NA       | 0.786544 ± NA       |
| PSM       | Lag-aligned fractional masked          | S: source continuation  | All targets | 0.472485 ± NA       | 0.682389 ± NA       | 0.523179 ± NA       | 0.723665 ± NA       |
| PSM       | Lag-aligned fractional masked          | U: ordinary replay      | F-qualified | 0.439178 ± NA       | 0.679218 ± NA       | 0.495153 ± NA       | 0.723926 ± NA       |
| PSM       | Lag-aligned fractional masked          | U: ordinary replay      | All targets | 0.439178 ± NA       | 0.679218 ± NA       | 0.495153 ± NA       | 0.723926 ± NA       |
| PSM       | Lag-aligned fractional masked          | Z                       | F-qualified | 0.492155 ± NA       | 0.693766 ± NA       | 0.543324 ± NA       | 0.734622 ± NA       |
| PSM       | Lag-aligned fractional masked          | Z                       | All targets | 0.492155 ± NA       | 0.693766 ± NA       | 0.543324 ± NA       | 0.734622 ± NA       |
| PSM       | Lag-aligned fractional masked          | Normal support          | F-qualified | 0.489356 ± NA       | 0.688439 ± NA       | 0.536408 ± NA       | 0.729237 ± NA       |
| PSM       | Lag-aligned fractional masked          | Random-initialization F | F-qualified | 0.416269 ± NA       | 0.651114 ± NA       | 0.431085 ± NA       | 0.664197 ± NA       |
| SMD       | MMA shared baseline (project protocol) | Event F                 | F-qualified | NA                  | NA                  | NA                  | NA                  |
| SMD       | MMA shared baseline (project protocol) | S: source continuation  | All targets | NA                  | NA                  | NA                  | NA                  |
| SMD       | MMA shared baseline (project protocol) | U: ordinary replay      | F-qualified | NA                  | NA                  | NA                  | NA                  |
| SMD       | MMA shared baseline (project protocol) | U: ordinary replay      | All targets | NA                  | NA                  | NA                  | NA                  |
| SMD       | MMA shared baseline (project protocol) | Z                       | F-qualified | 0.538777 ± NA       | 0.830473 ± NA       | 0.530168 ± NA       | 0.890674 ± NA       |
| SMD       | MMA shared baseline (project protocol) | Z                       | All targets | 0.493827 ± NA       | 0.839975 ± NA       | 0.524035 ± NA       | 0.898293 ± NA       |
| SMD       | MMA shared baseline (project protocol) | Normal support          | F-qualified | NA                  | NA                  | NA                  | NA                  |
| SMD       | MMA shared baseline (project protocol) | Random-initialization F | F-qualified | NA                  | NA                  | NA                  | NA                  |
| SMD       | Lag-aligned fractional masked          | Event F                 | F-qualified | NA                  | NA                  | NA                  | NA                  |
| SMD       | Lag-aligned fractional masked          | S: source continuation  | All targets | NA                  | NA                  | NA                  | NA                  |
| SMD       | Lag-aligned fractional masked          | U: ordinary replay      | F-qualified | NA                  | NA                  | NA                  | NA                  |
| SMD       | Lag-aligned fractional masked          | U: ordinary replay      | All targets | NA                  | NA                  | NA                  | NA                  |
| SMD       | Lag-aligned fractional masked          | Z                       | F-qualified | 0.531212 ± NA       | 0.810791 ± NA       | 0.556568 ± NA       | 0.850169 ± NA       |
| SMD       | Lag-aligned fractional masked          | Z                       | All targets | 0.486674 ± NA       | 0.848981 ± NA       | 0.553610 ± NA       | 0.892842 ± NA       |
| SMD       | Lag-aligned fractional masked          | Normal support          | F-qualified | NA                  | NA                  | NA                  | NA                  |
| SMD       | Lag-aligned fractional masked          | Random-initialization F | F-qualified | NA                  | NA                  | NA                  | NA                  |
| SWaT      | MMA shared baseline (project protocol) | Event F                 | F-qualified | 0.772671 ± NA       | 0.826284 ± NA       | 0.555000 ± NA       | 0.693077 ± NA       |
| SWaT      | MMA shared baseline (project protocol) | S: source continuation  | All targets | 0.783712 ± NA       | 0.848138 ± NA       | 0.651818 ± NA       | 0.791731 ± NA       |
| SWaT      | MMA shared baseline (project protocol) | U: ordinary replay      | F-qualified | 0.781954 ± NA       | 0.846188 ± NA       | 0.648854 ± NA       | 0.781983 ± NA       |
| SWaT      | MMA shared baseline (project protocol) | U: ordinary replay      | All targets | 0.781954 ± NA       | 0.846188 ± NA       | 0.648854 ± NA       | 0.781983 ± NA       |
| SWaT      | MMA shared baseline (project protocol) | Z                       | F-qualified | 0.785147 ± 0.000837 | 0.849757 ± 0.002357 | 0.650219 ± 0.004389 | 0.789976 ± 0.005523 |
| SWaT      | MMA shared baseline (project protocol) | Z                       | All targets | 0.785147 ± 0.000837 | 0.849757 ± 0.002357 | 0.650219 ± 0.004389 | 0.789976 ± 0.005523 |
| SWaT      | MMA shared baseline (project protocol) | Normal support          | F-qualified | 0.785756 ± NA       | 0.848394 ± NA       | 0.650721 ± NA       | 0.780777 ± NA       |
| SWaT      | MMA shared baseline (project protocol) | Random-initialization F | F-qualified | 0.785597 ± NA       | 0.843087 ± NA       | 0.542596 ± NA       | 0.695027 ± NA       |
| SWaT      | Lag-aligned fractional masked          | Event F                 | F-qualified | 0.654437 ± NA       | 0.837100 ± NA       | 0.537765 ± NA       | 0.738250 ± NA       |
| SWaT      | Lag-aligned fractional masked          | S: source continuation  | All targets | 0.777205 ± NA       | 0.863297 ± NA       | 0.601624 ± NA       | 0.757147 ± NA       |
| SWaT      | Lag-aligned fractional masked          | U: ordinary replay      | F-qualified | 0.633724 ± NA       | 0.856716 ± NA       | 0.592506 ± NA       | 0.809710 ± NA       |
| SWaT      | Lag-aligned fractional masked          | U: ordinary replay      | All targets | 0.633724 ± NA       | 0.856716 ± NA       | 0.592506 ± NA       | 0.809710 ± NA       |
| SWaT      | Lag-aligned fractional masked          | Z                       | F-qualified | 0.777798 ± NA       | 0.860809 ± NA       | 0.613766 ± NA       | 0.760726 ± NA       |
| SWaT      | Lag-aligned fractional masked          | Z                       | All targets | 0.777798 ± NA       | 0.860809 ± NA       | 0.613766 ± NA       | 0.760726 ± NA       |
| SWaT      | Lag-aligned fractional masked          | Normal support          | F-qualified | 0.778899 ± NA       | 0.862936 ± NA       | 0.597120 ± NA       | 0.759253 ± NA       |
| SWaT      | Lag-aligned fractional masked          | Random-initialization F | F-qualified | 0.772655 ± NA       | 0.841702 ± NA       | 0.530021 ± NA       | 0.691083 ± NA       |
