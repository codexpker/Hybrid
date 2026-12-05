In-progress development snapshot. Metrics use raw [0,1] units. Sample SD is across available complete training-seed results, not devices; one seed has NA SD. Exact seeds, permissions and device denominators remain in the CSV and companion statistics table. Use explicitly matched pair tables for differences.

All structural/readout rows use seed2025 only, matching the trained ablations.

| Dataset   | Method                                 | Setting                         | AP            | ROC-AUC       | VUS-PR        | VUS-ROC       |
|:----------|:---------------------------------------|:--------------------------------|:--------------|:--------------|:--------------|:--------------|
| PSM       | Fixed time coordinate                  | Z                               | 0.445109 ± NA | 0.645828 ± NA | 0.494658 ± NA | 0.691026 ± NA |
| PSM       | Fixed Fourier coordinate               | Z                               | 0.456852 ± NA | 0.650209 ± NA | 0.506707 ± NA | 0.694502 ± NA |
| PSM       | MMA shared baseline (project protocol) | Z                               | 0.441687 ± NA | 0.614717 ± NA | 0.482033 ± NA | 0.657382 ± NA |
| PSM       | Lag-aligned fractional masked          | Z                               | 0.471272 ± NA | 0.645761 ± NA | 0.522316 ± NA | 0.690911 ± NA |
| PSM       | Lag-aligned fractional masked          | Source-mean alpha intervention  | 0.483046 ± NA | 0.653191 ± NA | 0.530013 ± NA | 0.696827 ± NA |
| PSM       | Lag-aligned fractional masked          | K/V correspondence intervention | 0.477053 ± NA | 0.641802 ± NA | 0.515926 ± NA | 0.682895 ± NA |
| PSM       | Zero-lag read                          | Z                               | 0.455184 ± NA | 0.644636 ± NA | 0.496400 ± NA | 0.686686 ± NA |
| PSM       | Self-variable read                     | Z                               | 0.419340 ± NA | 0.602002 ± NA | 0.461067 ± NA | 0.646021 ± NA |
| SMD       | Fixed time coordinate                  | Z                               | 0.441454 ± NA | 0.857986 ± NA | 0.497885 ± NA | 0.895035 ± NA |
| SMD       | Fixed Fourier coordinate               | Z                               | 0.435970 ± NA | 0.856733 ± NA | 0.502079 ± NA | 0.900450 ± NA |
| SMD       | MMA shared baseline (project protocol) | Z                               | 0.449978 ± NA | 0.838207 ± NA | 0.483116 ± NA | 0.894891 ± NA |
| SMD       | Lag-aligned fractional masked          | Z                               | 0.450010 ± NA | 0.859823 ± NA | 0.511119 ± NA | 0.901674 ± NA |
| SMD       | Lag-aligned fractional masked          | Source-mean alpha intervention  | 0.452096 ± NA | 0.855789 ± NA | 0.507635 ± NA | 0.898499 ± NA |
| SMD       | Lag-aligned fractional masked          | K/V correspondence intervention | 0.466184 ± NA | 0.854006 ± NA | 0.509843 ± NA | 0.899269 ± NA |
| SMD       | Zero-lag read                          | Z                               | 0.468498 ± NA | 0.850252 ± NA | 0.494887 ± NA | 0.891422 ± NA |
| SMD       | Self-variable read                     | Z                               | 0.457443 ± NA | 0.842849 ± NA | 0.499409 ± NA | 0.898815 ± NA |
| SWaT      | Fixed time coordinate                  | Z                               | 0.714276 ± NA | 0.827712 ± NA | 0.557633 ± NA | 0.755695 ± NA |
| SWaT      | Fixed Fourier coordinate               | Z                               | 0.701425 ± NA | 0.823846 ± NA | 0.489496 ± NA | 0.708702 ± NA |
| SWaT      | MMA shared baseline (project protocol) | Z                               | 0.718508 ± NA | 0.816313 ± NA | 0.517796 ± NA | 0.706551 ± NA |
| SWaT      | Lag-aligned fractional masked          | Z                               | 0.708789 ± NA | 0.823162 ± NA | 0.471154 ± NA | 0.682610 ± NA |
| SWaT      | Lag-aligned fractional masked          | Source-mean alpha intervention  | 0.687892 ± NA | 0.810567 ± NA | 0.442061 ± NA | 0.643048 ± NA |
| SWaT      | Lag-aligned fractional masked          | K/V correspondence intervention | 0.714496 ± NA | 0.823081 ± NA | 0.493943 ± NA | 0.684996 ± NA |
| SWaT      | Zero-lag read                          | Z                               | 0.716504 ± NA | 0.824133 ± NA | 0.496717 ± NA | 0.686096 ± NA |
| SWaT      | Self-variable read                     | Z                               | 0.716718 ± NA | 0.821906 ± NA | 0.564032 ± NA | 0.752825 ± NA |
