# Frozen distribution and readout attribution

The full table contains all four metrics, three-seed sample SDs, public and isolated QUERY panels, and each SMD machine. This summary uses public AP, with equal machine averaging inside each seed.

| Frozen parameter intervention | Joint NLL PSM | Bounded PSM | Joint NLL SWaT | Bounded SWaT | Joint NLL SMD | Bounded SMD |
|---|---:|---:|---:|---:|---:|---:|
| Exact protected parent, no new correction | .45841 | .35861 | .69188 | .72742 | .25245 | .17744 |
| Zero-intercept propagation, analytic state | .30201 | .35487 | .15312 | .69440 | .07883 | .15583 |
| Same propagation, learned mean only | .30443 | .37573 | .15161 | .68050 | .08044 | .14530 |
| Same propagation, learned precision only | .31480 | .35783 | .15441 | .71147 | .10690 | .15440 |
| Same propagation, selected complete corrections | .31776 | .36505 | .15318 | .70836 | .10963 | .15840 |

The replacement propagation degrades NLL ranking strongly in all three domains before correction fitting. The new bounded readout helps the exact parent on SWaT and costs AP on PSM and SMD. Learned means help bounded PSM ranking and hurt SWaT/SMD; precision changes improve SWaT relative to the analytic state but do not establish a common cross-domain gain. These are distinct interventions, so the improvement of the full candidate over its own weakened NLL cannot justify the propagation change.

[Full table](attribution.md) · [Full-precision rows](attribution_entity.csv) · [Exact parent score verification](parent_equivalence.csv)

## Floating-point equivalence

The parent reconstruction uses its actual protected weights, trained peer path, physical precision, mode priors and source statistics. Its NLL matches every archived parent score over the same axes under the fixed FP32 comparison tolerance rtol1e−4, atol2e−4. We publish absolute and relative errors for all 180 task/seed/panel checks. Extreme original scores reach hundreds of millions, where an absolute discrepancy of96 is possible under floating-point reassociation. These large-tail absolute errors are retained in the table. The statistic and density are mathematically unchanged by the pure-readout control.

## What source learning was compensating

On accepted relations in normal SELECT, the 95th-percentile absolute residual level bias divided by the maximum allowed learned level correction is 321.34 in HAI and12.36 in TEP. Learned response adjustments approach their permitted 0.25 magnitude, averaging0.2489 and0.2483. The corresponding gain-only changes reduce level MSE by0.8716 and0.1444, while reducing centered response MSE by0.0040 and0.0332. This is direct evidence on normal records that the response degree of freedom is being used predominantly to compensate level error in HAI.

At zero correction, the mean response-block NLL gradient norm on normal FIT is410.30 on HAI and0.0688 on TEP; the precision-block norms are1727.02 and1.64. Level-block norms are1.3402 and0.0347. These norms depend on the physical and whitened parameterization; they show the imbalance faced by the optimizer, without identifying a universal optimizer defect. At zero rank-one strength the order gradient is zero by construction, because a pure coordinate rotation of an isotropic metric changes no density.

[Original source diagnostics](original_normal.csv) · [Corrected source diagnostics](normal.csv) · [Normal learning curves](curves.csv)

The consistent residual increment uses no free intercept and validates the complete deployed residual. Its gain can change only a history-validated difference-response increment. Any resulting source NLL reduction still needs a separate test of anomaly ranking.
