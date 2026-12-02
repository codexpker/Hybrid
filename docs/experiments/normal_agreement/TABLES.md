# Frozen-weight mechanism comparisons

AUC ranges below span the six prespecified width × generating-delay cells. Each cell compares 24 paired records. The AUC uses all positive–reference combinations. Paired wins and mean score differences appear separately in [comparisons.csv](comparisons.csv).

| Positive | Reference | Local inverse-TF | Past conditional innovation | Archived 369 head | Conditional joint |
|---|---|---:|---:|---:|---:|
| extra_delay | clean | 0.4896–0.5208 | 1.0000 | 0.4965–0.5104 | 1.0000 |
| extra_delay | propagated | 0.4939–0.5156 | 1.0000 | 0.4931–0.5104 | 1.0000 |
| propagated | clean | 0.4896–0.5139 | 0.5009–0.5321 | 0.4913–0.5035 | 0.4948–0.5182 |
| weak | clean | 0.4957–0.5069 | 0.5000–0.5009 | 0.4913–0.5087 | 0.6771–0.7595 |
| weak | weak_propagated | 0.4957–0.5043 | 0.4974–0.5017 | 0.4965–0.5069 | 0.6788–0.7543 |
| self_lag | clean | 0.4852–0.5043 | 0.5052–0.6276 | 0.4983–0.5104 | 0.5000–0.5547 |
| self_lag | self_input | 0.4609–0.5026 | 0.5052–0.6241 | 0.4948–0.5104 | 0.5009–0.5564 |

## Independent normal observations

The future 32-point block follows the fitting half and both validation quarters. SSE is pooled over admitted receiver presentations only. Risks average windows within the indicated domain. HAI check windows are separated within the same normal SELECT file.

| Domain | Windows | Admitted / available | Positive future gain / admitted | Future SSE reduction vs own AR | Marginal MSE | Aligned conditional MSE | Rolled TF MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| TEP | 3 | 53/156 | 46/53 | 16.88% | 1.5444 | 0.7847 | 1.9323 |
| HAI | 12 | 265/948 | 207/265 | 17.01% | 0.5787 | 0.6337 | 0.8091 |

## Lag-8 development-bank reversal

Means over the 16 archived records per width. Oracle change is the RMS change of the generating residual on the terminal 16 points, averaged over known followers. The head column is the old learned local response on the selected true edges.

| Width | Edit | Oracle residual change | Signed standardized deviation | Old local response |
|---|---|---:|---:|---:|
| 25 | clean | 0.00000 | 0.00215 | 0.55592 |
| 25 | cross_shift | 0.92374 | -9.18972 | 0.67568 |
| 25 | common_shift | 0.91213 | -9.88647 | 0.61612 |
| 25 | energy_common | 0.64299 | -6.03541 | 0.86590 |
| 31 | clean | 0.00000 | -0.00055 | 0.55849 |
| 31 | cross_shift | 0.89527 | -9.27317 | 0.66832 |
| 31 | common_shift | 0.88889 | -10.49143 | 0.58363 |
| 31 | energy_common | 0.63305 | -6.31841 | 0.84469 |

## Frozen alignment intervention

Post-hoc application of the source diagnostic to the already scored simulated records. Both time-frequency coordinates are cyclically reassigned to the next channel together at every time point. All other features, fitted parameters and aggregation remain fixed.

| Positive | Reference | Aligned AUC | Rolled AUC | Aligned minus rolled, paired by cell |
|---|---|---:|---:|---:|
| extra_delay | clean | 1.0000 | 1.0000 | 0.0000 |
| extra_delay | propagated | 1.0000 | 1.0000 | 0.0000 |
| propagated | clean | 0.4948–0.5182 | 0.4939–0.5165 | -0.0095–0.0243 |
| weak | clean | 0.6771–0.7595 | 0.4957–0.5191 | 0.1745–0.2552 |
| weak | weak_propagated | 0.6788–0.7543 | 0.4983–0.5174 | 0.1762–0.2483 |
| self_lag | clean | 0.5000–0.5547 | 0.5139–0.5964 | -0.0417–0.0104 |
| self_lag | self_input | 0.5009–0.5564 | 0.4748–0.5773 | -0.0208–0.0347 |

[Comparison cells](comparisons.csv) · [Generating-equation checks and scores](points.csv) · [Normal source windows and edge admission](source.csv) · [Alignment cells](alignment.csv)
