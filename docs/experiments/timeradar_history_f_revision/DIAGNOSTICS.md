# Fixed E/V and gradient diagnostics

The original endpoints share a short numeric-only panel of legal support, normal SELECT and qualified relative-shift blocks. Medians below summarize 16 identical normal SELECT windows per checkpoint. Metrics are computed before score reductions across windows. E requires a fresh forward because the archived QUERY banks store V. The per-window identity between Copy MSE and $E_{\rm full}+0.9V_{\rm full}$ held to a maximum relative residual of $2.58\times 10^{-7}$ across the original panel. [Precommitted panel](diagnostic_plan.json) · [PSM window values](E_V_PSM.csv) · [SWaT window values](E_V_SWAT.csv)

| Domain | Checkpoint | $E_{\rm full}$ | $V_{\rm full}$ | $E_{\rm end}$ | $V_{\rm end}$ | Copy MSE | RMS injection / native RMS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PSM | History Z | 0.185939 | 0.133514 | 0.075351 | 0.075091 | 0.302475 | 0.312316 |
| PSM | Original History F | 0.442342 | 0.125327 | 2.063220 | 0.681365 | 0.549144 | 0.826368 |
| PSM | Normal-support only | 0.136455 | 0.029260 | 0.114253 | 0.021942 | 0.190865 | 0.697028 |
| SWaT | History Z | 0.178679 | 0.016584 | 0.175768 | 0.016143 | 0.193413 | 0.375103 |
| SWaT | Original History F | 1.057390 | 0.199576 | 2.144500 | 0.386362 | 1.162360 | 1.433080 |
| SWaT | Normal-support only | 0.175387 | 0.002885 | 0.176007 | 0.004077 | 0.177609 | 1.002780 |

## Support and normal windows

The original History F learned a larger margin on its labeled support. Pair loss averaged over the first and last 40 updates fell from 0.286284 to 0.000488 on PSM and from 0.882128 to 0.002591 on SWaT. On the fixed first planned batch, positive ordering mass was already 1.0 at History Z. Unit-margin mass changed from 0.935 to 1.0 on PSM and from 0 to 1.0 on SWaT. The fixed anomaly support median terminal V rose from 0.488 to 548.987 and from 0.0509 to 78.627, respectively. The fixed normal support copy median improved from 0.171 to 0.0875 and from 0.916 to 0.845. [PSM curve blocks](curve_window_means_PSM.csv) · [SWaT curve blocks](curve_window_means_SWAT.csv)

Normal SELECT copy error increased alongside that support improvement. PSM shows higher median full-window E and much higher terminal V despite slightly lower full-window V. SWaT shows higher E and V under both reductions. The injection increases on the normal panel even with copy-only training, and is largest under original History F among the three rows shown. Archived QUERY confirms a change beyond anomalous support. Normal median V rises from 0.0441 to 0.6308 on PSM and from 0.1345 to 13.5084 on SWaT. At original History F the normal 90th percentile exceeds the anomalous median in both domains. These are descriptive shifts from a sealed model. [Archived QUERY quantiles](archived_QUERY_V_distributions.csv)

## Objective derivatives and measured movement

The raw group derivatives use the same first planned batch at History Z. The norms compare contributions before AdamW; the cosines are within-group.

| Domain | Group | Copy norm | Pair norm | Pair / copy | Cosine |
| --- | --- | ---: | ---: | ---: | ---: |
| PSM | History encoder | 0.02424 | 0.22222 | 9.17 | −0.267 |
| PSM | Interaction | 0.02659 | 0.20811 | 7.83 | −0.047 |
| PSM | Native decoder | 0.14943 | 1.49230 | 9.99 | −0.096 |
| SWaT | History encoder | 0.03772 | 0.16647 | 4.41 | +0.013 |
| SWaT | Interaction | 0.03753 | 0.18447 | 4.92 | +0.134 |
| SWaT | Native decoder | 0.12736 | 1.15500 | 9.07 | −0.062 |

At the original F endpoints, pair/copy norms on the same batch are below 0.05 in all groups on PSM and below 0.31 on SWaT. Direction differs by domain and stage. The decoder has the greatest absolute movement from History Z, with L2 of 6.65 on PSM and 5.80 on SWaT. Relative L2 for history/interaction/decoder is 5.1%/14.9%/14.3% on PSM and 5.8%/15.6%/12.5% on SWaT. Copy-only training also moves all three groups. Its SWaT relative displacements are 3.1%/10.9%/13.8%. These measurements show unequal gradient magnitude and broader representation changes without identifying one causal failure mode. [PSM derivatives](gradients_PSM.csv) · [SWaT derivatives](gradients_SWAT.csv) · [PSM movement](movement_PSM.csv) · [SWaT movement](movement_SWAT.csv)

On the fixed qualified PSM probe ticks the original F median shift-minus-clean changes are −0.327 in terminal E and −0.0952 in terminal V, compared with +0.337 and +0.218 under the matched amplitude edit. SWaT changes are much smaller and also vary by statistic. The probe records sensitivity to edits. Neither its signs nor its magnitudes are used to select a deployment score.

## After restricting the direct ranking gradient

Medians below use the same normal SELECT windows as above.

| Domain | Initialization under revised F | E full | V full | E end | V end | Copy MSE | RMS injection / native RMS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PSM | Project source | 0.190308 | 0.065501 | 0.659181 | 0.234102 | 0.279572 | 1.660712 |
| PSM | Official start | 0.181816 | 0.058521 | 0.467049 | 0.187223 | 0.268360 | 1.133986 |
| SWaT | Project source | 0.183246 | 0.008267 | 0.257928 | 0.003510 | 0.188851 | 5.805962 |
| SWaT | Official start | 0.186627 | 0.012934 | 0.274503 | 0.007272 | 0.197904 | 5.446532 |

The source-initialized revision reduces median normal COPY-MSE from 0.549144 to 0.279572 on PSM and from 1.162360 to 0.188851 on SWaT. Terminal E and V decrease relative to original F on both domains. At the same time, the injection ratio increases to 1.661 and 5.806 respectively. Less reconstruction error thus coexists with a larger injected representation residual. The injection size alone does not diagnose the failure. Anomaly-support median terminal V changes from 548.987 to 28.320 on PSM and from 78.627 to 0.644820 on SWaT. The revised rank loss falls over training, to first/last 40-step means of 0.357300/0.012630 on PSM and 0.971746/0.141750 on SWaT. The direct gradient restriction preserves history learning through copy loss, as the gradient and displacement receipts show. [Revised PSM windows](E_V_PSM_revised.csv) · [Revised SWaT windows](E_V_SWAT_revised.csv) · [PSM displacement](movement_PSM_revised.csv) · [SWaT displacement](movement_SWAT_revised.csv)

For the revised project-source checkpoint, median shift-minus-clean terminal V is −0.000177 on PSM and +4.14e−7 on SWaT. The statistics remain fixed diagnostics. No alternative E or combined E/V score was selected. [Shift and amplitude per-window values](E_V_SWAT_revised.csv)
