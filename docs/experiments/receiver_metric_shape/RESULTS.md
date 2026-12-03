# What the residual metric explains

## Direction, projection and system delay

The generator, lag/noise strata, records and pooling rule are fixed across comparisons. Reported controlled AUCs average the six strata within parent and then the three parents. The earlier receiver with its own full precision reached .8571 system AUC on extra delay versus normal propagation. The previous isotropic conditional scale reached .7403. At exactly that fitted scale, restoring the temporal shape gave .7349 with the original calibration and .7362 after normal-FIT recalibration. Direct direction replacement therefore recovered none of the .1168 gap. Direction changed which residual patterns were emphasized but its original normalizer was poorly matched to the new energies. [Controlled seed results](mechanism_seeds.csv) · [Archived reference](../relation_residual_scale/probe_seeds.csv)

| Matched normal scale fit | Local delay AUC | System delay AUC | Delayed receiver in top set | Own contribution when selected | Other receivers' contribution |
|---|---:|---:|---:|---:|---:|
| Isotropic, projection retained | .9316 | .7403 | .857 | .248 | .382 |
| Directional, projection retained | .9435 | .7903 | .898 | .314 | .432 |
| Isotropic, projection removed | .9325 | .7973 | .928 | .300 | .384 |
| Directional, projection removed | .9431 | .8122 | .925 | .344 | .435 |

The directional **matched refit** improved system delay AUC by .0500 with projection present and .0149 with projection absent. The interaction precludes a unique additive fraction attributable to direction. The complete revision recovered .0719 of the .1168 gap (about 62%); this includes the projection change and the matching fit. Its per-seed AUCs were .8109, .8411 and .7846. Its weak-edit system AUC was .5015 versus .5038 for the old scalar fit. The same-information system oracle from this bank reached .9506 on delay and .5298 on eight-point, 0.35-noise-SD weak changes. The bank has development exposure. Receiver identities are used only for attribution. [Every lag, noise and contrast](probe_auc.csv) · [Membership and contributions under all four views](mechanism_views.csv)

## Public detection and normal tails

Centering the projection input in the existing isotropic fit, with its original score calibration, changed AP by +.03231 on PSM, +.01391 on SWaT and +.03901 on SMD. Recalibrating that intervention gave +.03237, +.01392 and +.04066. These are controlled changes in the **existing fitted function**. On deleting that input and refitting the remaining coefficients with isotropic shape, the differences were +.02102, +.00896 and −.00140. With directional shape, deleting and refitting gave +.01638, +.00989 and +.01197 relative to directional keep. This is why the directly centered intervention cannot be reported as the performance of a trained no-projection model. [Seed and entity pairs](paired_entities.csv)

On real normal windows from the lowest receiver-volatility stratum, the across-seed median of the within-panel energy P99 on PSM rose from 104.2 (directional keep) to 1,864.2 (directional drop); SWaT rose from 10.0 to 27.5. On SMD the median over machine/seed panels fell from 3.36 to 2.59. For the original isotropic fit, direct centering on PSM moved energy P99 from 105.5 to 14,393.3 and calibrated local evidence P99 from 7.58 to 21.43 using the original calibration. Projection can suppress large normal errors as well as obscure anomalous deviations. In normal receiver-windows with projection at least two FIT SDs above center, the typical directly centered/original variance ratio was .008 on PSM and .007 on SWaT. Per-record clipping rates, pre/post projection means, residual block means and centered energies are recorded. These diagnostics characterize score tails. Threshold-specific system false alarms were not estimated. [Normal tails and full physical NLL](normal_tails.csv.gz) · [High-projection summaries](high_projection_summary.csv) · [Feature clipping](clipping.csv)

The predeclared directional/no-projection model had AP .36052/.73147/.19473 on PSM/SWaT/SMD. Relative to isotropic keep, AP changed by +.00550/+.00854/−.01933. Both VUS metrics fell on PSM and SWaT, and all four SMD metrics fell. Against the fixed-mean simple precision the corresponding AP values were .40142/.73029/.18760 for the comparator. There is partial recovery of lag discrimination and no uniformly superior public readout. We retained the same candidate and its source state on all targets. [Public four-metric tables](TABLES.md)

## Mixed and one-event learning

| QUERY AP (mean of three parents) | PSM | SWaT | SMD, 28 | SMD, eligible 10 |
|---|---:|---:|---:|---:|
| Z | .35476 | .80350 | .22477 | .31065 |
| Gaussian replay U | .35537 | .80364 | .22553 | .31294 |
| Robust replay U | .35563 | .80364 | .22778 | .31364 |
| Normal support | .35580 | .80361 | — | .31358 |
| Event F | .35833 | .79214 | — | .33584 |
| Random-parent event F | .35735 | .79185 | — | .26531 |

On all 28 machines robust U improved AP relative to Z by .00300 and relative to Gaussian replay by .00224. Versus replay, all three seed differences were positive, ranging from .00142 to .00321. Mean SMD ROC-AUC and VUS-ROC fell by .00178 and .00108 relative to replay. On PSM and SWaT the AP differences against replay were +.00027 and −.000003. Actual mean updates occurred in every run. The results give limited evidence for mixed adaptation under this detector and no operational guarantee against absorbing anomalies.

On the ten eligible machines, event F improved AP by .02519 relative to Z. Normal support alone contributed .00293 relative to Z, and adding the ranking term to the same normal-support plan gave a further .02226. The event increment was positive at every seed (.01617/.01807/.03253). Under the same event learning policy the pretrained parent exceeded the random parent by .07053 AP. This last difference is a separate comparison of initializations, including their fitted source metrics; it cannot be added to the support and ranking differences. On PSM the event increment was +.00254 with mixed secondary metrics. On SWaT it was −.01147, negative at each seed and across all four mean ranking metrics. The normal-support comparison isolates inclusion of the ranking loss at this fixed support, not a population effect of arbitrary labeled events. [All paired differences](paired_seeds.csv) · [Absolute results, dispersion and cohort sizes](table2.csv)

## Scope

The residual metric accounts for a substantial but incomplete part of the controlled delay gap. A degree of freedom that usefully protects normal projections can also suppress target anomalies, depending on the regime. Neither scalar normalization nor restoring the time shape settles which target regimes belong to the normal reference. The weak-change result and the opposite conditional effects of one-event supervision expose remaining questions about normal-state representation and the target learning objective. All target panels have prior development exposure. The same three-parent detector was used throughout; no further feature or model search was run.
