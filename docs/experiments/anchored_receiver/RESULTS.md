# Receiver-conditional detection from an anchored normal reference

## What the crossed distributions identified

On matched normal windows, the archived neural mean reduced receiver MSE relative to constrained persistence on PSM (.095 vs .151) and SMD (.519 vs .723). On SWaT the order was reversed (.054 vs .050). Precision changes left these errors unchanged, as required. At the same neural mean, using network physical precision raised mean local energy on SMD from 27.1 to 970.2. Both numbers are means over the same normal receiver-windows and can be dominated by large energies; neither is an empirical false-alarm rate.

On the common public axis, the seed-2025 crossover gave the following AP values. Each row uses freshly fitted score units from the same normal-source windows and the same top-receiver aggregation.

| Mean | Physical precision | PSM | SWaT | SMD |
|---|---|---:|---:|---:|
| Network | Network | .37387 | .72610 | .13090 |
| Constrained persistence | Simple | .39170 | .73076 | .17319 |
| Network | Simple | .40353 | .73027 | .18771 |
| Constrained persistence | Network | .36255 | .72679 | .10788 |

Using simple precision exposed value in the archived mean on PSM and SMD. It did not improve SWaT over persistence. The crossover changes the receiver contributions even though it keeps the pooling rule fixed. For instance, PSM receiver 2 (zero-based) appeared in the top set in 67/96 normal windows with the neural pair, and 44/96 with the same mean and simple precision. The respective mean contributions to the system score were 1.660 and 2.370. Frequency and magnitude need separate reporting. These fixed-weight rows are diagnostic and do not determine deployment by target. [Normal errors, energy and coverage by condition](normal_cross.csv) · [All receiver counts and contributions](normal_top.csv)

## Complete public detection

Across three matched seeds, public AP for the revised source-trained endpoint model is .33299 ± .00352 on PSM, .71724 ± .00111 on SWaT and .15271 ± .00340 on SMD. Constrained persistence achieves .39170, .73076 and .17319. Relative to the archived conditional network, AP changes by −.03184, −.00608 and +.03411. All four SMD metrics improve against the archive; 12 of the 28 machines improve in seed-mean AP against persistence. The SMD median machine difference against persistence is −.00457, with a range of −.18875 to +.06651. On SWaT the reference retains better AP/ROC-AUC, while revised VUS-PR/VUS-ROC exceed it by .02642/.02833. Official TimeRadar AP remains .49407/.73418/.44502 under its own pretraining and temporal permissions. [Absolute performance, external baselines and denominators](TABLES.md)

The matched joint-NLL network obtains .36184/.72392/.16765 AP, exceeding decoupled training on each domain mean. The mean-only part of the decoupled model has lower selected normal standardized squared loss (half-MSE .570 versus .586 averaged across seeds), while selected joint NLL favors joint training (−1.040 versus −.880). The three endpoint parents select steps 3,040, 1,440 and 3,360 and stop at 3,840, 2,240 and 4,160 under the same patience rule. The public comparison therefore tests endpoints chosen for normal predictive learning. On public AP the decoupled endpoint model trails its history-only control everywhere; it exceeds the pure time-coordinate control on SWaT only. Neither detaching variance gradients nor selecting fractional coordinates establishes a general advantage in detection. [Selection curves](curves.csv) · [Paired four-metric results](paired.csv)

## Mixed and one-event use

On each task's isolated suffix, robust U minus Z changes AP by +.00077 on PSM, +.00014 on SWaT and −.00054 on all SMD machines. Robust versus Gaussian replay gives −.00047/+.00016/+.00761. The SMD comparison shows less degradation than Gaussian replay, while averaging below frozen Z. The update does affect conditional predictions: across task–seed pairs its median lag-distribution total variation on normal inputs is .0256, its mean-block displacement is .0726 historical SD in RMS, and the highest-weight eligible lag changes on a median 2.23% of leads. These measurements establish a functioning relation-update path. They do not establish anomaly-contamination protection. [Normal-panel effects](adapt_effects.csv)

One-event F minus normal support gives +.01027/−.00897/+.02244 AP. On SMD the three matched differences are +.02941, +.02194 and +.01596 on the same ten eligible machines. PSM changes sign across seeds, and SWaT loses AP in each seed. Against the matched F omitting project neural pretraining, source-initialized F loses .06875/.01784/.07344 AP. The initialization control retains normal-source calibration and replay. PSM and SWaT report one supported event per task, and the SMD F findings concern the eligible ten. These comparisons do not establish broadly beneficial two-stage training. [Matched one-event and mixed results](TABLES.md)

## Does normal relation learning reach the decision?

The new endpoint model selects the generating lag with mean mass .989/.975/.952 on the low-noise lag-4/8/16 followers. Their MSE is .0038/.0029/.0024, compared with 1.225/1.241/1.127 for the random network with the **same** source normal statistics. Its predicted marginal variances are .723/.734/.739 against the true .0016. On the HAI panel separated in time from both FIT and checkpoint selection, nominal receiver-level 90% coverage is .966. The corresponding target-normal diagnostic rates on PSM, SWaT and SMD are .966, .983 and .974. Normal-interval coverage and local energy tails are distinct from a system alert budget. The disjoint source diagnostic could not include a full unused TEP SELECT window. [Normal relation fit](probe_normal.csv) · [Disjoint receiver diagnostics](disjoint.csv)

In the extra-delay versus normal-propagation contrast, receiver AUC is .849 for the revised model, .576 for the revised history control and .614 at zero correction; their system AUCs are .529, .524 and .549. Keeping the initial normal score calibration when reading the trained endpoint model gives .525 system AUC, so changing calibration alone does not account for this loss. The preceding receiver model retains its .857 system AUC. These figures use a single controlled development seed with separate AUCs for each of six lag/noise settings. They are not pooled independent training repeats. The new conditional mean tracks followers, but their innovations rarely move the complete ranking enough in this bank.

| Generating lag | Innovation SD | Endpoint system AUC | History-only system AUC | Endpoint oracle | History oracle |
|---:|---:|---:|---:|---:|---:|
| 4 | .04 | .536 | .552 | 1.000 | 1.000 |
| 4 | .40 | .512 | .523 | .903 | .806 |
| 8 | .04 | .544 | .511 | 1.000 | 1.000 |
| 8 | .40 | .521 | .496 | .906 | .906 |
| 16 | .04 | .535 | .542 | 1.000 | 1.000 |
| 16 | .40 | .528 | .520 | .894 | .894 |

At lag four, the history cutoff hides half of the needed driver block. At lag eight and sixteen all eight aligned driver observations are already in history. Differences there concern how the two networks select and use available information; they do not establish additional information from the actual generating sender. The oracle uses the true conditional, including the reverse conditional of a hidden driver given an already observed follower where applicable.

For an eight-point shift of 0.35 conditional SD, the matching endpoint oracle reaches receiver/system AUC .597/.530 on this finite bank. The revised model reaches .531/.501. This reference quantifies both the limited strength of the edit and the further loss under system pooling. It is not a performance ceiling for all possible detectors. No cumulative detector, overlapping-window independence or earlier release time is assumed. [Every comparison and denominator](probe.csv)

**Interpretation.** Starting at persistence gives an exact normal-reference control. Delinking gradients protects the mean update from the precision objective, but the learned physical precision and system pooling still fail to transmit much of the local delay evidence. The SMD improvement over the archived detector and the matched one-event gains coexist with lower source-transfer AP than persistence on every domain. The fixed revision has not resolved the main detection gap.
