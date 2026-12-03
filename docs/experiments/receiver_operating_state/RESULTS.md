# Operating-state receiver results

## Public detection

Public four-metric results are averaged over three matched source seeds; each SMD seed first averages its 28 machine metrics. AP, ROC-AUC and both VUS measures are on their original 0–1 scales.

| Target | AP | ROC-AUC | VUS-PR | VUS-ROC |
|---|---:|---:|---:|---:|
| PSM | .41107 ± .02533 | .60320 ± .01463 | .44644 ± .02382 | .64168 ± .01262 |
| SWaT | .73001 ± .00553 | .82787 ± .00725 | .63688 ± .00525 | .78267 ± .00162 |
| SMD | .22791 ± .01543 | .76070 ± .01940 | .25974 ± .02331 | .83617 ± .01659 |

With matching source inputs and normal selection policy, replacing interval persistence by the learned reference raised AP by .03269 on PSM, .00482 on SWaT and .01628 on SMD. All four metrics improved on PSM and SMD. SWaT lost .00771 ROC-AUC, .01139 VUS-PR and .02272 VUS-ROC. The SMD paired AP increase was positive at each seed, on 17, 23 and 14 machines respectively. Against the preceding complete directional receiver, AP changed by +.05056, −.00145 and +.03317; this comparison includes changes in training, reference and readout. The new model exceeded constrained persistence AP on PSM and SMD, but remained well below official TimeRadar AP (.49407 and .44502) on those domains. Externally trained detectors use different data and score availability. [Matched and external comparisons](table1.csv) · [Per-machine pairs](paired_entities.csv)

Adaptive FRFT minus matched time-coordinate AP was −.03775 on PSM, +.00334 on SWaT and −.01365 on SMD. The fixed Fourier results were .42354, .72247 and .20829. The experiment offers no consistent independent advantage for a learnable rotation. It varies coordinates in both the multiscale encoder and precision; it does not identify either site's effect in isolation. [Structure and readout comparisons](table3.csv)

## Can the model learn a legal target level?

The shared state received source likelihood gradients and the selected normal-source likelihood improved at all seeds. The selected adaptive steps were 1440, 800 and 1680. For real target-normal blocks whose true mean fell outside the archived source interval, the derivative of the reference level with respect to the new state correction was nonzero throughout the sampled panels. Robust U moved these forecasts in absolute value by .2294, .1027 and .0996 on PSM, SWaT and SMD, respectively (means of record/seed panels in model input units). On SWaT the fraction of such predictions outside the old interval rose from .064 to .397. This is a measurable freedom that hard clipping denied the former offset.

Against the matched interval model at Z, the new model actually had **higher** normal system score P99 on all three domains, at 1.941 versus .987 on PSM, 1.702 versus 1.100 on SWaT and 2.417 versus 2.315 on SMD. Scores here are in each source model's fixed normal-FIT units. Nominal receiver-level coverage was .790/.942/.930 for the learned model, compared with .977/.983/.975 for interval persistence. The different precision models also affect nominal widths. The tails do not give a system false-alarm rate.

Within the new model, robust U reduced normal level MAE from .3330 to .2786 on PSM, .0684 to .0537 on SWaT and .2139 to .2028 on SMD. Nominal interval widths stayed fixed; coverage rose to .841/.964/.949. Normal system P99 fell to 1.730/1.580/2.386. Lag probabilities changed, with mean absolute shifts .0160/.0184/.0050. Thus actual levels and responses moved, although these changes were not consistently useful for ranking anomalies. [Per-record normal predictions, coverage, tails and response](normal.csv) · [Outside-interval check](level_checks.csv)

## Mixed and one-event adaptation

| Isolated QUERY AP | PSM | SWaT | SMD, all 28 | SMD, eligible 10 |
|---|---:|---:|---:|---:|
| Z | .41121 | .80292 | .26497 | .31529 |
| Target-only Gaussian | .39394 | .80276 | .25818 | .30639 |
| Gaussian source replay | .39917 | .80308 | .25970 | .30683 |
| Robust source replay | .40313 | .80344 | .25762 | .30317 |
| Robust replay, state update disabled | .41197 | .80294 | .26652 | .31658 |
| Normal support | .40901 | .80248 | — | .31035 |
| Event F | .42363 | .80063 | — | .32669 |
| Random-network event F | .29880 | .81317 | — | .22794 |

Robust U lost .00808 AP against Z on PSM and .00735 on SMD, while gaining .00052 on SWaT. Against Gaussian replay, differences were +.00396, +.00036 and −.00208. Opening state movement relative to gain-only robust replay changed AP by −.00884, +.00050 and −.00890. The SMD U−Z AP contrast was heterogeneous: −.02717, +.00216 and +.00294 by seed, with 4, 17 and 15 machines improving. Declaring that all target learning harmed detection would overstate the evidence. Source replay and bounded influence did not establish a generally advantageous state update. [Complete cohort](table2_all.csv) · [Paired changes](paired_seeds.csv)

At the fixed eligible supports, event F exceeded normal-support continuation by .01462 AP on PSM and .01634 on SMD10; both comparisons improved all four mean metrics. SWaT lost .00185 AP and all three secondary metrics. Project-trained F exceeded its random-network counterpart by .12483 AP on PSM and .09875 on SMD10, but fell .01254 below it on SWaT despite positive VUS differences there. This is a separate initialization contrast, conditional on source statistical calibration and replay. No F endpoint exists for the other 18 machines. [Eligible cohort](table2_eligible.csv)

## Counterexamples and scope

| Controlled comparison (system AUC, average over parents) | Complete | Same weights, centered peer response removed |
|---|---:|---:|
| Legal transition versus clean, endpoint 120 | .8565 | .8878 |
| Violated versus legal transition, endpoint 120 | .5784 | .5116 |
| Legal plateau versus clean, endpoint 191 | .7378 | .7074 |
| Violated versus legal plateau, endpoint 191 | .4937 | .4974 |
| Extra delay versus normal propagation | .5388 | .5017 |
| Eight-point 0.35σ weak edit versus clean | .4998 | .5006 |

Peer response made a measurable contribution to deployment. Removing it reduced public AP by .01069 on PSM and .00637 on SMD and increased it by .00003 on SWaT. But the full system scored legitimate transitions above clean too. Once the shifted regime filled the whole history it did not reliably distinguish the opposite-direction sustained change. The legal and violated receiver edits have identical magnitude, time envelope and persistence, verified directly against their generator.

On the inherited delay bank, comparing with clean alone yielded .9662 local AUC and .6020 system AUC. Comparing against **normal propagation** instead gave .7424 locally and only .5388 system-wide. The preceding directional receiver obtained .8122 system AUC on this same development bank. System-level delay capability has materially regressed under the complete revision; the live peer path and its bypass contrast do not recover it. The fixed weak perturbation likewise gives little system-level separation. [Lag/noise-specific results](probe.csv) · [Paired record scores](probe_records.csv.gz)

## What the paper can retain

One learned, strictly historical operating state can govern receiver-specific levels and lag weights in the same residual test; moving this state can correct levels previously beyond a clipped source interval. There is matched public evidence for the learned level reference on PSM and SMD, and conditional evidence for event learning on PSM and eligible SMD. The evidence does not establish stable discrimination of legitimate versus violated sustained regimes, retention of the former system delay response, uniform FRFT value, or a net benefit of mixed state adaptation. In particular, the simultaneous fall in normal errors and QUERY AP shows why normal fit alone is insufficient. It does not identify absorption of particular anomalies as the cause. These are limits of the tested complete method on historically exposed targets.
