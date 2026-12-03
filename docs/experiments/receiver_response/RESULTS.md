# Detection and transfer with a peer-constrained normal reference

## What the attribution identifies

On the sealed excess-delay versus normal-propagation bank, the directional mean and its matching precision gave local/system AUC .9431/.8122 with its four-stratum calibration. Global calibration gave .9408/.8118. Keeping that mean but swapping in the preceding operating-state precision gave .9276/.5070 under the stratified rule. The affected receiver's delay hit rate in the system high-score set fell from .9248 to .1869. The opposite mean/precision swap gave .6596/.6052. Both parts of the distribution matter. A different precision can preserve a receiver's local rank across records while changing its rank relative to other receivers in the same record. The two calibrations did little to recover that loss. The old directional mean's mean-square errors on normal TEP/HAI SELECT were .6750/.1225; the operating-state mean's errors were .7163/.1418. [Crossover](attribution_seeds.csv) · [Source normal checks](normal_cross.csv)

The preceding model's block mean equaled its predicted level to at most 2.54e−7 on the lag-4 records, with zero gradient to all current peer values. Reinstating the uncentered historical estimate at the same operating-state weights changed local/system AUC from .7424/.5388 to .8797/.5099, using the global calibration algorithm fitted for each readout. At the sustained violation endpoint, substituting the legitimate receiver-level readout for the violated one moved the old reference by 1.5764 on average in absolute units. Replacing only the source-level intercept contribution moved it by .6719; replacing the common state moved it by .0181. These are separate swaps and need not sum. All swaps use paired generated trajectories. [Old reference interventions](old_level_intervention.csv) · [Level derivative](level_identity.csv)

## Does the revised reference continue to constrain a sustained plateau?

At endpoint 191, replacing only the violated receiver's history level by its legitimate counterpart moves that history and its lag-8 OLS intercept by 2.4 units. The new forecast moves by less than .00001 on average, versus 1.5743 for the preceding model and 2.4000 for the retrained rolling-origin control. The new source origin is evaluated on centered shape; the state excludes the receiver before pooling. Some system score still changes because other receivers can legitimately use the modified channel as a peer. The selected models had zero hidden-truth error, zero change in the receiver-excluded state, and positive current-peer gradients of the forecast level on every source and lag-4 panel. [Within-record substitutions](trajectory_intervention.csv) · [Individual generated trajectories](trajectory.csv.gz) · [Numerical checks](isolation.csv)

| Fixed contrast | Local receiver AUC | System AUC |
|---|---:|---:|
| End of transition: violation versus legal response | .6754 | .5192 |
| Sustained plateau: violation versus legal response | .8551 | .5716 |
| Sustained legal plateau versus clean | .7533 | .9712 |
| Extra delay versus normal propagation | .6148 | .5240 |
| Extra delay versus clean | .8142 | .5666 |
| Eight-point 0.35-noise-SD change versus clean | .5054 | .5005 |

At the sustained endpoint the matched rolling-origin control gives .5001/.4998 local/system AUC. Removing just the new peer DC at fixed weights gives .6412/.5234; completely bypassing the peer response gives .6217/.5265. Thus both the nonrolling reference and transmitted level contribute to this particular counterexample. Legal plateaus themselves rank highly against clean, however, and the transition-end violation contrast is weak. The detector does not generally explain away legitimate changes. The unrevised delay bank also distinguishes this capability from brief delay discrimination: the complete model's .5240 system AUC falls below both the preceding operating-state .5388 and directional .8122. The unchanged weak-change system AUC remains near chance. These controlled records have prior development exposure and their scores have no calibrated false-alarm interpretation. [Lag/noise cells](probe.csv) · [Per-record scores](probe_records.csv.gz)

## Public detection

| Target | AP | ROC-AUC | VUS-PR | VUS-ROC |
|---|---:|---:|---:|---:|
| PSM | .37630 ± .00712 | .61153 ± .00759 | .40857 ± .00701 | .63846 ± .00622 |
| SWaT | .72539 ± .00105 | .82921 ± .00083 | .59978 ± .00285 | .76150 ± .00235 |
| SMD | .25715 ± .01092 | .76867 ± .00660 | .28634 ± .01153 | .84124 ± .00692 |

Each seed first averages the 28 SMD machines equally. Against the preceding continuous-state model, AP changed by −.03478, −.00463 and +.02924, respectively. SMD gained on all four metrics; the other two targets lost VUS-PR. The gap to official TimeRadar AP narrowed on SMD from .21711 to .18787, and widened on PSM and SWaT. LEFT reached .49928 on SMD with target-normal training and different score availability. The simple level-deviation benchmark reached .43926/.74480/.42206 on PSM/SWaT/SMD. The revision does not establish comprehensive public competitiveness. [Public methods and rights](table1.csv)

The rolling-origin *retrained* control averaged .32598/.08076/.19827 AP. Its very low SWaT AP was present at all seeds (.0807/.0801/.0814). The full source reference improves all four public metrics over this control. At the *same weights*, however, suppressing only peer DC raises AP to .44906/.73330/.30798. This removes useful evidence on the persistent synthetic violation, while improving public ranking on all three domains. Fixed time coordinates likewise exceeded adaptive coordinates in public AP on all three; fixed Fourier was near the full method on PSM and weaker on SMD. No control replaces the predeclared full readout. [Matched training and bypasses](table3.csv) · [Device- and seed-paired effects](paired_entities.csv)

## Isolated target learning

| QUERY AP | PSM | SWaT | SMD28 | F-eligible SMD10 |
|---|---:|---:|---:|---:|
| Z | .36142 | .79735 | .29295 | .37158 |
| Robust replay U | .35102 | .80376 | .29920 | .40374 |
| Gaussian replay U | .36416 | .80269 | .30401 | .40059 |
| Robust U, state frozen | .35442 | .80291 | .29539 | .38900 |
| Target-only Gaussian U | .36397 | .80760 | .29848 | .38981 |
| F, normal support only | .36417 | .80075 | NA | .38506 |
| F, with event | .35581 | .79912 | NA | .45012 |
| F, random network | .28021 | .80973 | NA | .17437 |

Compared with same-axis Z, robust U gained .00640 on SWaT and .00626 on SMD28, while losing .01040 on PSM. Compared with matched Gaussian replay its effects were −.01314/+.00107/−.00480 on PSM/SWaT/SMD28. The small average SWaT advantage occurred in two of three seeds. Opening the state versus keeping it fixed changed AP by −.00340/+.00085/+.00381. These comparisons provide conditional evidence for moving the state, without a stable independent advantage for robust U. No threshold or seed was selected on QUERY. [All-machine panel](table2_all.csv) · [Paired seed differences](paired_seeds.csv)

On real normal diagnostic windows, level MAE moved from .6317 to .6629 on PSM, .5656 to .5185 on SWaT, and .3678 to .3047 on SMD. Normal system P99 changed from 1.5051 to 1.4961, 1.7861 to 1.7947 and 1.8007 to 1.7528 respectively. These scores do not estimate a calibrated false-alarm probability. They cannot establish absorption of individual real anomalies. [Normal windows, state changes and coverage](normal_summary.csv)

On eligible SMD, event ranking increased AP over matched normal support by .06505 and VUS-PR by .07285, with a .00092 ROC-AUC decrease. The paired AP gain was positive at every seed. On PSM, ranking lost .00836 on average and lost at every seed, reversing the preceding model's positive AP contrast. SWaT lost .00162. The project-trained F initialization exceeded random-network F by .07561 on PSM and .27575 on eligible SMD, but lost .01061 on SWaT. The random arm retains source-FIT statistical calibration and replay. [Eligible panel and denominators](table2_eligible.csv) · [Earlier evidence](../receiver_operating_state/RESULTS.md)

## Research judgment

The held-out receiver's persistent offset no longer redefines its own forecast level on the sealed trajectory. Protected origins and peer DC give an observable system response to that specific violation. The same operation overreacts to the legitimate plateau and lowers public AP relative to its same-weight DC bypass. The short-delay and weak-change results remain inadequate, and mixed target learning does not consistently beat ordinary replay. Public SMD and eligible SMD event learning offer useful local evidence; they cannot stand in for the missing results on the other targets. The substantive choice for discussion is which capability the paper must prioritize when preserving a persistent relation violation conflicts with accepting a legal level shift and retaining short-delay sensitivity. The present evidence does not support all three as a single established contribution. [Protocol](METHOD.md) · [Reproduction](REPRODUCTION.md)
