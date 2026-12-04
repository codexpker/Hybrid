# What the revision changes in detection

## Evidence and decision on 4 December

1. We isolated the earliest loss by evaluating the same windows under the generating law and the frozen network. Both the fitted conditional mean and the comparison across receivers matter. The directional statistic recovers some information that is present before system pooling. [Four-cell diagnosis](DETECTION_CHAIN.md) · [full-precision cells](four_cells.csv)
2. The selected model improves the two controlled system rankings relative to the parent. The benefit is larger for delay than for a short weak level change. The change does not transfer uniformly to public detection. [Mechanism estimates](table3_mechanism.md) · [public four-metric table](table1_public.md)
3. The data do not establish a general weak-change advantage, reliable acceptance of legal platform changes, an independent adaptive-coordinate benefit or a net benefit of mixed learning. Source learning trades away part of the analytic response. [Mean/precision intervention](learning_intervention.csv) · [coordinate controls](table3_structure.md)
4. The scientific distinction for review is whether normal propagation can be represented across changes in operating level without losing short, low-noise responses. The fixed bank includes operating shifts for which centered validation does not establish the level reference. We retain both the parent detector and the revision for this judgment.

## Public detection

| AP on the public axis, mean of three seeds for project models | PSM | SWaT | SMD (28) |
|---|---:|---:|---:|
| Source-selected complete revision | .36505 | .70836 | .15840 |
| Matched archived protected peer model | .45841 | .69188 | .25245 |
| Same trained revision, joint NLL readout | .31776 | .15318 | .10963 |
| Same training and readout, inherited propagation only | .36312 | .72711 | .18035 |
| Simple level deviation | .43926 | .74480 | .42206 |
| LEFT under its archived permissions | .57741 | .54388 | .49928 |

The bounded directional readout improves AP over the *same revised weights* scored by NLL on all three domains. Against the actual archived parent, SWaT gains .01648 and PSM and SMD lose .09336 and .09405. On SMD only 3 of 28 machines improve, and the median paired change is −.0989. Fixed time, Fourier and history-conditioned orders have similar AP on these domains. The largest adaptive-over-fixed difference is on SMD, where all three are substantially below the parent. No target selects its own coordinate. Public Z, external permissions and availability are recorded separately. [Absolute four metrics and seed SDs](table1_public.csv) · [paired differences](paired.md) · [per-device comparisons](paired_public_entity.csv) · [matched controls](table3_structure.csv)

On the sealed SWaT QUERY axis the known problematic AIT201 local evidence still saturates: its 99th percentile on the 286,913 full-footprint event-free windows is 1.0000. Removing that coordinate after sealing changes mean Z AP from .78134 to .78146; Spearman correlation of the two system score streams is .99979. After ordinary replay the corresponding AP values are .77100 and .77101. Bounding contributions limits this receiver's influence on system ordering while leaving a local normal-reference problem. The full-channel score remains the only deployed one. [Per-seed AIT201 intervention](AIT201.csv)

## Mixed and few-event transfer

| Isolated QUERY AP | Z | Ordinary replay U | Known-normal N | Normal support | Event F | Random Z | Random F |
|---|---:|---:|---:|---:|---:|---:|---:|
| PSM | .34727 | .33579 | .34501 | .33575 | .34516 | .25153 | .25788 |
| SWaT | .78134 | .77100 | .77030 | .78404 | .77955 | .74417 | .77940 |
| SMD all 28 | .19184 | .18085 | .17926 | — | — | — | — |
| SMD eligible 10 | .17174 | .14988 | .14123 | .14658 | .13052 | .07437 | .07878 |

Ordinary source replay is the adopted U rule. Its net gain over Z is negative in all three domains and in 18 of 28 SMD machines. There is no separate newly proposed U objective to compare against it. On the archived controlled bank after U, delay AUC is .6346/.6239/.6835 and weak AUC .5088/.5170/.5147 for PSM/SWaT/SMD respectively, against source values .6981 and .5191. Target N with known-normal FIT likewise does not ensure improved QUERY AP. Its different permissions and time range preclude a contamination-only interpretation. [Paired and absolute QUERY results](table2_target.md) · [adapted mechanisms](adapt_mechanisms.csv)

Event supervision changes AP by +.00941/−.00449/−.01606 relative to normal support. Final F is below its own Z on all three eligible panels. On eligible SMD, F versus normal support yields five wins and five losses, with a median change of −.0004. F versus random F favors source initialization in nine of ten, mean +.05174. This contrast includes learning before target adaptation. Random Z to random F yields +.00635/+.03523/+.00441. SWaT's similar final F values across initializations coexist with quite different starting scores. Event and initialization contrasts answer separate questions. [Per-machine distributions](smd_spread.csv) · [paired raw metrics](paired_entity.csv.gz)

## What the mechanism controls establish

System AUCs for weak change and extra delay on the historical bank are .5191 and .6981, against .5041 and .6295 for the parent. On a fresh draw under the same generator assumptions they are .5129 and .7159, against .5022 and .6457. Delay remains well below the previously archived receiver result on its own protocol. The affected-receiver diagnostic for the complete candidate on the original bank reaches .5654 and .8601. It has location information unavailable to deployment. The labels refer to the original eight-point 0.35σ pulse and extra delay relative to legal propagation. [Complete and local results](table3_mechanism.csv) · [parent on fresh draw](fresh_parent.csv)

Relative to the learned revision, keeping the inherited propagation edges under matched training raises system delay AUC to .8072 while weak AUC is .5046. Before fitting the new corrections, the analytic propagation and test reach .9364 and .5786 for delay and weak change. At the same analytic mean, applying the learned precision alone gives .9670 delay. Applying the learned mean alone gives .5863. Source learning thus degrades the generated low-noise response, even though it slightly improves public AP against the analytic starting state on all three domains. On accepted HAI source edges the 95th percentile absolute held-block intercept discrepancy is 164.17 centered residual SDs. Centered agreement is insufficient evidence that an origin fixed by preprocessing predicts the receiver level. This measured discrepancy explains a pressure on mean training; its value is specific to the normal source sample. [Source diagnostics](source_reference.csv) · [normal FIT/SELECT curves](curves.csv) · [frozen-factor counterfactuals](learning_intervention.csv)

Persistent violation versus legal platform falls from .9483 to .8936 on the original bank. The legal platform itself scores far above clean (AUC 1.0000; fresh .9997). This is a ranking failure on legal changes, not an operating-point false-alarm estimate. Controlled delay and short weak gains do not establish a detector that simultaneously respects these operating changes. The historical receiver_response_gap retains its previously documented SMD advantage over its own matched self-only control. No historical maximum is reassigned to this model. [Frozen decision](CORE_DECISION.md) · [reference archive](../receiver_response_gap/)

The strong public baselines, loss on most SMD machines, weak discrimination near chance and unresolved legal-platform response limit the method claim. The fixed revision provides evidence for using local direction when scoring normal innovations and a concrete counterexample to training those innovations solely by normal likelihood. Protocols, rights and uncertainty are reported at the level of the actual experiment. [Method](METHOD.md) · [Reproduction and access](REPRODUCTION.md)
