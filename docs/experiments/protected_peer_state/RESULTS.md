# Protected receiver-conditioned state learning

**The additional peer history improved normal level prediction across SMD devices. Its clearest detection benefit occurred after ordinary mixed replay on SMD.** Selective attention had a small and inconsistent public effect relative to uniform pooling. Short delayed responses and persistent violations remained distinguishable under Z. Weak eight-point shifts stayed close to chance, and legal persistent platforms still scored highly.

## 1. Public detection

Three individually source-selected models were scored on every public axis. The table shows mean AP. The full table contains AP, ROC-AUC, VUS-PR and VUS-ROC with sample SD, access rights, device counts and score availability. A seed's SMD result is the mean across all 28 machines. [Public table](table1_public.md) · [Paired structure controls](table3_structure.md)

| Source model | PSM | SWaT | SMD |
|---|---:|---:|---:|
| Archived protected Z | .46041 | .69106 | .25137 |
| Matched four-coordinate summary | .45942 | .69152 | .25174 |
| Matched uniform peer average | .45873 | .69126 | .25221 |
| Receiver-conditioned peer read | .45841 | .69188 | .25245 |

The new read achieved local gains on SWaT and SMD. Its public SMD AP still trails the archived receiver reference (.28856) and the separately trained LEFT comparison (.49928). On SWaT, the level-deviation baseline reached .74480. The fractional encoding and its precision directions were inherited; these comparisons measure the added time-domain history representation.

## 2. Target learning

Mean AP below uses the isolated QUERY panel. Ordinary replay and robust U share all 767 trainable coordinates, source replay draws and 2,000 updates. Each F control uses the original support and 240 updates. [Full same-axis results](table2_target.md) · [Paired four-metric contrasts](paired.md) · [All per-entity results](entity.csv) · [F eligibility](support_eligibility.csv)

| Condition | PSM | SWaT | SMD, 28 | SMD, eligible 10 |
|---|---:|---:|---:|---:|
| Z | .46592 | .76089 | .29033 | .32851 |
| Ordinary replay U | .47322 | .75579 | .30791 | .35276 |
| Robust U | .47908 | .75036 | .29696 | .34278 |
| Known-normal N | .48849 | .74109 | .31099 | .36492 |
| Normal-support continuation | .46316 | .74098 | NA | .33150 |
| Event F | .48383 | .75106 | NA | .37267 |
| Random-parent F | .43340 | .79147 | NA | .37683 |

Ordinary replay improved on its own Z on 19/28 SMD machines. Against the same-capacity summary under ordinary replay, the peer read gained .01024 AP, .01145 VUS-PR and .00770 VUS-ROC on SMD; PSM lost .00821 AP and .00978 VUS-PR. SWaT gained .00052 AP while losing .00224 VUS-PR. Robust U exceeded ordinary replay on PSM, trailed it on SWaT and lost on 25/28 SMD machines. Known-normal N cannot establish the effect of contamination because its time periods and access differ.

Event supervision improved on normal support by .02067/.01008/.04117 AP on PSM/SWaT/SMD10. The median SMD device difference was .00036; six improved and four declined. The largest device accounted for about 45% of summed positive gains. Against random-parent F, project-source F gained .05043 AP on PSM and lost .04041/.00416 on SWaT/SMD10. These compare different interventions. SWaT F remained below its own Z. [Device contrasts](device_spread.csv)

## 3. What information reached the score?

The source SELECT rule chose peer checkpoints 80/0/80 for seeds 2025/2026/2027. Each arm actually trained the full 960 steps. Returning the zero-output initialization for one seed is part of the frozen selection rule. [Source learning curves](source_learning.csv)

On independent normal SELECT, the peer model's Z reduced level MSE relative to the same-capacity summary by .05013 on PSM and .00918 on SMD; it increased by .00237 on SWaT. Centered-response MSE differences were approximately +.000013, −.000003 and less than .000001 in magnitude. On SMD the level error decreased on all 28 machines, while isolated Z AP improved on 19. Under ordinary replay, 23 machines had lower level MSE and 19 had higher AP; 15 had both. The median paired level-MSE change was −.02374. The mean (−13.52691) was dominated by machine-3-4 (−376.47105). [Normal prediction table](table3_normal.md) · [Device concordance](device_concordance.csv)

![Normal prediction, QUERY detection and event ranking by machine](device_evidence.png)

We compared sealed QUERY scores against each model's own event-free-footprint reference. With ordinary replay, replacing the summary with peer histories shifted the average event percentile by −.00107 on PSM, −.00023 on SWaT and +.00702 on SMD, in units from 0 to 1. Giving each contiguous event equal weight yielded −.00632, −.00411 and +.00637. On PSM the models' median score difference was −.00841 on clean footprints and −.01129 on event endpoints. This supplies evidence that the new mapping can explain some anomalous departures as well as normal levels. On SMD event ranking improved on average. A system label does not identify the affected variable. [Event and normal score changes](paired_rank_summary.csv) · [Absolute score tails](ranking_summary.csv)

On sampled clean QUERY footprints, the Z peer-minus-summary level-MSE differences inside/outside mixed-FIT context coverage were −.0076/−.0007 on PSM, +.0046/+.0104 on SWaT and −.0229/−.0314 on SMD. The outside SMD stratum had data for 26 devices. For AIT201 the differences were +.1291/+.2743; extra peer history did not correct this known mismatch. The coverage diagnostic uses distances of observed histories and conveys neither a normal label nor a commanded setpoint. [Coverage and prediction](context_summary.csv) · [Coverage definition](REPRODUCTION.md)

At Z, the original delayed-versus-propagated bank gave .7235 local conditional AUC and .6295 system AUC. The previous system scored .6311, the summary .6291 and the uniform read .6299. For sustained violation versus legal platform the new system reached .9483; legal platform versus clean also reached .9988. The original eight-point 0.35σ change yielded .5129 locally and .5041 at system level. A second sample under the same generator gave system AUCs .6539, .9447, .9942 and .5044 for delay, sustained violation, legal platform and weak change. Under ordinary replay the original system delay AUC fell to .5844/.5716/.5903 for PSM/SWaT/SMD28. Detecting a violation remains compatible with over-scoring a legitimate platform. These AUCs are ranking measures. [Local and system mechanism table](table3_mechanism.md) · [Adapted mechanism results](mechanism_summary.csv)

The evidence supports using permitted peer histories to learn normal levels and a conditional detection benefit on SMD. It leaves unresolved the reliability of the state inference outside observed regimes, the added value of selective weighting across domains, weak-change power and retention of delay selectivity during adaptation. All targets and both controlled banks have development exposure. [Method](METHOD.md) · [Reproduction and access](REPRODUCTION.md)
