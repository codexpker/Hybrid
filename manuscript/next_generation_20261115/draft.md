# Learning a protected normal level from peer histories for multivariate anomaly detection

## Abstract

A sensor's own recent history can absorb a sustained fault into its normal level. We learn a level correction from other sensors' strictly past histories, queried by the receiver's centered dynamics, and evaluate it within a protected joint likelihood for delayed multivariate responses. Paired comparisons separate the available peer information, model capacity and selective attention. Across 28 SMD devices the peer model reduced normal level error on every device at Z, yet increased isolated AP on only 19. Under ordinary mixed replay it gained 0.0102 AP over the same-capacity summary on SMD and lost 0.0082 on PSM. The model retained a system response to extra delay and persistent relation violations, while scoring legitimate sustained platforms highly and performing near chance for short weak changes. The results support a conditional value of peer history for normal modeling and detection under domain transfer.

## Research question

A level shift can persist in the recent history of an affected sensor. A detector that updates its normal reference from that sensor's recent average can lose the discrepancy it is intended to detect. Other sensors sometimes carry information about a legitimate operating change before the scored block arrives. The question is whether a learned, receiver-specific reading of those histories explains normal variation while retaining evidence of abnormal responses in the final system ranking.

The preceding model used four frozen state coordinates and could learn limited changes in conditional levels and delayed response amplitudes. In SWaT, raw peer histories carried information about AIT201 within an observed operating range, yet its subsequent level lay outside almost the entire range seen during mixed FIT. We evaluate the same predictor in PSM, SWaT and SMD, including conditions with poor coverage. Public targets and controlled banks have historical development exposure. [Previous conditional model](draft_protected_target_response.md) · [Archived coverage evidence](../../docs/experiments/protected_target_response/fit_coverage.csv)

## Protected conditional representation

At a release time we observe a 64-point history \(H\) followed by a complete eight-point block \(Y\). For receiver \(c\), the query consists of eight centered patch means, the receiver's historical log scale and its four inherited centered-history role loadings. Each sender supplies eight absolute patch means and its log scale. The signed patch means use an inverse-hyperbolic-sine transform. A shared encoder maps each sender independently to a 12-dimensional token \(v_j\). Conditioning excludes the receiver before attention normalization,
\[
 q_c=\tanh(W_qh_c+a_q),\qquad
 \alpha_{cj}=\frac{\exp(q_c^\top v_j/\sqrt{12})}
                    {\sum_{i\ne c}\exp(q_c^\top v_i/\sqrt{12})},\quad j\ne c,
 \qquad u_c=f_\theta\!\left(q_c,\sum_{j\ne c}\alpha_{cj}v_j\right).
\]
The last scalar layer of \(f_\theta\) starts at zero. A constant translation of the receiver's own history leaves its centered query and its peer tokens unchanged. Other receivers may read that translated channel. The new mapping uses time-domain observations alongside a previously trained fractional-coordinate representation. The study changes the mapping from permitted history to the normal level.

Write \(b_c\) for the protected parent prediction, \(\delta_c\) for its historical response, \(j(c)\) for its inherited sender, and \(G_c\) for its physical gain. With the archived level features \(z_c\), the updated level is \(b'_c=b_c+u_c+z_c^\top h\). At each observation within the block the innovation is
\[
 e_c=Y_c-b'_c-(1+\tanh r)\delta_c
       -(1+\tanh v)G_cL_4(Y_{j(c)}-b'_{j(c)}).
\]
The four-step shift \(L_4\) zero-pads at the block boundary. In temporal order this innovation map has unit Jacobian determinant. For each of the two source modes let \(P_{kc}\) denote the inherited physical precision including its bounded calibration, and \(\pi_k\) the calibrated prior. The negative log likelihood per scalar observation is the single deployment score
\[
 S=-\frac{1}{8C}\log\sum_k\pi_k
 \exp\left[-\frac12\sum_c\{e_c^\top P_{kc} e_c-\log|P_{kc}|+8\log(2\pi)\}\right].
\]
The frozen source law supplies its precision and prior descriptors before the learned offsets. Scoring requires the whole block. The local mechanism diagnostic conditions this same law on the other observed variables and uses a known receiver only in evaluation. [Full mathematical and sampling contract](../../docs/experiments/protected_peer_state/METHOD.md)

## Source learning and target access

Normal TEP and HAI records contribute equally to source training. The final layer starts at zero, then the query, sender encoder and level decoder learn jointly using the deployed NLL. Each of three paired source seeds has 960 updates and the same normal SELECT rule. One control encodes the four old state coordinates with the same network capacity. A second independently trained control averages the same peer tokens uniformly. Both retain the receiver query in the level decoder. Comparing learned and uniform pooling therefore tests selective weighting; comparing the peer arm with the four-coordinate arm tests the expanded inputs and their tokenization. [Source learning curves](../../docs/experiments/protected_peer_state/source_learning.csv)

Z freezes the selected source endpoint. Each target update starts independently. Ordinary and robust U receive identical mixed FIT windows, normal source replay, optimization budgets and trainable parameters. The robust target loss limits the influence of windows above its source-derived transition. N uses designated target-normal FIT, and its disjoint normal SELECT measures level and centered-response errors. F and normal-support continuation share normal windows, budget and trainable parameters; one-event F adds ranking supervision on the same deployment score. The random-parent F retains permitted preprocessing, source statistics, replay and support while omitting project neural source training. For all modes inference uses fixed final weights. A repeated or extreme target state can be legitimate or abnormal under these permissions. [Evaluation and reproduction](../../docs/experiments/protected_peer_state/REPRODUCTION.md)

## Public detection

The source-selected receiver-conditioned model obtained public AP of 0.4584 on PSM, 0.6919 on SWaT and 0.2525 on SMD. With identical source training and a uniform mean of the peer tokens the corresponding values were 0.4587, 0.6913 and 0.2522. A nonlinear read of the four inherited coordinates yielded 0.4594, 0.6915 and 0.2517. The small differences leave limited evidence for receiver-selective weighting in frozen transfer. Absolute gaps also remain. LEFT achieved 0.4993 on the SMD common panel under its archived training and window-access conditions. On SWaT the simple level comparison reached 0.7448. [Four public metrics, standard deviations and access](../../docs/experiments/protected_peer_state/table1_public.md)

## Mixed learning and event support

On the isolated QUERY panel the learned peer model achieved the following AP values. The 10-device SMD column restricts every row to the fixed support-eligible subset.

| Training condition | PSM | SWaT | SMD (28) | SMD (10) |
|---|---:|---:|---:|---:|
| Frozen source | .4659 | .7609 | .2903 | .3285 |
| Ordinary mixed replay | .4732 | .7558 | .3079 | .3528 |
| Robust mixed replay | .4791 | .7504 | .2970 | .3428 |
| Known-normal target FIT | .4885 | .7411 | .3110 | .3649 |
| Normal support | .4632 | .7410 | — | .3315 |
| Single-event F | .4838 | .7511 | — | .3727 |
| Random-initialization F | .4334 | .7915 | — | .3768 |

On SMD, ordinary replay gained 0.0176 AP and 0.0225 VUS-PR over the peer model's own Z. Relative to the matched summary under ordinary replay it gained 0.0102 AP and 0.0115 VUS-PR. The PSM comparison against that same summary lost 0.0082 AP; SWaT gained 0.0005 AP and lost 0.0022 VUS-PR. Robust weighting reduced AP relative to ordinary replay on 25 SMD machines. SWaT's frozen score exceeded both mixed updates. These comparisons hold access, budget and final-endpoint rules fixed. [Matched differences](../../docs/experiments/protected_peer_state/paired.md)

The event provided incremental supervision on all three domain averages. On eligible SMD machines the mean F advantage over normal continuation was 0.0412 AP, with a median of 0.00036 and six wins in ten. Source-initialized F exceeded random-parent F on PSM, while random initialization had the higher mean on SWaT and eligible SMD. Event supervision and source initialization answer separate questions. [Absolute results and device-level distributions](../../docs/experiments/protected_peer_state/table2_target.md)

## Normal prediction, event rankings and controlled mechanisms

The full model's selected source steps were 80, 0 and 80. On held-out SMD normal windows the peer read reduced frozen level MSE on all 28 devices relative to the nonlinear summary. Only 19 saw higher isolated Z AP. Changes in centered-response MSE were small. Under ordinary replay the median SMD level-MSE difference was −0.0237, and one device accounted for most of the mean difference. The analysis therefore distinguishes improvements in physical level prediction from changes in the order of events. [Normal prediction results](../../docs/experiments/protected_peer_state/table3_normal.md)

![Paired normal prediction, AP and event ranking changes for every SMD device](../../docs/experiments/protected_peer_state/device_evidence.png)

With ordinary replay, events on PSM lost an average 0.0063 in percentile rank against clean observations when each event received equal weight. SWaT lost 0.0041 and SMD gained 0.0064. On SWaT the Z change increased AIT201's event-free level MSE both inside and outside the range identified by the multivariate coverage diagnostic. Learning from other channels supplied useful levels on some devices. Membership in an observed context range supplies no independent evidence that an operating change is authorized. [Ranking attribution and coverage](../../docs/experiments/protected_peer_state/RESULTS.md)

For the frozen model, delay relative to normal propagation yielded 0.724 local conditional AUC and 0.630 system AUC on the original bank. The archived parent yielded 0.631 system AUC. At the sustained endpoint the new system separated violation from legal propagation (0.948) but also ranked legal propagation above clean controls (0.999). The 0.35σ change lasting eight observations produced 0.504 system AUC. The further sample under the same generator reproduced that weak-change limitation. Ordinary mixed adaptation reduced the system delay response across the three target groups. The statistical evidence concerns the fixed histories, access and changes tested. [Controlled contrasts and matched read ablations](../../docs/experiments/protected_peer_state/table3_mechanism.md)

## Conclusion

The protected representation learned a normal level from other sensors without allowing the receiver's own long-lasting offset to directly set its reference. For SMD this improved normal prediction across devices and raised system detection performance under ordinary replay relative to the matched capacity control. General cross-domain detection gains, reliable identification of legitimate sustained changes, and sensitivity to short weak anomalies remain open. The newly trained portion operates in the time domain, so these results do not establish an additional fractional-coordinate contribution.
