# Learning a shared operating state for conditional multivariate anomaly detection

## Abstract

A change in the level of a process variable can represent a legitimate operating state or a violation of the response expected from its peers. We learn one continuous state from strictly past multivariate observations and use it to predict both a variable-specific level and a lagged response for each held-out receiver. Across three source-training seeds, replacing interval-constrained persistence with a learned level reference increased public average precision (AP) by .03269 on PSM, .00482 on SWaT and .01628 on SMD. Mixed adaptation reduced normal level error on all three domains but improved isolated detection AP only slightly on SWaT. In an equal-energy regime experiment, system AUC for a violated versus legitimate response fell from .5784 at the transition endpoint to .4937 after the plateau filled the recent history. The model improves the flexibility of the receiver reference. Recognizing a persistent abnormal regime remains unresolved. [Three groups of results](../../docs/experiments/receiver_operating_state/TABLES.md)

## 1. Problem and related work

When a driver moves to a new operating level, a follower can legitimately move by a different amount and with a delay. In the previous receiver, historical volatility selected one of four normal intervals. Different roles can have similar volatility, and an offset cannot update the forecast level beyond a hard boundary. Conversely, a predictor can learn to reproduce an abnormal regime once it enters the history. These effects matter when target data contain both normal and anomalous observations.

COMET encodes normal patterns into a codebook for transfer. CANDI uses high-scoring validation normals to identify potential false positives. PUAD uses shared and series-specific prototypes. We examine whether a continuous past state can govern both receiver levels and responses, and whether changing this state improves detection with mixed target inputs. These questions can be tested separately with a level-reference control and a fixed-state update. [COMET](https://arxiv.org/html/2602.01635v1) · [CANDI](https://doi.org/10.1609/aaai.v40i17.38524) · [PUAD](https://proceedings.mlr.press/v202/li23d.html) · [Technical comparison](../../docs/experiments/receiver_operating_state/NEIGHBORS.md)

## 2. Conditional model

At endpoint \(t\) we withhold the last eight observations of receiver \(c\). Historical multiscale patches at widths 8, 16 and 32, fractional-coordinate features, historical level and log scale enter a role vector \(h_c\) computed from the preceding 64 observations. The average of these vectors feeds one learned four-dimensional state \(z\). Other variables' already arrived observations can enter the physical sender pathway. With \(z'=z+\tanh(B[z;1])\), the receiver mean is
\[
\mu_c=(a_{0c}+a_c^\top z')\mathbf1+d_c+g_c\sum_\ell\alpha_{c\ell}(z')D_{c\ell}.
\]
The first term sets the block level. The history prediction \(d_c\) and the physical lag responses \(D_{c\ell}\) are centered across the eight leads. Historical regression supplies candidates at lags 0, 4, 8 and 16. Their validity and state-dependent weights determine their contribution. Roles, noise levels and lag preferences can differ by receiver. Each block score is available at its last observation.

A positive physical precision \(P_c\) and the innovation \(r_c=Y_c-\mu_c\) define \(Q_c=r_c^\top P_c r_c\). Normal TEP and HAI observations train the source network by minimizing mean composite conditional Gaussian loss \((Q_c-\log\det P_c)/16\). Score calibration divides \(\log(1+Q_c/8)\) by its 95th percentile on normal source FIT. Deployment averages the largest \(\lceil\sqrt C\rceil\) receiver scores. The receiver conditionals define the training objective; a normalized full-system joint density has not been established. [Full equations and parameter paths](../../docs/experiments/receiver_operating_state/METHOD.md)

## 3. Target learning and evaluation

Frozen Z uses the model selected on normal SOURCE SELECT. U and F independently start from Z. Twenty state-map coefficients change the inferred operating state, its receiver levels and lag probabilities. Sixteen response coefficients change receiver gains. Precision and score calibration stay fixed. Robust U minimizes a logarithmic target residual loss with normal source replay for 2,000 updates. Controls use Gaussian replay, Gaussian target-only updates, or identical robust replay with the state fixed. One-event F trains for 240 steps with normal supports, replay and ranking on the final score. Controls remove only event ranking or skip project network training while retaining normal calibration and replay permissions.

Public and isolated QUERY comparisons have separate endpoint sets. SMD metrics are calculated per machine and averaged equally within each seed. Public Z and mixed U cover all 28 machines. Event-supervised F and its paired Z/U comparisons use the ten previously eligible machines. Target datasets have historical development exposure. External detectors differ in their preprocessing, training and score availability. [Full permission panels and paired effects](../../docs/experiments/receiver_operating_state/TABLES.md)

## 4. Public detection

The learned-state model reached AP .41107, .73001 and .22791 on PSM, SWaT and SMD. The matched interval model reached .37838, .72519 and .21162. All four metrics improved on PSM and SMD. On SWaT, ROC-AUC and both VUS metrics fell. Official TimeRadar reached .49407 AP on PSM and .44502 on SMD. Substantial absolute detection gaps remain. [Public results](../../docs/experiments/receiver_operating_state/table1.csv) · [Matched controls](../../docs/experiments/receiver_operating_state/table3.csv)

## 5. Mixed and one-event transfer

Robust U changed isolated AP relative to Z by −.00808, +.00052 and −.00735 on PSM, SWaT and SMD. Normal level MAE fell on all three domains, from .3330 to .2786, .0684 to .0537 and .2139 to .2028. Event ranking improved AP relative to normal supports by .01462 on PSM and .01634 on eligible SMD, and cost .00185 on SWaT. Source-initialized F also scored below its random-network control on SWaT. [All-machine comparisons](../../docs/experiments/receiver_operating_state/table2_all.csv) · [Eligible comparisons](../../docs/experiments/receiver_operating_state/table2_eligible.csv) · [Normal diagnostics](../../docs/experiments/receiver_operating_state/normal.csv)

## 6. Mechanism and limitations

At fixed weights, removing the centered peer response lowered public AP on PSM and SMD and barely changed SWaT AP. Fixed time coordinates outperformed adaptive fractional coordinates on PSM and SMD. For excess delay versus normal propagation, local receiver AUC was .7424 and system AUC was .5388, below the previous directional model's .8122. The regime control held receiver edit energy, duration and smoothness equal while changing whether the follower moved in the expected direction. System discrimination approached chance on the sustained plateau. The unchanged eight-point perturbation of 0.35 conditional noise SD gave .4998 system AUC. [Controlled comparisons](../../docs/experiments/receiver_operating_state/controlled_summary.csv) · [Earlier detector](../../docs/experiments/receiver_operating_state/../receiver_metric_shape/RESULTS.md)

## 7. Conclusion

A learned past state removes a real restriction on receiver level updates. Public evidence supports the learned level reference on PSM and SMD; event supervision also helps PSM and eligible SMD relative to normal-support training. Yet public performance gains coexist with higher source-model normal score tails than the interval control. Mixed updates reduce normal errors without reliably preserving anomaly ranking. The measurements do not identify absorption of particular anomalies as the cause. Neither stable weak-change discrimination, sustained regime selectivity, consistent benefit from fractional coordinates, nor recovery of earlier system delay performance follows from these results. [Evidence and limitations](../../docs/experiments/receiver_operating_state/RESULTS.md) · [Reproduction](../../docs/experiments/receiver_operating_state/REPRODUCTION.md)
