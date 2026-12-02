# Conditional normality at matched sensor–time coordinates

The frozen public detector and its three experiment groups remain at [a97a325](../local_evidence/RESULTS.md). This prototype asks whether a normal-source model can distinguish a change in local temporal dependence **after accounting for the reconstruction evidence at the same receiver and time**. Only normal TEP/HAI and simulated records enter this experiment. PSM, SWaT and SMD remain the public tasks. This run made zero target forwards or target updates.

## Problem, evidence and intervention

The previous 369-parameter head read local, hand-measured relationships but received the native detector only as one endpoint variance. Its localized representation had no time-aligned reconstruction information. In addition, its common-edit comparator need not preserve the relationship it was meant to control. For a true follower \(Y_t=D_{t-\ell}+\eta_t\), the old common edit of a signal \(X\) was \(X'_t=X_t+a g_t(X_{t-\ell}-X_t)\). The change in the generating residual contains
\[
 a(g_t-g_{t-\ell})(D_{t-2\ell}-D_{t-\ell})+a g_t(\eta_{t-\ell}-\eta_t).
\]
With a localized envelope, the first term generally survives. Matching overall input energy changes \(a\) and does not enforce a zero conditional residual.

We reproduced all 128 old lag-8 local diagnostic scores across the original two width panels and four views. Mean conditional residual change on the known edges was 0 for clean, 0.9237/0.8953 for the relative edit and 0.6430/0.6330 for the energy-matched common edit. Relative versus clean local AUC was 0.8828/1.0000. Relative versus the **unscaled** common edit still gave 0.7266/0.8125. It was the **energy-matched** common edit that reversed the ordering, to 0.0508/0.0156. On the same selected edges, the learned local output was higher around the less extreme negative standardized deviations of the matched edit than on the relative edit. Past selection, quality and other historical attributes are fixed within a record. Only the two deviation attributes of these edge tokens change. This identifies a comparator error *and* a nonmonotonic readout on the measured examples. It does not identify a unique training-time cause. [Recomputed inputs and responses](old_lag8.csv) · [Original comparisons](../local_evidence/probe_summary.csv)

## A normal reference eligible for use

Work in source-standardized measurement coordinates. The historical representation and pretrained TimeRadar parameters remain frozen. For the prototype's explicit normal reference, split each strict past into the oldest half and two subsequent quarters. Within each segment discard its first eight response positions to keep all regressors inside it. On the oldest half apply the existing strength-minus-population-SD selection rule on raw time coordinates at lags 1, 4 and 8. This use of raw coordinates preserves the interpretation of a propagated change. The frozen parent still uses its own learned filter and full history for its native forward.

For each receiver, fit an intercept and own AR(1) on this half. Among admitted cross edges, select one driver/lag by the gain from regressing the own prediction residual on the driver residualized against the own regressor. A \(10^{-6}\) denominator stabilizer handles near-constant inputs. Freeze the regression and edge. Permit its cross term only if, in **each** separate later quarter, it improves squared prediction error over own AR and the centered covariance of its predicted correction with the own residual is positive. Fall back to own AR if qualification fails. Estimate a receiver's conditional RMS on the two later quarters with a .05 scale floor in quadrature. Selection never sees the current 100 points. A passing edge qualifies as a *statistical reference*. No source edge receives a causal or physical fault label.

On subsequent normal current blocks in the independent check, 53 of 156 TEP and 265 of 948 HAI receiver presentations qualified. Across qualified observations, future SSE reductions over the own-only reference were 16.88% and 17.01%. Individual future improvement held in 46/53 and 207/265 presentations. Windows and receivers here are repeated observations within source records. These checks justify restricted use of the relations for normal fitting. The only positive labels in this experiment belong to the instrumented simulator evaluation.

## One joint operation and one learned normal law

For each of the final 32 current times \(t\) and receiver \(c\), extract the ten **inverse-FRFT, absolute-valued, time-domain reconstructions** from the official decoder path under the shared history-conditioned weights. Check that their endpoint variance reproduces the parent score. Let \(m,v\) be their pointwise mean and sample variance. The input \(x\) retains its signed, source-standardized convention. Align the following measurements on the same \((t,c)\):
\[
 T=(\operatorname{asinh}[(x-m)/\sqrt{v+.05^2}],\ \log(1+v)),\qquad
 H=\operatorname{asinh}[(x-\widehat{x}_{\rm past})/\sigma_c].
\]
The temporal prediction takes fixed past-estimated coefficients and the legally observed lagged variables at time \(t\). No FRFT patch index is used as a time index. The current 100-point reconstruction becomes available at its window end.

Standardize each of the three coordinates using normal SOURCE FIT moments. Denote the standardized variables by \(T^*,H^*\). Fit exactly one two-coefficient conditional model by minimizing
\[
 \mathbb E_{\rm FIT}(H^*-\beta^\top T^*)^2+.05\|\beta\|^2 .
\]
The expectation weights the two source domains equally, then records, windows, times and channels equally within each group. The centered ridge normal equations give \(\beta=(0.531563,0.078163)\) and fitted residual variance \(s^2=0.654567\). The shared score is
\[
 S=\max_c\frac1{32}\sum_t \frac{(H^*_{tc}-\beta^\top T^*_{tc})^2}{s^2}.
\]
This conditional innovation can suppress a large relation residual if local reconstruction evidence normally accompanies it. It can also suppress a genuine anomaly. There is no parallel anomaly score added at deployment. Both inputs contain the observed \(x\), so some learned association can arise from their shared measurement.

The marginal TF control uses the two-coordinate regularized Mahalanobis energy divided by two. The temporal-only control uses \(H^{*2}\). Both use the identical time/receiver pooling. The prior 369-parameter head keeps its official endpoint score and its own 16-point relation measurement. Its difference from the prototype covers the entire readout contract. [Fitted moments and coefficients](normal_fit.json) · [Implementation](../../../src/hybrid_tsad/normal_agreement.py)

| Predecessor | Difference tested here |
|---|---|
| Independent prediction head | The past predictor supplies a reference. Deployment measures conditional innovation after observing the local reconstruction evidence. |
| Pearson relationship residual | A receiver's normal signed prediction error must gain predictive value on two disjoint past blocks. Its score depends on the aligned reconstruction mean and variance. |
| Held-out reconstruction | The original native complementary copies, current input and existing decoder are used as fitted. No new patch masking or reconstruction training is introduced. |
| Fixed fusion or the prior local head | The cross term comes from a fitted conditional normal law at a sensor/time coordinate, before pooling. A point can depart from either marginal and still be conditionally consistent. |

## Strictly paired controlled records

There are 24 new paired records per width (25 or 31) and generating lag (1, 4 or 8). Drivers are AR(1), followers use the exact lagged driver plus the same realized innovation of SD .04, and a separate final channel follows its own AR(1). Each record has 512 history and 100 current points. The prototype scoring path receives only those numerical arrays. The generator identity is used to construct edits and to audit localization.

* **Propagated versus extra-delay.** Add a signed length-16 squared-sine pulse \(p_t\) to one driver, starting 32 points before the end. Add \(p_{t-\ell}\) to its follower in the preserving case, and \(p_{t-\ell-4}\) in the delayed case. The rest of the process, including the original follower response and innovations, is shared. This models an additional delay of the *local response*. Both entire edit footprints lie inside the final 32 samples. There is no wraparound, clipping or energy loss. Preserving and delayed samples have equal driver energy and equal follower energy. The changes of oracle innovation are respectively zero and \(p_{t-\ell-4}-p_{t-\ell}\). Maximum observed preserving RMS was \(1.05\times10^{-16}\). Delayed RMS was 0.364711 across records.
* **Small level pulse.** Add a .10 lagged pulse only to the follower and compare with clean and with a propagated driver/follower pulse scaled by \(.10/\sqrt2\). This matches total energy, with a different distribution across variables. The violation has RMS 0.041926 over 32 samples. Its peak is 1.46–1.63 times the historical conditional RMS (median 1.55) and about 2.47 generating innovation SDs. Thus its small amplitude in input units does not establish below-noise sensitivity.
* **Self dependence.** In the separate AR channel, interpolate its lag-1 regressor toward lag 4 with the same time envelope, recursively using the same innovations and coefficient .78. The control keeps lag 1 and adds a smooth innovation pulse calibrated to equal *observed waveform* energy. Both recurrences are verified pointwise. This manipulation changes an actual self dependency. The archived alternating-pulse result retains its original scope.

All seven variants agree before the edit interval. Energy and oracle-residual identities are asserted per record. FIT used 40 windows. SELECT used 14 windows and the independent source check used 15. TEP used different SELECT runs for these two panels. HAI used separated halves of its normal SELECT file, with disjoint full footprints. The head has one analytical fit and no checkpoint or configuration contest. The archived backbone has its own prior source exposure. In source.csv, SELECT record IDs carry a 1000 offset; plan.json gives the original within-role indices and complete start coordinates. The new simulator seeds were written to disk before fitting, and the learned fit was sealed before synthetic evaluation. [Fixed plan](plan.json) · [Per-record checks](points.csv)

## What the prototype establishes

* **Additional response delay.** Joint and temporal-only AUC were both 1.0 in all six cells against both clean and propagated controls. The learned conditional score placed its largest contribution on the affected receiver in 144/144 delayed records. The temporal-only score is already at ceiling, leaving no evidence for additional TF benefit on this task.
* **Small follower-local change.** Joint AUC was 0.6771–0.7595 versus clean and 0.6788–0.7543 versus the equal-energy propagated control. Both marginals and the old head were near 0.5. In 76/144 weak records the edited receiver determined the deployed maximum (7/144 on clean). This is an observed transfer of local information into this score.
* **Alignment.** As a post-hoc fixed-weight intervention, apply the normal-panel cyclic channel reassignment to the sealed simulated records. This preserves the full collection of TF vectors at each time. On the weak task the six cellwise drops in AUC versus clean ranged from 0.1745 to 0.2552. Conditional prediction on held-out TEP had lower MSE than the marginal (0.785 versus 1.544). HAI had higher MSE than the marginal (0.634 versus 0.579), although correct alignment beat rolled alignment there (0.809). The reassignment checks sensor correspondence under this generator; it does not uniquely attribute the gain to pretrained fractional features.
* **Self-lag.** Joint AUC against the equal-energy input control ranged from 0.5009 to 0.5564. Temporal-only ranged from 0.5052 to 0.6241 (see full precision in the table). Self-dynamic selectivity remains weak.

The evidence supports the semantics of propagation and a limited joint effect on one constructed level change. It does not establish added value for delay beyond a strong conditional reference, broadly weak abnormalities in real records, target transfer, or mixed adaptation. The prior three-domain detector and its results retain their identities. [Four comparisons and alignment intervention](TABLES.md)

## Run and verify

In the pinned author environment, overlay the three normal_agreement modules on the previous [local-evidence runtime](../local_evidence/README.md). The first command creates a new output directory and refuses to overwrite it. Weights, source arrays and the official runtime remain author-side.

~~~sh
python -m hybrid_tsad.normal_agreement_experiment WORKSPACE
python -m hybrid_tsad.normal_agreement_experiment WORKSPACE --alignment
python scripts/summarize_normal_agreement.py docs/experiments/normal_agreement
~~~

The final command independently reproduces all AUCs by direct positive/reference comparisons. Only archived local statistics are recalculated for the old lag-8 audit. The post-hoc intervention re-extracted the pointwise TF observations, since the endpoint summaries cannot recover them. [Primary receipt](receipt.json) · [Alignment receipt](alignment_receipt.json) · [Incremental cost](cost.json)
