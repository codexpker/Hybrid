# Where does the peer response change the public ranking?

Three archived source seeds, all 30 target tasks and every endpoint on each archived public axis were evaluated. The receiver truth enters this diagnostic after prediction. For the same complete-model precision \(P\), own prediction \(b\), and peer increment \(\delta\), the energy change is
\[
 Q_{\rm full}-Q_b=-2(Y-b)^\top P\delta+\delta^\top P\delta .
\]
The two terms, normal and event ranks, upper-tail scores and top-set turnover are retained by seed and contiguous interval. System event labels describe times; they provide no verified fault attribution for a selected variable. Rank means use within-record percentiles on the stated panel. [Per-seed, device, period and event values](same_weight_effects.csv) · [Per-variable membership](receiver_membership.csv.gz)

| Public intervention | PSM | SWaT | SMD |
|---|---:|---:|---:|
| Own mean, archived precision and pooling, AP | .47431 | .73687 | .27734 |
| Replace the mean, hold the own top-set identities, AP | .4423 | .7339 | .2189 |
| Replace the mean and reselect the top set, AP | .42009 | .73611 | .24836 |
| Normal P99 score change, new minus own | −.0359 | +.0322 | −.6670 |
| Fraction of event top-set positions replaced | .390 | .026 | .446 |
| Mean event-point percentile-rank change | −.0247 | −.0002 | +.0136 |

Each AP row is calculated from its complete score sequence. The differences are conditional interventions; AP has no additive per-channel or per-event decomposition. SMD averages per-device results within each seed before averaging seeds. The tail change uses each model's original score units. These quantities do not estimate an alarm rate.

![Fixed-set and reselection interventions, event ranks and normal tails](detection_gap.png)

**PSM.** The peer term lowered mean energy by 7.19 on event points and 5.32 on normal points. The own top-set intervention already reduced AP, and reselection lowered AP further. The mean rank change when pooling all channels uniformly was +.0095 on event points versus −.0247 under the deployed top set. Uniform averaging is a diagnostic of competition; the official rule remains fixed. Excluding partially visible events, 32 of 70 complete event means lost rank. The event-equal median change was +.0170, despite negative time-weighted rank change. Long or high-ranked events matter differently to AP. Normal-time receiver MSE increased by .0323 even though it fell on the source diagnostics.

**SWaT.** The event and normal energy changes were +3.30 and +.46. Normal P99 rose by .0322 and event P99 by .0101. Only 2.6% of event top-set positions changed. System AP was almost unchanged, even though 22 of 35 complete events lost mean rank. Normal-time MSE increased by .0877. The evidence indicates a small upper-tail mismatch; it gives little support for preferentially explaining away SWaT anomalies as a whole.

**SMD.** Normal-time MSE improved in 22 of 28 devices and event-time MSE in 24. The median device MSE changes were −.363 and −22.1 respectively, including all variables. Large residuals make means highly sensitive to individual machines. Only two devices saw their normal P99 increase. The average event-point rank rose while AP fell: mean percentile weights every positive point equally, while AP measures precision at positive ranks. Reselection recovered some separation lost at the own top set. Of 322 complete events, 122 lost mean rank. Normal-source prediction gain transferred to many SMD devices without guaranteeing abnormal-versus-normal discrimination.

**Independent target-normal role.** On the archived normal SELECT diagnostic windows, the own-to-peer MSE is 1.32857→.85827 on PSM, .50516→.51681 on SWaT and 1.14395→.71132 on SMD (26/28 devices improve). The new source-bound mean yields .85911/.51681/.67196. This PSM comparison has the opposite sign from the system-labeled normal endpoints on public TEST. SELECT uses entirely normal footprints; a normal endpoint on TEST may follow an event within its 72-point input. Differences in operating regimes and sampling remain. No target-normal SELECT window was used to fit a Z parameter. [Diagnostic by task and seed](target_normal_prediction.csv)

**Support effects.** Reusing the sealed QUERY score trajectories, event ranking lowered the average rank of 31/48 complete PSM events relative to normal continuation. Normal continuation alone lowered rank for 23/48 relative to Z. In the eligible SMD group these counts were 43/84 and 53/84. Whole-event counts and AP weight different aspects of the sequence. All normal segments and boundary-clipped event rows remain in the archive, flagged by completeness. The old proof that support fitting can reduce normal NLL is unchanged.

Stratifying complete event intervals by their mean percentile **before each intervention** makes the support effect more specific. In PSM, normal continuation raised mean event rank by .03081 in the lower three quartiles and lowered it by .00710 in the upper quartile. Event ranking subsequently changed these groups by +.00802 and −.02246. In SMD10, normal continuation lowered both groups (−.00487/−.00406); event supervision helped the lower group (+.01214) and had little mean effect on previously high-ranked events (−.00186). These are descriptive event–seed observations, not independent events across seeds. [All support trajectories and pre-intervention ranks](support_rank_context.csv)

**Coverage of the source split.** Within each TEP FIT half there are 3,580 complete eligible starts. HAI has 347,258 early and 347,260 late starts. Only the early half supplied direct gradients to the parent experts. On the diagnostic draw the parent reduced HAI own MSE from .6008 to .5395 early and .6558 to .5709 late. TEP changes were .8871 to .6324 and .8860 to .6226. The later half differs numerically and also supplied routing supervision. It is not an independent external validation set. These checks show that the relationship can transfer across halves and that direct source training did not exhaust the available normal coverage. We retain the parent and fit the new normal reference from both halves. [Complete footprint counts and normal predictions](source_coverage.csv)

**Consequence for design.** PSM and many SMD devices provide a reason to test how much of an unusual receiver trajectory peer inputs are permitted to explain. SWaT provides a counterexample to a single universal explanation. A loss in the held-fixed top-set counterfactual rules out blaming only the reselection step. These comparisons alone cannot establish that an individual event's forecast was physically inappropriate, identify an exact response radius, or demonstrate a need for a larger value network. Only normal sources determine the new radius and dispersion. [One fixed revision](NEXT_METHOD.md)
