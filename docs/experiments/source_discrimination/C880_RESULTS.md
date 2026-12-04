# C880: real detection, mixed target learning and source-only continuation

## Does the source signal become real detection value?

Not a general AP gain. C880 public AP is 0.383939/0.681337/0.267321 on PSM/SWaT/SMD. The exact seed2025 working parent gives 0.438602/0.694799/0.271411, and matched normal-source A880 gives 0.436176/0.689437/0.274477. C is lower than both on all three public AP means. SWaT has positive VUS tradeoffs: C VUS-PR/VUS-ROC are 0.560556/0.714627 versus parent0.544760/0.703331. This does not establish an overall source-detection advantage or erase the AP losses.

The effect of C source initialization also does not survive as an ordinary-U advantage over A ordinary. Its AP differences are −0.000741/−0.000282/−0.002088, with all four metrics lower in those three comparisons. These are single-seed descriptive differences, not equivalence tests.

Strong methods remain in the absolute public table, with training permissions separated. For example, official pretrained TimeRadar AP is0.494071/0.734178/0.445019 with its own pretrained model and target preprocessing. LEFT AP is0.577412/0.543882/0.499277 under target-normal training, and the simple normal-statistics reference reaches0.744804 on SWaT. Those different permissions are disclosed; they do not remove the absolute competitiveness gap. Missing legacy CATCH/PCA coverage remains NA with zero effective entities; the full CSV retains the originally requested scope separately. [Compact public table](c880_public_table.md) · [Full four metrics and permissions](c880_public_comparison.md) · [Permission key](c880_method_permissions.md)

## Does the target term add something beyond further source learning?

| QUERY AP, same seed and axes | PSM | SWaT | SMD, all28 |
|---|---:|---:|---:|
| C Z | 0.374193 | 0.751408 | 0.304859 |
| C ordinary U | 0.461671 | 0.754977 | 0.303713 |
| C retained U | 0.454800 | 0.759171 | 0.284154 |
| Shared source-only S | 0.371497 | 0.764930 | 0.267577 |
| Matched A ordinary U | 0.462412 | 0.755259 | 0.305801 |
| Working-parent Z, seed2025 | 0.439454 | 0.762949 | 0.312298 |

PSM: the target term contributes. Retained U exceeds S by0.083303 AP and its own Z by0.080607. Ordinary U gives a larger AP/VUS-PR gain. Relative to ordinary, retained U changes AP/ROC-AUC/VUS-PR/VUS-ROC by −0.006871/+0.001714/−0.006513/+0.004695. It is a ranking tradeoff, not a uniform metric improvement.

SWaT: retained U exceeds ordinary on all four metrics, with AP+0.004193. But S is higher than retained U on all four metrics: retained−S AP is−0.005759 and VUS-PR−0.023788. Its AP gain over own Z therefore cannot principally be credited to mixed target observations. Moreover, retained U's secondary metrics are all below its own Z: ROC-AUC−0.000763, VUS-PR−0.021902, VUS-ROC−0.024759, despite AP+0.007763.

SMD: retained U exceeds S by0.016577 AP, but is0.020705 below its own Z and0.019559 below ordinary U. The target term mitigates source-only continuation damage under this arrangement; it does not yield a net AP gain over Z. ROC-AUC and VUS-ROC improve over Z, while VUS-PR declines. Relative to ordinary U, retained U is lower on all four metrics.

S is a fresh-optimizer continuation under U's source bank/plan and200-step warmup, not an extension of dose_fit's optimizer/4096-window normal sampling. Retained-minus-S isolates adding the target likelihood to that common source arrangement, including its optimization interaction. It is not an additive decomposition of AP or proof of normal-specific target learning. [Absolute QUERY four-metric table](c880_query_absolute.md) · [All paired effects](c880_paired.md)

![Same-axis absolute AP and the source-only control](c880_query.png)

## Is the SMD result broad or concentrated?

All28 devices are retained. Retained−ordinary AP has nine wins and19 losses, mean−0.019559 and median−0.012451. Its three largest positive device gains account for74.1% of all positive gains; those few gains do not override the negative macro and median.

Retained−Z has11 wins and17 losses, median−0.007857. In contrast, retained−S has22 wins and six losses, median+0.007642. This last mitigation is not confined to a single device, but the same model remains worse than Z on the macro AP. S−Z has only five wins and23 losses. Ordinary−Z has16 wins and12 losses and median+0.001572, but macro AP−0.001146, including a large negative machine-3-1 effect. No device is dropped or replaced.

The full CSV includes every paired AP, ROC-AUC, VUS-PR and VUS-ROC, and concentration is computed from device differences, not by adding event-level AP components. Device SD is descriptive entity dispersion, not sample training-seed SD. [All-device table](c880_paired_entity.csv) · [Distribution and concentration](c880_smd_spread.md)

![All28 same-seed device effects](c880_smd_pairs.png)

## What is retained, and what does it cost?

The source task has an actual effect on source evidence. On TEP SELECT, median paired differences after retained U are approximately0.000395–0.000427 versus ordinary0.000074–0.000078; paired wins are approximately0.762–0.779 versus0.639–0.664. HAI changes are smaller and depend on the adapted task. Source normal likelihood and tails generally cost more under retention. S normal SELECT NLL is1.575097/0.267585 versus C Z1.274644/−0.159498, and S P99 is3.001166/4.207364 versus C Z1.624883/0.567801. S is not source-risk reselected, and it does not become a replacement Z.

Normal source comparisons keep both domains separate. Mean physical innovation variance and geometric precision are different mixture/directional summaries and are not reciprocals. In the SMD summary, averages over different adapted models can be driven by heterogeneous endpoints; every endpoint remains available. These summaries are not calibrated false-positive rates. [Source cost and retained-pair evidence](c880_source_cost.md) · [Full source endpoint data](c880/source_validation.csv)

The original-bank system delay AUC is0.664695 at C Z. Ordinary U reduces it to0.537869/0.526693/0.531067 for PSM/SWaT/SMD-adapted models. Retained U gives0.638021/0.631149/0.633166: about0.10 above ordinary, but still below own Z and close to S0.637876. Generated-receiver conditional delay AUC also benefits relative to ordinary, but known-receiver and deployed unknown-receiver results remain separate.

The unchanged8-point0.35-sigma weak task remains near chance: system AUC approximately0.501–0.505. Persistent-violation/legal-platform AUC after retained U is0.602322/0.624891/0.639858 versus C Z0.838650. Legal-platform/clean system AUC remains high, approximately0.917–0.993 across these endpoints. This remains a normal-counterexample limitation; AUC is not an operating-point false-positive rate. All three already-exposed draws and each lag/noise stratum are kept. [Mechanism summary](c880_mechanism_summary.md) · [Every stratum](c880_mechanism_strata.md) · [Physical/local diagnostics](c880/mechanism_physical.csv)

![Delay retention versus ordinary U, own Z and shared S](c880_mechanism.png)

## Is retention merely too weak in U?

No such explanation is supported by the measured states. In the predeclared actual retained-U states, removing the current source-pair term while holding model and Adam moments fixed changes the parameter update by approximately0.64–1.20 times the ordinary-shadow update norm. At attempt1001, weighted pair/base gradient ratios are23.12–41.92 for the three recorded tasks, while actual update-difference ratios are0.638–0.775. Scalar loss, gradient ratio and actual Adam displacement are not interchangeable.

All six recorded aggregate gradient cosines are negative, but these few diagnostic states do not establish that every normal sample or task is suppressed. The shadows inherit the retained trajectory's moments; removing one current term is not the full ordinary-U trajectory. The actual full-budget ordinary endpoints provide that comparison. Lambda is not retuned after observing any of these effects. [Actual optimizer interventions](c880_optimizer_effect.md) · [After-step source functional effects](c880/optimizer_functional_effects.csv)

## What changed in sealed normal and event scores?

Labels are opened only after each complete score bank is sealed. Report endpoint-normal, all-current8-normal and complete72-footprint-normal groups separately, plus every overlapping event. System event labels are not variable-fault ground truth.

For PSM, complete-footprint-normal QUERY P99 changes from C Z1.919951 to ordinary0.584864, retained0.846316 and S3.074366. Mean event rank rises from0.600632 to ordinary0.623940 and retained0.625195, yet retained AP is lower than ordinary. The high-rank precision region and ROC/mean rank need not agree. Means or P99 alone do not explain AP additively.

For SWaT, the corresponding normal P99 is1.978152/1.267179/2.284643/3.216562 for Z/ordinary/retained/S. Both normal and event score levels change substantially; S's higher AP is a ranking observation, not an inference that its normal risk is better. No threshold or variable weight is fitted from these diagnostics. [All distribution groups](c880/distributions.csv) · [Complete event/rank records](c880/events.csv)

## Overall decision

C880's source paired-order and controlled delay-retention signal does not establish public AP gains over the exact working parent or matched normal learning. The target likelihood provides useful PSM recovery and mitigates source-only damage on SMD, but there is no uniform net retained-U gain. SWaT shows why source-only continuation must be separated from target-data credit. Retention preserves some delay capability while making real AP worse on PSM/SMD; ordinary replay remains the stronger real-AP control there.

Keep the working4c model and receiver_response_gap's own prior evidence. Do not replace them with this version or generalize this result into a rejection of all relationship detection. Effective-dose generic supervision, trained representation-coordinate contributions, additional seeds and same-version F remain untested. Old low-dose retain/G and old F do not fill those gaps. The paper remains a methods research program, with this fixed experiment's positive and negative evidence intact.

The declared round ends here. No new source checkpoint, lambda adjustment, precision module, propagation template or U/F matrix is triggered. [Method](C880_METHOD.md) · [Frozen protocol](C880_PROTOCOL.md) · [Reproduction and cost](C880_REPRODUCTION.md)
