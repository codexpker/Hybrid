# Learning propagation-sensitive joint normal scores for multivariate anomaly detection

## Research question

Weak multivariate departures and disrupted response timing can be hard to distinguish in the original observations. A detector needs representations of normal temporal behavior and inter-variable responses, together with a score whose learning encourages useful abnormality discrimination. We study the same normal joint density under source-only use and mixed target adaptation. This round tests whether history-supported source proxy discrimination adds a capability that ordinary normal learning lacks, and whether continuing that task during target learning preserves useful detection. The method-paper objective and the three experimental groups remain the research framework.

## Model and provenance

The backbone is the project's native multivariate fractional model. TimeRadar motivates adaptive fractional coordinates, while historical and multiscale context and source replay draw on the earlier research assets. This implementation does not invoke official TimeRadar, TimesFM or complete LEFT as three combined models. It reuses their compatible comparison assets with their original identities.

The existing protected receiver encodes multiscale centered history, retains peer level information, reads receiver-conditioned relations and defines a strictly delayed structural prediction. Fractional order, patch encoding, attention, normal reference, receiver relation, response, decoder, precision and mixture parameters now participate in actual differentiation. There is one shared source model per arm and seed across variable counts. This development run uses seed 2025 and the normal TEP and HAI sources.

## Normal density and fixed deployment score

For history H and the subsequent eight-point multivariate block Y, the inherited structural innovation is rθ=Aθ(H)Y−mθ(H). Positive physical delay makes A triangular with unit determinant. The mixture is
\[
p_\theta(Y\mid H)=\sum_k\pi_{\theta k}(H)
\mathcal N\!\left(r_\theta;0,
\operatorname{blockdiag}_c P_{\theta kc}(H)^{-1}\right).
\]
The deployed score is the original Sθ=−log pθ/(8C), with complete precision determinants and exact shared-mode logsumexp. All blocks are scored when the current eight observations have arrived. Current receiver truth does not determine its normal prediction, precision or history selection. There is no added classification head, direction readout or score fusion.

The implementation bypasses the previous no-gradient feature-cache wrapper on the live path and registers the real networks in the optimizer. Raw inputs are cached, with all learned features and precision recomputed on every update. A zero-response norm required a defined subgradient to make backward finite. This repair preserves the parent forward within numerical tolerance, verified on normal sources and sampled points from every target's public and QUERY panels. [Complete mathematics and implementation scope](../../docs/experiments/source_discrimination/METHOD.md)

## A normal-source relationship task

A frozen copy of the working parent proposes a lag 4 sender/receiver relation. Its complete predictive increment must improve uncentered risk on three earlier complete forecasts, with real separated input footprints. This validates a conditional model reference; it does not identify physical causality from observational data.

Keep the scoring history fixed. Introduce a two-point driver edit and propagate all permitted responses through the teacher's triangular structural map. Move only the selected response to obtain the broken pair. Driver, amplitude, energy, support length and boundary handling match. The preserving perturbation leaves the selected structural residual unchanged. The driver event can itself be abnormal, so this view is called a relation-preserving proxy. Real source observations alone anchor normal likelihood.

A generic amplitude-edit task under the same network, normal windows and optimizer controls for ordinary auxiliary supervision. Source training and evaluation of mechanisms use different records and random streams. A reversed-phase source countercheck tests an absolute-position shortcut after configuration lock. [Proxy construction and checks](../../docs/experiments/source_discrimination/PROTOCOL.md)

## Source and mixed learning

A minimizes genuine normal source NLL. B adds 0.1 times
\[
L_{\rm pair}=a\,\mathbb E\operatorname{softplus}
\left(1+\frac{S_\theta(X_p)-S_\theta(X_d)}{a}\right),
\]
where a is fixed from initial normal-source scores. G replaces relationship pairs with generic editing. Initialize all three from the exact working parent and match normal batches, trainable parameters,960 update attempts and source selection rights. Added proxy presentations and cost are recorded.

Z is each selected source model. Ordinary U minimizes mixed-target likelihood plus normal-source replay. Retained-task U adds the same source pair objective and shares all parameter permissions and 2000 target/source exposures. The likelihood can absorb anomalous observations. Source-task replay is a tested regularizer, with no assumed contamination-identification guarantee. The four A/B source-objective × ordinary/retained cases and both generic controls run completely without a Z promotion gate. All target checkpoints are final endpoints. [Training, source selection and permissions](../../docs/experiments/source_discrimination/PROTOCOL.md)

## Public detection

Public AP is .436176/.689437/.274477 for A on PSM/SWaT/SMD, .436233/.689424/.274449 for B, and .436193/.689418/.274503 for G. The source-pair-specific differences are tiny. The correct parent-seed reference is .438602/.694799/.271411, so normal continuation has a small SMD gain and costs AP on the other domains. External methods retain distinct normal-training and preprocessing permissions. No stronger target-normal method is treated as a strictly matched Z baseline. [Public four-metric table](../../docs/experiments/source_discrimination/public_comparison.md)

## Mixed adaptation

Ordinary U changes A's QUERY AP from .441627 to .462412 on PSM, .758699 to .755259 on SWaT, and .304912 to .305801 over all 28 SMD devices. Relative to its own ordinary U, B's retained-task AP changes by −.000049/+.000040/+.000037. B retained versus G retained changes by −.000034/+.000034/−.000002. The source-objective × retention interactions are close to zero. These descriptive small effects do not establish equivalence or a stable advantage.

SMD has 14 wins and 14 losses for B retained versus ordinary, with median difference −.0000014. B retained versus generic retained wins on eight and loses on 20. All devices and all four measures remain in the tables. This is one source training seed; device dispersion does not estimate training-seed uncertainty. [QUERY absolute results](../../docs/experiments/source_discrimination/table2_query.md) · [Paired contrasts](../../docs/experiments/source_discrimination/paired.md) · [All-device effects](../../docs/experiments/source_discrimination/smd_spread.md)

## Mechanism and interpretation

Normal-only source learning already increases proxy paired score differences. B adds only about .00011/.00013 on TEP/HAI, with unchanged paired win rates. The source unpaired system ranking remains near chance and generic supervision is comparable. In the original delay bank, the working parent seed has system AUC .667553. Source A/B/G descend to .51246/.51262/.51244. Thus this experiment has not established a source discrimination gain that is subsequently lost only during U. Extra source supervision does not repair the source-stage loss of that controlled ability.

The original eight-point 0.35σ weak task remains near chance. Normal platform and persistent violation checks retain all channels and original intensity. Every historical controlled draw has development exposure. Its reuse under changed weights requires new forwards, which are performed here. The earlier fresh label denotes a prior archived draw under the same simulator assumptions. [Mechanism table and strata](../../docs/experiments/source_discrimination/table3_mechanism.md) · [Matched parent reference](../../docs/experiments/source_discrimination/parent_mechanism_summary.md)

![Absolute source detection and every-device retention effect](../../docs/experiments/source_discrimination/learning_effects.png)

## Source-learning effectiveness supplement

The weak-dose result does not establish that the fixed relationship task is unlearnable. A subsequent source-only intervention freezes one dose from balanced initial source FIT gradients: lambda=59.6917. Pure-pair P and joint normal-plus-pair C retain the same network, score and 960-step plan. In actual saved C optimizer states, the median parameter-update difference from normal-only is 0.176% under the old .1 dose and 53.05% under the calibrated dose. Historical Adam states were unavailable; these are matched counterfactuals on newly saved states.

At fixed step880, C improves source SELECT pair win rates to .7787/.7891 on TEP/HAI, with positive median differences, while cross-background AUC remains only .5310/.5141. Its original-bank system delay AUC is .6647 versus parent .6676 and normal-only .5125. Thus stronger source discrimination largely prevents the additional normal-training loss of this ability, without establishing a general gain over the working parent. Lag/noise tradeoffs remain, and the eight-point .35-sigma weak task stays near chance.

This effect costs normal modeling. C SELECT NLL is 1.2746/-.1595 versus initial 1.2158/-.3261; both normal MSE and score tails worsen. C880 passes the original balanced risk rule only narrowly, while HAI alone exceeds the corresponding individual allowance. P pays a much larger risk cost. The selected C880 is sealed as a source-only experimental continuation point, with no new target Z/U/F claim. The old generic-edit control has neither matched effective dose nor exactly equal qualified exposure, so this supplement cannot prove that relationship semantics outperform generic supervision at equal strength. [Full fixed-step and source-risk evidence](../../docs/experiments/source_discrimination/DOSE_RESULTS.md)

## Fixed C880: real detection and the target-data control

Fix the source-selected C880 and its dose, then independently train ordinary U, source-task-retained U and one shared source-only continuation S. The two U objectives are target likelihood plus balanced normal source replay, with or without the effective-dose source pair objective. S removes only the target term under exactly the same source-side schedule and fresh-optimizer policy. No target score chooses the source point or any continuation endpoint.

C public AP is .383939/.681337/.267321 on PSM/SWaT/SMD, below both the exact seed2025 working parent and matched normal-source A. SWaT has positive VUS tradeoffs, but the controlled source-mechanism signal does not establish an overall real detection advantage. Strong baselines and their distinct preprocessing/training permissions remain in the absolute table.

On QUERY, ordinary/retained U/S AP is .461671/.454800/.371497 for PSM, .754977/.759171/.764930 for SWaT, and .303713/.284154/.267577 over all SMD devices. C Z is .374193/.751408/.304859. PSM benefits from target learning beyond source-only continuation, but ordinary U has higher AP than retained U. SWaT retained U beats ordinary U on four metrics, while S beats retained U on all four; this AP increase cannot principally be credited to target data. SMD retained U improves on S on22 devices but remains below own Z and ordinary U in macro AP. Secondary metrics and every device difference remain explicit.

Retained U preserves more controlled delay capability than ordinary U: original-bank system AUC is about .631–.638 versus .527–.538, but remains below C Z .664695. Weak8-point .35-sigma discrimination remains near chance, and platform counterexamples persist. Source normal risk and tails cost more under retention; the common source-only model is measured once and is never relabeled Z. Actual saved-state interventions show a substantial source-task optimizer effect, so a tiny auxiliary update no longer explains away these particular outcomes.

The study is one development seed on repeatedly used targets and controlled draws. It does not establish universal mixed-learning benefits, effective-dose relationship superiority to generic editing, an independent FRFT contribution, or same-version few-event transfer. The original model and all archived positive and negative evidence remain available. [Four-metric results and device distribution](../../docs/experiments/source_discrimination/C880_RESULTS.md) · [Precise objectives and permissions](../../docs/experiments/source_discrimination/C880_METHOD.md)

## Scope of the result

The original weak-dose controlled experiment establishes a working complete differentiable normal-density learner and an honest test of one history-supported proxy and its retention. It does not establish a useful additional source discrimination capability, a source-task replay advantage over ordinary learning, or the weak-change and delay goals of the full method.

For the original weak-dose configuration, we do not expand into further seeds, event F or independent representation-coordinate matrices. That source-only supplement ended without target training; the separately authorized fixed C880 continuation is reported above. Their claims remain pending. F eligibility stays at the original ten SMD machines and the two other tasks, and no old F score is relabeled as a result of this version. The independent contributions of FRFT, representation training and source initialization need their actual matched controls before being claimed. The research remains a method-paper program, with the protected working parent and all prior evidence retained.

All real targets and archived mechanism banks have development exposure. No unseen-domain confirmation is asserted. Raw data and weights remain under their original access conditions. Tables rebuild from full-precision sealed CSV, while weight-based scoring and complete training require the author-held inputs, source pools and plans. [Results and evidence limits](../../docs/experiments/source_discrimination/RESULTS.md) · [Reproduction](../../docs/experiments/source_discrimination/REPRODUCTION.md)
