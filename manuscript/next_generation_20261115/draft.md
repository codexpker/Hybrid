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

## Scope of the result

The controlled experiment establishes a working complete differentiable normal-density learner and an honest test of one history-supported proxy and its retention. It does not establish a useful additional source discrimination capability, a source-task replay advantage over ordinary learning, or the weak-change and delay goals of the full method.

We therefore do not expand this configuration into further seeds, event F or independent representation-coordinate matrices. Their claims remain pending. F eligibility stays at the original ten SMD machines and the two other tasks, and no old F score is relabeled as a result of this version. The independent contributions of FRFT, representation training and source initialization need their actual matched controls before being claimed. The research remains a method-paper program, with the protected working parent and all prior evidence retained.

All real targets and archived mechanism banks have development exposure. No unseen-domain confirmation is asserted. Raw data and weights remain under their original access conditions. Tables rebuild from full-precision sealed CSV, while weight-based scoring and complete training require the author-held inputs, source pools and plans. [Results and evidence limits](../../docs/experiments/source_discrimination/RESULTS.md) · [Reproduction](../../docs/experiments/source_discrimination/REPRODUCTION.md)
