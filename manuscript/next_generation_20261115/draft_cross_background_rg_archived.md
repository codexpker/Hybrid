# Learning multivariate time-frequency deviations from source proxy references

This is the active method-paper research draft, not a submission-ready claim. The fixed development package completed on 4 December 2026. Its direct discriminative candidate has lower public detection performance than the retained working parent. The original scientific problem and three experimental groups remain; neither this candidate nor completed tables establish the intended contribution.

## Problem and motivation

Weak departures and changes in multivariate response timing may be difficult to recognize from raw amplitudes alone. Shared temporal representations can encode ordinary dynamics, while cross-variable information can reveal whether a response occurs in the expected context. However, improved normal prediction does not automatically improve anomaly ranking. A detector also needs a learning objective aligned with the actual deployed score.

The preceding source-discrimination experiment applied a same-background proxy ordering objective to a normal joint likelihood. Its strongest-dose source endpoint retained some controlled delay response, without general public AP improvement. We therefore test a different learning object: a shared representation directly separates true normal source observations from a declared proxy-disruption population. We do not interpret a relationship-preserving edit as globally normal, and we do not equate any proxy with the complete real-anomaly class.

Unlabeled target windows can also supply temporal correspondence without being assigned normal labels. We study whether learning actual history/future associations in the same representation adds detection value beyond merely continuing source training. This is evaluated by an independently initialized source-only continuation, not solely by comparing U against its own Z.

## Related mechanisms and provenance

TimeRadar motivates adaptive fractional coordinates; the implementation is an independent native multivariate encoder, with compatible project history-encoding weights inherited from the working parent. It does not combine official TimeRadar, TimesFM and complete LEFT. Historical results and external baselines retain their own architecture, training rights and score identities.

CAROTS uses learned causal structure to construct augmentations for contrastive detection. DACAD combines source supervision, target contrastive learning and domain adaptation under different source-label and augmentation assumptions. Our source has normal records plus explicit proxies, and the target task uses actual H/Y pairings rather than injected target anomalies. Symmetric InfoNCE is an existing learning objective, not a novelty claim. The verified mechanisms and primary-source references are in the [targeted comparison](../../docs/experiments/source_discrimination/cross_background/RELATED.md).

## Model

Let (Hinmathbb R^{64	imes C}) be strictly past observations and (Yinmathbb R^{8	imes C}) the subsequently arrived block. All outputs are released at the end of Y. Parameters are shared across channels, channel counts and datasets.

History means and scales are retained explicitly. A multiscale history encoder computes variable context (h_c) and a window-shared fractional order (a(H)). For physical lags (ellin{0,4,8,16}), sender blocks are aligned in the original time axis before transformation. Their real and imaginary fractional features use the same history-conditioned coordinate within a window. Fractional coordinates are features of a discriminative model; we do not assert a transformed density or omit a purported density Jacobian.

A receiver query combines its current token with its history context and attends to sender/lag tokens. Its trivial self/lag-zero key is excluded, and a learned null remains available. The shared fusion is
[
f_c=F_	heta([h_c,t_{c0},r_c,t_{c0}-r_c,t_{c0}odot r_c]),quad

ho_c=operatorname{softmax}_c(w_
ho^	op f_c/sqrt{24}).
]
The only deployed score is
[
s_	heta(H,Y)=w_s^	opsum_c
ho_cf_c+b_s.
]
There is no old NLL, V, precision statistic or posthoc score mixture at its input or output. This model is not a conditional receiver predictor: the completed Y may enter the detection representation. Its separate temporal task obeys stricter H-only and Y-only encoding.

The model has 12,724 trainable parameters. Source classification updates the actual history encoder, fractional order, variable attention, fusion, pooling and score head. The [complete definition and gradient paths](../../docs/experiments/source_discrimination/cross_background/METHOD.md) match the [architecture](../../docs/experiments/source_discrimination/cross_background/architecture.svg).

## Source learning and matched proxy arrangements

R uses the existing history-qualified propagation-disrupting edit. G uses the exact same qualified normal bases and changed-entry support, with independently sampled amplitudes rescaled to the same total perturbation energy. Support, total energy and exposure are matched; temporal waveform and energy allocation are not. G support is itself teacher-informed. Thus this comparison tests complete proxy arrangements, not a pure isolated effect of relational semantics.

Both arms minimize
[
L_{
m source}=	frac12sum_{Din{mathrm{TEP},mathrm{HAI}}}
[mathbb E_Doperatorname{softplus}(s(X_N))
+mathbb E_Doperatorname{softplus}(-s(X_{
m proxy}))].
]
Only true normal source bases form the negative class. Preserve receives no training loss. No auxiliary pair-ranking term is used in this fixed first experiment. The reference population is the teacher-qualified source subset, not all normal target states. The ideal unrestricted balanced classifier concerns the sampled proxy/normal density ratio; the finite model does not supply a calibrated real-anomaly probability.

Both fits start identically, use the same 960-step raw-window plan and optimizer, and select the earliest minimum balanced SOURCE SELECT classification loss. R selects step880, G step960. No target or mechanism metric selects an endpoint.

## Target use and source continuation

Z freezes the selected source model. U independently starts from Z and minimizes (L_{
m source}+L_{
m time}) for 2,000 updates. The target term is symmetric InfoNCE with temperature0.2 and unit coefficient. Its positive is an actual H/Y pair. Other legal windows are negatives only when their complete72-point footprints do not overlap and their raw windows are not identical. Temporal correspondence is not a normality label, and valid positives may contain anomalies.

The H embedding uses only H; the Y embedding uses only Y with its own normalization/order computation. Their projection maps also enter the detection score. All trainable parameters remain open, and source classification continues under the same replay plan.

One shared S per source model starts separately from Z, follows the same source exposure, optimizer and 2,000 updates, and removes only the target task. It is source continuation, not target U. No F, SMD U, additional seed or coordinate ablation is part of this version; old endpoints are not renamed as new results.

## Experiments and evidence

The program retains three groups: public complete-method comparison; same-version Z/U/F and training-rights comparisons; necessary ablations and mechanisms. This fixed development round covers public Z on PSM, SWaT and all28 SMD machines, and Z/U/S on PSM/SWaT QUERY. All targets and old mechanism banks have prior development exposure. Results are one training seed; SMD device dispersion is not seed uncertainty.

Public R AP is0.265346 on PSM,0.109542 on SWaT and0.042296 on SMD. G obtains0.269910,0.184437 and0.056166. The retained working parent obtains0.438602,0.694799 and0.271411. External strong baselines retain their distinct training/preprocessing permissions and availability times. New public Z does not show useful competitive detection. [Public four-metric table](../../docs/experiments/source_discrimination/cross_background/table1_public.md)

On PSM QUERY, R-U AP0.273290 exceeds its own Z0.253960 and S0.257803; all four paired metrics improve. On SWaT, R-U AP0.139924 exceeds Z0.126501 but remains below S0.142154 in all four metrics. G-U falls below its own Z and S in both domains. Target data therefore have a limited positive in the PSM R arrangement, without cross-domain consistency or adequate absolute detection. [Same-axis results and differences](../../docs/experiments/source_discrimination/cross_background/table2_query.md)

Selected R source classification AUC is0.602661/0.738770 for TEP/HAI. Same-base clean/proxy wins are substantially higher, while disrupt/preserve median differences are nearly zero. Source proxy classification does not establish sensitivity to actual propagation violations. On the original controlled bank, R delay AUC is0.581832 locally and0.529514 at system level; original eight-point0.35-sigma weak change is0.499747 system AUC. Sustained violation remains near random. The new draws retain these limitations. [Mechanisms and matched evidence](../../docs/experiments/source_discrimination/cross_background/TABLES.md)

## Interpretation and boundaries

The experiment establishes a runnable direct discriminative learning path and demonstrates that temporal correspondence can change the real detection score. It does not establish that cross-background proxy classification is intrinsically better than likelihood learning: architecture, representation and score changed together, and no loss-only attribution is available. R/G does not establish independent FRFT benefit or general relationship-semantic superiority.

The remaining gap is scientific, rather than the absence of a classifier or gradient path. The declared proxy task is learned only partly across backgrounds, fails to distinguish preserve reliably, and has not transferred into competitive public ranking or the intended weak/lag mechanism. PSM's local target-data gain does not repair this absolute gap. Working parent and receiver_response_gap remain protected references. No further coefficient, structure, score fusion or full F matrix is automatically launched.

The research objective remains a multivariate anomaly-detection method. This draft records the current design and its evidence without declaring the method complete or changing the paper into an evaluation-framework paper. The [full results](../../docs/experiments/source_discrimination/cross_background/RESULTS.md), [reproduction boundaries](../../docs/experiments/source_discrimination/cross_background/REPRODUCTION.md) and unique active schedule provide the supporting material.
