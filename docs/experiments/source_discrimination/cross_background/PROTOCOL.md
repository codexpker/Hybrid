# Fixed cross-background detector and temporal-pair development

This is one new detection object within the existing method-paper program. The old working parent4c, normal NLL, A/B/G, C880, all U/S, F and controlled evidence retain their identities. C880 is ended as an unproven general detector; it is not the new initialization. All real targets and old mechanism draws have historical development exposure. No source dose grid, new seed, SMD U/F or coordinate study is run.

## Unique architecture and source semantics

H is the strict64 observations before the current8-point Y, all released at the completed window end. Copy only compatible history encoder buffers/parameters (basis, modes, order, token, coordinates, qkv, own) from the exact4c source encoder. Remove the unused density decoder. There is no conditional forecast or precision module in the new detector, and no NLL/V input or score fusion.

A shared fractional history encoder outputs variable contexts. Current and lag-aligned8-point sender tokens use the SAME history-conditioned fractional coordinate within each window. Physical lags0/4/8/16 are applied on raw H/Y times BEFORE transformation. Receiver attention excludes its trivial self/lag0 token and includes a learned null. Shared fusion produces variable features, attention pooling and one linear logit. No variable-ID or dataset-specific table is used. Details are fixed in METHOD.md.

Source R uses real normal windows and the existing frozen-teacher, history-qualified relationship-disrupting views. Source G uses the SAME qualified indices, true normal bases and changed-entry support. On that support, draw independent Gaussian amplitudes once, then rescale to exactly the R disruption's per-window L2 energy. This matches total energy, changed entry count, affected channels, support positions, boundaries and effective exposure. Per-entry/per-variable energy, temporal waveform and relational alignment differ. G's support itself is relation-informed through the common R mask; no pure relationship-semantic attribution is claimed.

For both arms, minimize
L_source=.5 sum_{D in TEP,HAI}[mean softplus(s(clean_D))+mean softplus(-s(proxy_D))].
No L_rel is included in this first fixed experiment. Preserve views receive NO normal label and no training loss. They remain diagnostics. The classifier distinguishes the sampled proxy category from true source normal, not all real anomalies. A population unrestricted classifier's ideal logit ratio is only proxy-versus-normal; finite modeling and later multitask adaptation give no true anomaly-posterior guarantee.

## Source fit and selection

Seed2025. Source960 attempts,32 qualified bases per update,16 each domain. Every base contributes one true normal and one proxy; R/G share every index, initialization, permission and count, with no abstention after selecting qualified indices. Fresh AdamW1e-4, weight decay1e-4,80-step warmup, clip1. The scale is the raw new logit, not old a/lambda or an NLL guard. Every80 steps, choose the earliest minimum balanced SOURCE SELECT classification loss, including initial fallback. No target or mechanism score selects a source checkpoint. Record all source normal/proxy loss and cross-background AUC, normal tails and preserve/disrupt score differences separately.

## Target temporal task and S

For actual legal U-FIT windows, z_H reads H ONLY. z_Y reads Y ONLY using its own local level/scale/order computation and shared encoder parameters, not H-conditioned normalization. The H/Y projection parameters also enter the detector. Symmetric InfoNCE uses cosine similarity, fixed temperature.2, true H_i/Y_i as positives, and other windows as negatives only when their complete72-point footprints are disjoint and endpoints are distinct. Row pairs without any valid negative contribute zero and their incidence is recorded.

Temporal correspondence is not normality, and an anomaly can be a valid temporal positive. No injected target negative, target anomaly label, event identity or pollution rate is used. Repeated or adjacent windows are not certified normal. Shared representation gradients are real, with all trainable parameters open.

For each R/G source Z, independently execute PSM U and SWaT U:
L_U=L_source+L_time, unit coefficients fixed now. This matches two averaged cross-entropy objectives; it does NOT claim gradient balance or optimal weighting. Use original2000x16 target plans, same exclusion masks and source sampling for R/G. Source replay uses eight qualified bases/domain/step (true normal and proxy). Fresh AdamW1e-4, weight decay1e-4,200-step warmup, clip1, fixed2000 final endpoint. No SELECT/QUERY endpoint choice.

One shared S per source Z uses the identical source plan, source coefficient, optimizer, warmup and2000 updates, but removes the target temporal forward/loss entirely. Its QUERY scores compare with corresponding U to separate source continuation from target-data effect.

## Scope and mandatory completion

Train2 source models,4 U and2 S, regardless of source proxy AUC or Z. Public Z covers PSM/SWaT/all28 SMD machines. QUERY Z/U/S development is PSM/SWaT only. Any cheaply extracted SMD QUERY Z remains descriptive; no SMD U/F exists. No additional seed or coordinate comparison is inferred.

The true-normal anchor and proxy classification, representation architecture and new logit differ from old NLL models. Old parent/A/C are method references, not a one-loss ablation. R/G tests the complete proxy arrangements only. FRFT's independent value and cross-background classification alone require later matched controls and are unclaimed.

Retain the original lag4/8/16, noise strata,8-point.35-sigma weak change, propagated/delayed and legal/illegal platform banks, including the previously exposed fresh-named draw. Generated receiver identities are diagnostic indexing only. Deployment uses the same global logit, without oracle variables, score flips or posthoc mixtures. Normal platform AUC is not FPR. Stop this fixed package without automatic loss, template, adapter, coordinate or F expansion.
