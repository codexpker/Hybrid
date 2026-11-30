# History-Conditioned Time–Frequency Reconstruction for Multivariate Time-Series Anomaly Detection

*Research draft*

## Abstract

We use strictly preceding multivariate context to condition TimeRadar's complex per-copy time–frequency reconstruction. The trainable history path preserves variable identity and three temporal scales. The detector retains the native endpoint variance. With the original 240-step source configurations, public history-minus-native AP differences are +0.0027, +0.0061 and +0.0024 on PSM, SWaT and SMD. At the longer budget, the same TEP + HAI checkpoints yield public AP differences of −0.0142, −0.1063 and +0.0155 across these targets. On isolated QUERY these differences are +0.0090, −0.0988 and −0.0004. Strong external methods retain substantial advantages on PSM and SMD. Mixed replay with frozen active history produces task-dependent results. The original joint-gradient few-shot update enlarges the support ranking margin, alongside higher reconstruction error and disagreement on normal inputs. Restricting the direct pair gradient to the decoder raises SWaT AP from 0.2076 to 0.7759 and also improves PSM and SMD relative to the original history F. The revised F remains below the same-axis history Z on all three tasks. Against native F, it loses AP on PSM and SWaT and yields a small AP gain on SMD with lower secondary metrics. The structure and perturbation controls show limited evidence for the separate benefits of cross-variable access, coarser historical scales, or relative-shift discrimination.

## 1. Introduction

An abnormal observation may be unusual relative to a preceding process state even when it resembles observations seen elsewhere. Conversely, a change in operating level can be normal given its history. A current-window detector can represent local structure while having no explicit input for longer preceding dynamics. This motivates testing historical context inside a complete detector rather than attaching an unrelated predictive residual to its output.

TimeRadar provides the detector in this study: its official order network, fractional transform, complex representation, complementary masks, decoder and inverse transform remain intact. Our additional path takes strictly earlier observations from the same record and role. It preserves variable-specific temporal patches and source-standardized level and spread, constructs multiscale historical memories and conditions each reconstruction copy's complex representation. It does not load TimesFM weights. TimesFM motivates historical patch and variable modeling, and LEFT motivates multiscale representation; those inherited ideas are not separate originality claims.

We evaluate three questions. Does history conditioning improve a complete public detector beyond matched TimeRadar continuation? What happens when the same method is used frozen, updated on mixed unlabeled data, or updated with a small independently labeled support set? Do access to other variables and coarser temporal scales contribute to detection? A separate editing test probes relative-shift sensitivity. The public targets have earlier project development exposure, and the evidence here is developmental.

## 2. Related work and attribution

TimeRadar supplies the pretrained backbone, fractional time–frequency reconstruction, and native disagreement statistic (He et al., 2026). LEFT learns fusion over temporal, frequency and multiscale views (Wang et al., 2026), and provides a complete target-normal comparator. TimesFM 3.0 motivates historical patch and variable attention. DADA and TimeRCD provide independent frozen, synthetic-pretraining comparators (Shentu et al., 2025; Lan et al., 2026). CATCH models channel relationships with frequency patches (Wu et al., 2025). The experimental intervention here is joint learning of strict past context inside TimeRadar's complex per-copy representation before its native decoder. Cross-attention, residual injection and ordinary replay are inherited tools.

## 3. Problem and information permissions

For a current window starting at s, let X contain the 100 observations [s,s+100) and H contain [s-h,s), with h=256 for a TEP run and 512 for longer records. Both tensors preserve the same ordered variables and belong to one original continuous record and role. A scored endpoint t=s+99 has access only to observations at or before t. The current window is processed in full, and its sole published point score is the last point. No current-window value enters the history encoder.

Project source training uses normal TEP FaultFree Training and SMD for the PSM and SWaT targets. The SMD target fold uses normal TEP and HAI 21.03 and excludes every SMD record from project source learning and selection. Official upstream pretraining has its own provenance. Source normalization uses only SOURCE FIT. PSM and SWaT use their archived target normal FIT and SELECT statistics. Each SMD scaler uses the first 60% of a separate normal training sequence. Z freezes parameters with these target statistics available.

During U fitting, the optimizer sees numeric U-FIT and source replay only. F separately exposes support labels to construct its current-window tasks. Histories remain in the same permitted record and role. CAL and QUERY are excluded from fitting and checkpoint selection. Isolated QUERY evaluation requires that every numeric dependency of a score stay within QUERY.

## 4. Complete method

### 4.1 Causal multiscale history

Each variable's history is divided into nonoverlapping 32-point patches and embedded in dimension 64. Fixed chronological position encoding and an affine projection of cumulative historical mean and standard deviation are added. The cumulative statistics stop at their patch endpoint. There is no window RevIN that removes historical level.

For scales r in {1,2,4}, average each r adjacent base patches and apply a shared two-layer, four-head causal temporal encoder. At each historical patch endpoint, a shared variable-attention block mixes the variable tokens. Concatenating the three scale memories yields Z with variable, scale and historical-time coordinates. Let u_c be variable c's mean final token across scales. Variable attention describes statistical interaction; it does not identify physical causation or an explicit time delay.

### 4.2 Complex reconstruction conditioning

Let F_mcp be the native complex encoder output for copy m, variable c and native patch p. Its native feature width is 256. The new path computes

$$
Q_{mcp}=W_Q[\operatorname{Re}F_{mcp};\operatorname{Im}F_{mcp}]+u_c,
\qquad A=\operatorname{MHA}(Q,\operatorname{vec}Z,\operatorname{vec}Z),
$$
$$
[\delta_R;\delta_I]=W_OA+b_O,\qquad F'_{mcp}=F_{mcp}+\delta_R+\mathrm{i}\delta_I.
$$

The output projection starts at zero. The original complex decoder, inverse transform and absolute-value output produce ten reconstructed current windows. All native nondecoder parameters remain frozen in this first development version. The new history/interaction parameters and original decoder are trainable. Registered parameters total 1,804,811; the added path has 168,768 parameters and the candidate trains 962,378 parameters. The native control trains its original decoder only. Capacity and actual cost are reported rather than assumed equal.

![Complete history-conditioned TimeRadar](figures/timeradar_history_context.svg)

### 4.3 Learning and deployment statistic

For ten copies, project learning uses

$$
\mathcal L_{\mathrm{copy}}=\frac{1}{10\cdot100\cdot C}
\sum_{m,j,c}(\widehat X^{(m)}_{j,c}-X_{j,c})^2.
$$

Writing E_full for squared error of the copy mean and V_full for sample variance with correction=1 gives L_copy=E_full+0.9 V_full. This identity explains why a reduced normal copy loss must be decomposed: it can change mean reconstruction and disagreement differently. It supplies no anomaly-retention or transfer guarantee.

The unique deployment score remains

$$
s(s+99)=\frac1C\sum_c\frac1{9}\sum_{m=1}^{10}
(\widehat X^{(m)}_{99,c}-\overline{\widehat X}_{99,c})^2.
$$

No forecast error, relation score, bypass-selected output or weighted score fusion is added. Each native forward uses B=1, ten fixed complementary masks, norm=0, eval mode, isolated RNG and the original inverse transform. At inference the actual trained historical path remains active.

```text
Construct one legal record-and-role history/current footprint.
Encode the past once, retaining variable and scale coordinates.
Run the official current encoder with its fixed ten-copy mask plan.
Condition each complex copy representation using the shared historical memory.
Run the original decoder and inverse transform.
Training: accumulate copy MSE over the logical batch, then one AdamW update.
Detection: publish only sample variance averaged over variables at position 99.
```

#

### 4.4 Two-stage use

The shared source stage presents 16 TEP and 16 SMD windows per update for 240 updates. Fresh AdamW uses learning rate 1e-4, betas (0.9,0.95), eps 1e-8, native decay groups and 24 warmup steps. Source normal SELECT is the same 32-window panel, evaluated at 0/40/80/120/160/200/240. The earliest minimum copy MSE selects the checkpoint. Both target tasks share source endpoints because their complete source tensors, variable mapping, scalers and plans coincide and the model is not tied to one channel count.

The SMD fold substitutes HAI for SMD in the source mixture at the same budget. Z uses the selected source checkpoint with frozen parameters. U restores that checkpoint and takes 2,000 ordinary replay updates, with 16 mixed target windows and eight normal windows from each source per logical batch. The primary U condition keeps the historical forward active and freezes its weights, updating the native decoder. Joint U also updates history and interaction parameters. Both match the replay plan, fresh AdamW, 200 warmup steps and fixed terminal checkpoint.

F independently starts at the source checkpoint. One labeled anomaly event and a 512-point labeled normal block provide current windows fully within their label intervals. The preceding 512 numeric observations stay in U-FIT. Training uses 32 normal copy windows and 15 labeled anomaly/normal pairs per step:
$$
L_F=L_{\mathrm{copy,normal}}+
\sum_{i=1}^{15}w_i\operatorname{softplus}\!\left(
1-\log(1+V_i^+/a_F)+\log(1+V_i^-/a_F)\right).
$$
The normalized weights allocate mass by legal positive endpoint counts across three time strata. The shared scale \(a_F\) is the median official TimeRadar V on all legal normal support endpoints with floor \(10^{-8}\). Native F updates its decoder. History F jointly updates the history, interaction and decoder paths. History F without project source training restores the official native weights and original new-path initialization, preserving upstream pretraining. The normal-support-only control uses the same normal copy windows and omits the ranking loss and pair presentations. All F arms use fresh AdamW, 24 warmup steps and the terminal step 240. Deployment scores retain the native variance in its original units.


The F development revision preserves both forward objectives and the parameter groups. Let \(H\) contain the history encoder and the history interaction layers and let \(D\) be the native decoder. AdamW receives \(g_H=\nabla_H L_{\rm copy}\) and \(g_D=\nabla_D L_{\rm copy}+\nabla_D L_{\rm pair}\). The pair loss evaluates the fully conditioned copies and accumulates gradients into decoder parameters only. The copy term still trains both paths. Changes in the decoder can alter subsequent copy gradients in the history path. Both starting states use the same restriction. The original full-gradient F is retained as the matched comparison. [Fixed revision protocol](../../docs/experiments/timeradar_history_f_revision/PROTOCOL.md)


## 5. Experiments

### 5.1 Evaluation setting

AP is the primary ranking metric. We also report ROC-AUC, VUS-PR and VUS-ROC with the fixed VUS implementation (Paparrizos et al., 2022). AP and ROC-AUC were checked with a second tie-aware computation. All project models use seed 2025. The initial matched source continuations share the official parent, window plan, footprint eligibility, 240 steps and normal SELECT rule. The 1,920-step sensitivity comparison preserves their first 240 updates and AdamW states, validates every 40 steps on the same normal SELECT panel, and scores only its source-selected checkpoints. SMD metrics are aggregated over devices after evaluation within each device. Device variability is distinct from training variation.

The public TimeRadar axes start after 611 history/current warmup ticks. PSM uses [611, 87744) and SWaT [495611, 944856), retaining their prior right edges. SMD uses each complete test record and trims incomplete external-score tails for the shared-tick table. Public Z and mixed QUERY panels are separate. The shared score tick does not equalize score availability, training permissions or normalization. TimeRadar scores are available upon the final observation of the current window. LEFT and CATCH use offline W192, DADA offline W100, and TimeRCD offline W5000 with the actual end tick of its last partial window. PSM and SWaT use the archived 25- and 31-variable input mappings. No new thresholds or calibration claims are introduced. [Full axes and permissions](../../docs/experiments/timeradar_history_paper/public_entity.csv)

### 5.2 Complete public detector comparison

| Method | PSM AP | PSM ROC-AUC | SWaT AP | SWaT ROC-AUC | SMD AP | SMD ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| History-conditioned TimeRadar | 0.495524 | 0.719034 | 0.728971 | 0.838661 | 0.450046 | 0.820403 |
| Matched native TimeRadar continuation | 0.492870 | 0.717044 | 0.722847 | 0.834580 | 0.447659 | 0.815794 |
| Official TimeRadar | 0.494071 | 0.714661 | 0.734178 | 0.839639 | 0.445019 | 0.811898 |
| DADA | 0.396643 | 0.604112 | 0.507774 | 0.799337 | 0.415220 | 0.850334 |
| TimeRCD (FIT-only statistics) | 0.303209 | 0.476468 | 0.217393 | 0.676516 | 0.474035 | 0.859204 |
| LEFT (target-normal training) | 0.577412 | 0.775419 | 0.543882 | 0.820670 | 0.499277 | 0.877592 |
| CATCH | 0.437276 ± 0.008436 | 0.646114 ± 0.006077 | NA | NA | NA | NA |
| PCA residual | 0.534686 | 0.792039 | NA | NA | NA | NA |
| Level deviation | 0.439256 | 0.653728 | 0.744804 | 0.831599 | 0.422062 | 0.789872 |

| Method | PSM VUS-PR | PSM VUS-ROC | SWaT VUS-PR | SWaT VUS-ROC | SMD VUS-PR | SMD VUS-ROC |
| --- | --- | --- | --- | --- | --- | --- |
| History-conditioned TimeRadar | 0.468786 | 0.658618 | 0.469702 | 0.672024 | 0.471322 | 0.873564 |
| Matched native TimeRadar continuation | 0.469319 | 0.661607 | 0.461426 | 0.664574 | 0.468022 | 0.869933 |
| Official TimeRadar | 0.462378 | 0.654056 | 0.475467 | 0.671378 | 0.467439 | 0.868794 |
| DADA | 0.440513 | 0.651205 | 0.434901 | 0.764781 | 0.475637 | 0.898659 |
| TimeRCD (FIT-only statistics) | 0.349912 | 0.532348 | 0.208880 | 0.640861 | 0.516894 | 0.909403 |
| LEFT (target-normal training) | 0.574606 | 0.784912 | 0.534722 | 0.809097 | 0.542618 | 0.917325 |
| CATCH | 0.527617 ± 0.008656 | 0.695567 ± 0.006674 | NA | NA | NA | NA |
| PCA residual | 0.529244 | 0.765728 | NA | NA | NA | NA |
| Level deviation | 0.448187 | 0.655545 | 0.464239 | 0.643780 | 0.420655 | 0.854446 |

The official, native and history TimeRadar rows use the same project score contract. DADA and TimeRCD are pinned official weights. DADA uses full normal target statistics and TimeRCD uses only FIT statistics. LEFT uses normal target FIT and SELECT, while CATCH and PCA fit target-normal statistics only on FIT. Level deviation has no learned detection parameters. CATCH shows mean and sample SD across three archived seeds. SWaT and SMD have no compatible complete-test CATCH or PCA bank.

History improves over matched native continuation in public AP on all three domains. For SMD the mean paired AP gain is 0.002387 and the median is 0.000701, with 16 wins and 12 losses. Target-normal LEFT leads on all four PSM and SMD metrics. Official TimeRadar and the level score lead the history model's AP on SWaT. The full legal causal panel and raw shared-tick values accompany the paper. [Complete public tables](../../docs/experiments/timeradar_history_paper/TABLES.md)

#### Matched extension of the source budget

All six tracks resume from their matched step-240 model and optimizer states. Training performs 1,680 additional updates with constant learning rate. The expanded sampling plan retains the archived prefix exactly. The same normal SELECT rule selects step 1,880 for TEP + HAI full history and step 1,920 for the other five tracks. The long-budget endpoints are evaluated in Z.

| Public common-axis AP | Native 240 | History 240 | Native 1,920 budget | History 1,920 budget | Change in history-minus-native |
| --- | ---: | ---: | ---: | ---: | ---: |
| PSM | 0.492870 | 0.495524 | 0.495110 | 0.483260 | -0.014503 |
| SWaT | 0.722847 | 0.728971 | 0.715870 | 0.714761 | -0.007233 |
| SMD | 0.447659 | 0.450046 | 0.448063 | 0.463532 | +0.013082 |

The longer budget strengthens the matched history advantage on SMD. Across its 28 machines, absolute history AP rises by 0.013486 while native AP increases by 0.000404. The selected full history model leads matched native on the four macro metrics and on 20 devices in AP, with median paired AP difference +0.006579. LEFT and TimeRCD retain higher SMD AP. On PSM and SWaT the earlier AP advantages reverse. PSM's full-history VUS metrics rise despite lower AP and ROC-AUC. SWaT's longer native and full-history models both lose AP, with the larger drop under full history. These comparisons preserve the archived public axes and external methods. [Four complete metrics, ablations and paired devices](../../docs/experiments/timeradar_history_source_budget/TABLES.md)

![Normal source validation curves for Copy MSE, mean reconstruction error and sample variance. The dashed line marks the original budget and dots denote each selected checkpoint.](figures/timeradar_history_source_budget_curves.svg)

Every trajectory reaches lower normal source Copy MSE than at step 240. The two full-history source values move from 0.919520 to 0.836942 and from 0.575587 to 0.550843 on the TEP + SMD and TEP + HAI folds, respectively. Better normal reconstruction accompanies detection improvements on SMD and worse AP on PSM and SWaT. An isolated Z panel uses the same public score banks after exact input-footprint compatibility is checked. The U and F experiments below retain their 240-step source checkpoints. [Source validation and isolated-Z evidence](../../docs/experiments/timeradar_history_source_budget/RESULTS.md)

At the longer budget, the same SMD weights yield History − Native AP of +0.015469 on the external common grid and −0.000365 on isolated QUERY. The corresponding VUS-PR difference changes from +0.012024 to −0.005395. The complete causal grid additionally supports a nested range diagnostic. Among its 691,312 endpoints, 439,946 fall in QUERY. The remaining range contains 6,998 positive points, with positive support on 21 machines. The large public difference on `machine-3-4` reflects a native drop as well as a small full-history gain. The longer-budget Full History model improves its own public AP on 20 of 28 machines. The public and QUERY panels retain all 28 machines, and AP on the nested ranges is non-additive. [SMD range analysis and per-machine results](../../docs/experiments/timeradar_history_source_config/RESULTS.md)

#### Fixed source configurations across targets

We evaluated the four existing TEP + HAI Native and Full History checkpoints on PSM and SWaT, in addition to their archived SMD results. The checkpoints are shared across the three targets within each budget. Normal source validation selected step 1,880 for long-budget Full History and step 1,920 for Native. The target inputs, standardization, masks, endpoint readout and axes stay fixed. This comparison uses the existing development targets. [Source and evaluation identities](../../docs/experiments/timeradar_history_source_config/PROTOCOL.md)

Changing the short-budget source configuration reverses the small positive public AP increments on PSM and SWaT. Under the long budget, the PSM increment is negative on the public grid under both configurations, while isolated QUERY favors history by +0.008966 with TEP + HAI and favors native by 0.006277 with TEP + SMD. SWaT's long-budget TEP + HAI history AP falls to 0.619865 versus 0.726213 for Native on the public grid, and to 0.686694 versus 0.785474 on isolated QUERY. With identical TEP + HAI weights, the three targets show different responses on both panels. The comparison changes the complete source recipe and cannot isolate a specific HAI attribute. [Four-metric public and QUERY tables](../../docs/experiments/timeradar_history_source_config/TABLES.md)

### 5.3 Mixed unlabeled replay

**PSM**

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| Native Z | 0.491406 | 0.709107 | 0.457245 | 0.635653 |
| History Z | 0.494804 | 0.711088 | 0.456147 | 0.633278 |
| Native U | 0.478992 | 0.704771 | 0.470963 | 0.661983 |
| History joint U | 0.445443 | 0.693170 | 0.450203 | 0.671977 |
| History frozen U | 0.479989 | 0.706731 | 0.476365 | 0.672431 |

**SWaT**

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| Native Z | 0.784892 | 0.851313 | 0.555679 | 0.696760 |
| History Z | 0.787593 | 0.855493 | 0.563266 | 0.702569 |
| Native U | 0.752374 | 0.846517 | 0.621046 | 0.797047 |
| History joint U | 0.756319 | 0.849155 | 0.627997 | 0.794651 |
| History frozen U | 0.759666 | 0.849667 | 0.612149 | 0.772340 |

**SMD, all 28 machines on isolated QUERY**

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| Native Z | 0.508680 | 0.823137 | 0.522723 | 0.876205 |
| History Z | 0.510073 | 0.824876 | 0.524997 | 0.877945 |
| Native U | 0.529291 | 0.852211 | 0.564969 | 0.904697 |
| History joint U | 0.530701 | 0.853777 | 0.570570 | 0.905646 |
| History frozen U | 0.527584 | 0.850863 | 0.560903 | 0.902626 |

On the PSM and SWaT QUERY axes [23115, 87744) and [608634, 944856), freezing history raises AP over joint U by 0.034547 and 0.003346. It still reduces AP relative to the same history Z by 0.014815 and 0.027927. On SMD, freezing raises AP by 0.017511 over history Z, while lowering AP by 0.003117 relative to joint U and 0.001707 relative to native U. In the SMD macro results it also trails both U controls on ROC and the two VUS measures. A and B match windows, optimizer settings and evaluation within each task. The trainable scope distinguishes them. Independent public and QUERY axes are never subtracted. [PSM and SWaT paired updates](../../docs/experiments/timeradar_history_frozen_u/RESULTS.md) · [SMD paired updates](../../docs/experiments/timeradar_history_smd28/RESULTS.md)

### 5.4 Few-shot use and the project source stage

**PSM**

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| Native F | 0.490911 | 0.709871 | 0.445992 | 0.657114 |
| History F | 0.414480 | 0.699875 | 0.405909 | 0.596017 |
| History F without project source training | 0.500383 | 0.706939 | 0.432083 | 0.594296 |
| History normal support only | 0.489766 | 0.705545 | 0.464848 | 0.653762 |

**SWaT**

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| Native F | 0.785673 | 0.864714 | 0.570619 | 0.729388 |
| History F | 0.207556 | 0.682016 | 0.212370 | 0.612702 |
| History F without project source training | 0.189456 | 0.631232 | 0.193316 | 0.532711 |
| History normal support only | 0.786659 | 0.856745 | 0.573390 | 0.711603 |

**SMD**

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| Native F | 0.482435 | 0.810085 | 0.442484 | 0.822987 |
| History F | 0.390505 | 0.675853 | 0.342528 | 0.710838 |
| History F without project source training | 0.425551 | 0.729163 | 0.389340 | 0.756812 |

PSM and SWaT use one anomaly event of 191 and 940 labeled points, respectively. The ten eligible SMD devices use ten complete events of 126–1,215 labeled points each, 4,587 total. Each task uses exactly 512 labeled normal points and yields 413 overlapping normal endpoints. Additional numeric history is tabulated separately. The other 18 SMD devices have insufficient legal support and are excluded from F only. Z and U are recomputed over the same machines and QUERY axes in the ten-device companion table. Relative to frozen-history U, F changes AP by −0.065509, −0.552109 and −0.188680 on PSM, SWaT and the eligible SMD tasks. These contrasts compare complete use conditions with different objectives and permissions.

| Dataset | Comparison | AP | ROC-AUC | VUS-PR | VUS-ROC | AP W/T/L |
| --- | --- | --- | --- | --- | --- | --- |
| PSM | History F − Native F | -0.076430 | -0.009996 | -0.040082 | -0.061097 | 0/0/1 |
| PSM | History F − History F without project source training | -0.085902 | -0.007065 | -0.026174 | +0.001721 | 0/0/1 |
| PSM | History F − History normal support only | -0.075285 | -0.005671 | -0.058938 | -0.057745 | 0/0/1 |
| SWaT | History F − Native F | -0.578117 | -0.182698 | -0.358248 | -0.116686 | 0/0/1 |
| SWaT | History F − History F without project source training | +0.018100 | +0.050784 | +0.019054 | +0.079991 | 1/0/0 |
| SWaT | History F − History normal support only | -0.579103 | -0.174729 | -0.361020 | -0.098901 | 0/0/1 |
| SMD | History F − Native F | -0.091930 | -0.134232 | -0.099956 | -0.112150 | 2/0/8 |
| SMD | History F − History F without project source training | -0.035046 | -0.053311 | -0.046812 | -0.045974 | 3/0/7 |

With the original joint-gradient F, all three domains lose AP relative to native F. SWaT's positive project-source contrast occurs at low absolute AP, 0.207556 versus 0.189456. Removing the ranking term and its pair exposures yields considerably higher AP on PSM and SWaT under the same history initialization and normal plan. The ranking formulation and limited supports therefore give a poor complete F procedure in this setting. The result does not identify whether the loss geometry, the positive sample allocation, or the joint update dynamics accounts for the deterioration. [Paired values and full Z/U references](../../docs/experiments/timeradar_history_paper/TABLES.md) · [Support budget](../../docs/experiments/timeradar_history_paper/F_support_budget.csv)

![SMD public and few-shot AP differences. The public pane contains all 28 devices. The few-shot panes contain the ten independently qualified devices.](figures/timeradar_history_smd_paired.svg)

#### Fixed restriction of the direct ranking gradient

| Domain | History Z | Native F | Original History F | Revised History F | Official-start revised History F |
| --- | ---: | ---: | ---: | ---: | ---: |
| PSM | 0.494804 | 0.490911 | 0.414480 | 0.469868 | 0.479933 |
| SWaT | 0.787593 | 0.785673 | 0.207556 | 0.775890 | 0.781017 |
| SMD | 0.535378 | 0.482435 | 0.390505 | 0.485425 | 0.480007 |

All rows are AP on the identical QUERY axis, with the ten eligible SMD machines used for every SMD value. The project-source revision improves all four metrics against original History F in each domain. On SMD the AP difference is +0.094920 (nine wins and one loss), with median +0.006389. Relative to Native F, AP changes by −0.021043, −0.009783, and +0.002990 on PSM, SWaT, and SMD. The latter coexists with lower ROC-AUC, VUS-PR and VUS-ROC. PSM and SWaT still favor labeled-normal-only continuation in AP. Compared with the same official-start revision, project source initialization changes AP by −0.010065, −0.005127, and +0.005418. These results establish recovery from the original degradation, with limited evidence for competitive few-shot or project-initialization gains. [Full four-metric tables and per-device evidence](../../docs/experiments/timeradar_history_f_revision/RESULTS.md)

The original F reduced pair loss while raising normal SELECT copy error from 0.302475 to 0.549144 on PSM and from 0.193413 to 1.162360 on SWaT. Under the decoder-only pair gradient the corresponding medians are 0.279572 and 0.188851. Median injection RMS relative to the native latent grew even as error decreased. The fixed initial batch showed ranking gradients 4.4–10.0 times the copy norm across the three parameter groups and varied gradient cosines. Orientation and magnitude were measured before AdamW. The intervention restricts the direct rank update, with copy training still active in the history path. The observed recovery does not uniquely identify the original failure mechanism. [Reconstruction, variance and gradient diagnostics](../../docs/experiments/timeradar_history_f_revision/DIAGNOSTICS.md)

### 5.5 Structural ablations and relative-shift sensitivity

**PSM**

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| History-conditioned TimeRadar | 0.495524 | 0.719034 | 0.468786 | 0.658618 |
| Matched native TimeRadar continuation | 0.492870 | 0.717044 | 0.469319 | 0.661607 |
| Own-variable historical context | 0.492784 | 0.718351 | 0.466855 | 0.657471 |
| Fine-scale historical context | 0.494841 | 0.718722 | 0.468776 | 0.658535 |

**SWaT**

| Method | AP | ROC-AUC | VUS-PR | VUS-ROC |
| --- | --- | --- | --- | --- |
| History-conditioned TimeRadar | 0.728971 | 0.838661 | 0.469702 | 0.672024 |
| Matched native TimeRadar continuation | 0.722847 | 0.834580 | 0.461426 | 0.664574 |
| Own-variable historical context | 0.730962 | 0.840043 | 0.473239 | 0.673322 |
| Fine-scale historical context | 0.729745 | 0.839058 | 0.470405 | 0.673156 |

Full history has small positive AP differences against both ablations on PSM and small negative differences on SWaT. The own-variable arm removes 16,640 parameters and produces identical chosen-channel output when only other channels' history changes. The fine-scale arm keeps the same registered weights and reduces each variable's historical memory from 28 to 16 tokens for a 512-point history. Both controls use the same source windows and selection rule. The public evidence does not establish a consistent advantage of either added structural component. [Paired ablations](../../docs/experiments/timeradar_history_paper/structure_difference_summary.csv) · [Parameter and route checks](../../docs/experiments/timeradar_history_paper/structure_check.json)

| Dataset | Method | Paired ticks | Shift vs clean AUC | Amplitude vs clean AUC | Shift vs amplitude AUC |
| --- | --- | --- | --- | --- | --- |
| PSM | Matched native TimeRadar continuation | 192 | 0.499864 | 0.505832 | 0.494656 |
| PSM | History-conditioned TimeRadar | 192 | 0.500136 | 0.506782 | 0.493869 |
| SWaT | Matched native TimeRadar continuation | 160 | 0.500605 | 0.519180 | 0.482305 |
| SWaT | History-conditioned TimeRadar | 160 | 0.501445 | 0.508281 | 0.492539 |

The fixed probe compares eligible relative shifts against their clean counterpart and the energy-matched amplitude edit. Relative shift is the simulated positive condition. The reported AUCs summarize overlapping, paired ticks from six PSM and five SWaT block/edit pairs. Shift versus clean stays near 0.50 for both checkpoints. The probe supports a sensitivity comparison, with limited evidence of shift-specific separation. [Probe measurements](../../docs/experiments/timeradar_history_paper/controlled_summary.csv)

Under the longer source budget, full history falls below both structural variants in AP on PSM and SWaT. The SMD improvement uses the full history path with only the matched native control available, leaving the separate variable and scale contributions unresolved. The unchanged fixed probe yields full-history shift-versus-clean AUC 0.500461 on PSM and 0.499961 on SWaT. [Long-budget structural and probe results](../../docs/experiments/timeradar_history_source_budget/TABLES.md)

### 5.6 Computational cost

The 38 F-related fits and two structural fits use 4.46 and 0.19 A40 process-hours. New F, public SMD and structural scoring use 7.87, 4.02 and 3.95 process-hours. SMD public scoring reuses 858,164 exact frozen-source results and forwards 1,215,772 newly covered endpoints. Including external and controlled scoring, the new work uses 20.54 process-hours. Four-card queue wall time is 5.20 hours. The peak training allocation is 5.81 GiB. Process time includes measured runtime overhead and can include concurrent jobs on the same GPU. [Original-stage cost](../../docs/experiments/timeradar_history_paper/cost.json)

The follow-up F revision uses 3.036 A40 process-hours for training and 4.637 for 1,107,884 score evaluations, with an additional 106.69 process-seconds for the diagnostics. Peak allocated training memory is 6.47 GiB. [F revision cost](../../docs/experiments/timeradar_history_f_revision/cost.json)

The fixed source-budget extension adds 3.007 A40 process-hours for training and 12.748 for public scoring of 3,528,136 endpoints. The same fixed probe costs 26.9 process-seconds. The four-card queue completes in 4.01 hours. [Long-budget cost](../../docs/experiments/timeradar_history_source_budget/cost.json)

The fixed source-configuration comparison adds 7.398 A40 process-hours for 2,145,512 endpoints and 88.2 seconds of CPU aggregation. It reuses the same banks for isolated QUERY. [Score-only comparison cost](../../docs/experiments/timeradar_history_source_config/cost.json)

## 6. Discussion and limitations

The effect of conditioning reconstruction on history varies with the target, source configuration, training budget and evaluation range. It leaves gaps to strong complete detectors, and the structural ablations indicate task-dependent benefits. A reduction of normal source copy MSE or a detectable response to history substitution is evidence of path participation. The public comparisons and qualified relative-shift probes provide separate evidence about detection. Under the fixed budget extension, normal validation error falls consistently and the matched history advantage strengthens on the SMD public grid. SMD's isolated QUERY shows a slightly negative AP difference and a lower VUS-PR than Native. Holding the TEP + HAI weights fixed across targets reveals a particularly large SWaT AP loss on both axes. The longer-budget evidence uses one training seed and frozen Z. Its implications for U and F remain untested.

The U findings depend on task and update scope. Keeping history frozen recovers part of the joint-update PSM loss, alongside smaller dataset-dependent gains and VUS tradeoffs. The original supervised F update damages ranking when both objectives update the history path. Restricting the direct pair gradient repairs much of that deterioration and reduces normal SELECT error. The repaired F remains below the same-axis History Z AP across domains and shows no consistent advantage over Native F or official-start F. The 10-device SMD support qualification and the one-event budget define the few-shot population in this study. Historical CAL limitations, unequal external model information permissions and prior target development exposure constrain interpretation. These data do not establish weak-anomaly, explicit lag, contamination-robustness or generalized few-shot benefits.

## 7. Conclusion

We integrate a trainable multivariable multiscale history path into the complex reconstruction of TimeRadar and retain its native endpoint detector. The matched frozen comparisons find conditional AP gains, including on the SMD public grid at the longer budget and on PSM isolated QUERY with the same long-budget TEP + HAI weights. SWaT loses AP on both axes with these checkpoints. Mixed unlabeled replay has task-dependent effects. The decoder-only pair gradient mitigates the original few-shot degradation. F remains below the frozen history counterpart in AP on all three domains, and its competitive gains are limited. The structural and intervention tests delimit the evidence for the added history computations. The matched results leave cross-target detection gains and the independent contributions of variable and scale modeling on SMD unresolved.

## References

- He, H., Qiao, H., Chen, Y., Yi, K., and Pang, G. (2026). TimeRadar: A Domain-Rotatable Foundation Model for Time Series Anomaly Detection. KDD, 1602–1613. [Paper](https://doi.org/10.1145/3770855.3818062)
- Wang, D., Chen, T., Pang, G., Chen, C., Li, S., and Yin, H. (2026). LEFT: Learnable Fusion of Tri-view Tokens for Unsupervised Time Series Anomaly Detection. KDD, 4800–4811. [Paper](https://doi.org/10.1145/3770855.3818044)
- Google Research (2026). TimesFM 3.0: A Zero-Shot Foundation Model for Multivariate Forecasting. [Technical release](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/)
- Wu, X., Qiu, X., Li, Z., Wang, Y., Hu, J., Guo, C., Xiong, H., and Yang, B. (2025). CATCH: Channel-Aware Multivariate Time Series Anomaly Detection via Frequency Patching. ICLR. [Paper](https://arxiv.org/abs/2410.12261)
- Shentu, Q., Li, B., Zhao, K., Shu, Y., Rao, Z., Pan, L., Yang, B., and Guo, C. (2025). Towards a General Time Series Anomaly Detector with Adaptive Bottlenecks and Dual Adversarial Decoders. ICLR. [Paper](https://openreview.net/forum?id=aKcd7ImG5e)
- Lan, T., Le, H. D., Li, J., He, W., Wang, M., Liu, C., and Zhang, C. (2026). Towards Foundation Models for Zero-Shot Time Series Anomaly Detection: Leveraging Synthetic Data and Relative Context Discrepancy. ICML, 62494–62529. [Paper](https://proceedings.mlr.press/v306/lan26b.html)
- Paparrizos, J., Boniol, P., Palpanas, T., Tsay, R. S., Elmore, A. J., and Franklin, M. J. (2022). Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection. PVLDB 15(11), 2774–2787. [Paper](https://doi.org/10.14778/3551793.3551830)
- eBay. Pooled Server Metrics. [Source data](https://github.com/eBay/RANSynCoders)
- iTrust, SUTD. Secure Water Treatment dataset. [Source data](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/swat/)
- NetManAIOps. Server Machine Dataset. [Source data](https://github.com/NetManAIOps/OmniAnomaly)
- Rieth, C. A., Amsel, B. D., Tran, R., and Cook, M. A. (2017). Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation. [Harvard Dataverse](https://doi.org/10.7910/DVN/6C3JR1)
- ICS Dataset. HAI 21.03. [Source data](https://github.com/icsdataset/hai)
